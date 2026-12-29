use crate::config::expand_tilde;
use std::{
    collections::VecDeque,
    fmt::Write as _,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};
use tracing::{
    Event, Level, Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{EnvFilter, Layer, Registry, fmt, layer::Context, prelude::*, reload};

/// Maximum size of `archon.log` before it is compacted (5 MiB).
const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;
/// Portion of recent logs to retain when compacting (75% = 3.75 MiB).
const RETAIN_LOG_BYTES: u64 = (MAX_LOG_BYTES * 3) / 4;

/// Maximum number of curated notices retained in memory for `/logs` (`[1] Notices`).
pub const MAX_NOTICE_LOGS: usize = 500;
/// Maximum number of full runtime log entries retained in memory for `/logs` (`[2] Runtime`).
pub const MAX_RUNTIME_LOGS: usize = 2000;

/// Tracing target used by [`notice`] so explicit program-to-user messages flow through
/// the unified tracing pipeline into both `archon.log` and `/logs` (`Notices` + `Runtime`).
pub const NOTICE_TARGET: &str = "archon::notice";

/// Severity level for entries stored in [`LogStore`], ordered from least to most severe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Trace => "TRC ",
            Self::Debug => "DBG ",
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERR ",
        }
    }
}

impl From<&Level> for LogLevel {
    fn from(level: &Level) -> Self {
        match *level {
            Level::ERROR => Self::Error,
            Level::WARN => Self::Warn,
            Level::INFO => Self::Info,
            Level::DEBUG => Self::Debug,
            Level::TRACE => Self::Trace,
        }
    }
}

/// Structured log entry captured by [`InMemoryLogLayer`] and rendered in `/logs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub seq: u64,
    pub timestamp: String,
    pub level: LogLevel,
    pub is_notice: bool,
    pub target: String,
    pub message: String,
}

struct LogStoreInner {
    next_seq: u64,
    notices: VecDeque<LogEntry>,
    runtime: VecDeque<LogEntry>,
}

/// Bounded in-memory log store shared between `tracing` and the `/logs` modal.
///
/// Keeps `notices` and `runtime` in separate ring buffers so high-volume `DEBUG`/`TRACE`
/// bursts cannot evict earlier user-facing notices or startup warnings.
pub struct LogStore {
    seq: AtomicU64,
    inner: Mutex<LogStoreInner>,
}

impl Default for LogStore {
    fn default() -> Self {
        Self::new()
    }
}

impl LogStore {
    pub fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            inner: Mutex::new(LogStoreInner {
                next_seq: 0,
                notices: VecDeque::new(),
                runtime: VecDeque::new(),
            }),
        }
    }

    /// Monotonic sequence number bumped on every insert or clear. Lock-free so
    /// UI render loops can skip snapshotting when nothing changed.
    pub fn seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Push a structured log entry. Always recorded in `runtime`; also recorded
    /// in `notices` if `is_notice` is set or it is an `archon`-scoped `WARN`/`ERROR`.
    pub fn push_event(
        &self,
        level: LogLevel,
        raw_target: &str,
        display_target: impl Into<String>,
        is_notice: bool,
        message: impl Into<String>,
    ) {
        let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
        let target = display_target.into();
        let message = message.into();
        let promote_to_notice = is_notice
            || (matches!(level, LogLevel::Warn | LogLevel::Error) && is_archon_target(raw_target));

        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        guard.next_seq = guard.next_seq.saturating_add(1);
        let seq = guard.next_seq;
        let entry = LogEntry {
            seq,
            timestamp,
            level,
            is_notice,
            target,
            message,
        };

        if guard.runtime.len() >= MAX_RUNTIME_LOGS {
            guard.runtime.pop_front();
        }
        if promote_to_notice {
            if guard.notices.len() >= MAX_NOTICE_LOGS {
                guard.notices.pop_front();
            }
            guard.notices.push_back(entry.clone());
        }
        guard.runtime.push_back(entry);
        self.seq.store(seq, Ordering::Release);
    }

    /// Return `(seq, notices, runtime)` in a single short lock acquisition.
    pub fn snapshot(&self) -> (u64, Vec<LogEntry>, Vec<LogEntry>) {
        let Ok(guard) = self.inner.lock() else {
            return (self.seq(), Vec::new(), Vec::new());
        };
        (
            guard.next_seq,
            guard.notices.iter().cloned().collect(),
            guard.runtime.iter().cloned().collect(),
        )
    }

    /// Count unread `(errors, warns)` in `notices` with `entry.seq > since_seq`.
    pub fn unread_warn_error_counts(&self, since_seq: u64) -> (usize, usize) {
        let Ok(guard) = self.inner.lock() else {
            return (0, 0);
        };
        let mut errors = 0usize;
        let mut warns = 0usize;
        for entry in guard.notices.iter().rev() {
            if entry.seq <= since_seq {
                break;
            }
            match entry.level {
                LogLevel::Error => errors += 1,
                LogLevel::Warn => warns += 1,
                _ => {}
            }
        }
        (errors, warns)
    }

    /// Clear both in-memory buffers (does not touch `archon.log` on disk).
    pub fn clear(&self) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        guard.notices.clear();
        guard.runtime.clear();
        guard.next_seq = guard.next_seq.saturating_add(1);
        self.seq.store(guard.next_seq, Ordering::Release);
    }
}

fn is_archon_target(target: &str) -> bool {
    target == "archon" || target.starts_with("archon::")
}

/// Strip the redundant `archon::` crate prefix for compact display in `/logs`.
pub fn compact_target(target: &str) -> &str {
    target.strip_prefix("archon::").unwrap_or(target)
}

/// Return the canonical path to `<history_dir>/logs/archon.log`.
pub fn log_file_path(history_dir: &str) -> PathBuf {
    expand_tilde(history_dir).join("logs").join("archon.log")
}

/// Emit a program-to-user notice that flows through `tracing` into both `archon.log`
/// and `/logs` (`[1] Notices` + `[2] Runtime`).
pub fn notice(level: LogLevel, source: &str, message: impl AsRef<str>) {
    let msg = message.as_ref();
    match level {
        LogLevel::Error => tracing::error!(target: NOTICE_TARGET, source = %source, "{msg}"),
        LogLevel::Warn => tracing::warn!(target: NOTICE_TARGET, source = %source, "{msg}"),
        LogLevel::Info => tracing::info!(target: NOTICE_TARGET, source = %source, "{msg}"),
        LogLevel::Debug => tracing::debug!(target: NOTICE_TARGET, source = %source, "{msg}"),
        LogLevel::Trace => tracing::trace!(target: NOTICE_TARGET, source = %source, "{msg}"),
    }
}

static GLOBAL_STORE: OnceLock<Arc<LogStore>> = OnceLock::new();

/// Access the process-wide [`LogStore`] populated by [`init`].
pub fn global_store() -> Arc<LogStore> {
    GLOBAL_STORE
        .get_or_init(|| Arc::new(LogStore::new()))
        .clone()
}

struct FilterState {
    handle: reload::Handle<EnvFilter, Registry>,
    current: String,
}

static FILTER_STATE: OnceLock<Mutex<FilterState>> = OnceLock::new();

/// Normalize shorthand level names (`debug`, `trace`) so bumping verbosity in-app
/// focuses on Archon without flooding `/logs` with `hyper`/`reqwest`/`h2` internals.
pub fn normalize_filter_directive(input: &str) -> String {
    let trimmed = input.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "error" | "err" => "error".to_string(),
        "warn" | "warning" => "warn".to_string(),
        "info" => "info".to_string(),
        "debug" => "archon=debug,info".to_string(),
        "trace" => "archon=trace,info".to_string(),
        _ => trimmed.to_string(),
    }
}

/// Return the currently active `EnvFilter` directive string.
pub fn current_log_filter() -> String {
    FILTER_STATE
        .get()
        .and_then(|m| m.lock().ok().map(|s| s.current.clone()))
        .unwrap_or_else(|| "info".to_string())
}

/// Short display label for the currently active tracing filter (shown in `/logs` header).
pub fn current_log_filter_short() -> String {
    let cur = current_log_filter();
    match cur.as_str() {
        "archon=debug,info" => "debug".to_string(),
        "archon=trace,info" => "trace".to_string(),
        other => other.to_string(),
    }
}

/// Update the live tracing `EnvFilter` without restarting Archon.
pub fn set_log_filter(directive: &str) -> Result<String, String> {
    let normalized = normalize_filter_directive(directive);
    if normalized.is_empty() {
        return Err("Log level/directive cannot be empty.".to_string());
    }
    let parsed = EnvFilter::try_new(&normalized)
        .map_err(|e| format!("Invalid log filter '{normalized}': {e}"))?;
    let Some(state) = FILTER_STATE.get() else {
        return Err("Logger filter reload is not initialized.".to_string());
    };
    let mut guard = state
        .lock()
        .map_err(|_| "Logger filter lock poisoned.".to_string())?;
    guard
        .handle
        .reload(parsed)
        .map_err(|e| format!("Failed to reload log filter: {e}"))?;
    guard.current = normalized.clone();
    Ok(normalized)
}

/// Cycle the live tracing verbosity between `info` → `debug` (`archon=debug,info`) →
/// `trace` (`archon=trace,info`) → `info`.
pub fn cycle_log_level() -> Result<String, String> {
    let next = match current_log_filter().as_str() {
        "info" => "debug",
        "archon=debug,info" | "debug" => "trace",
        _ => "info",
    };
    set_log_filter(next)
}

#[derive(Default)]
struct EventFieldVisitor {
    message: Option<String>,
    source: Option<String>,
    extras: Vec<(String, String)>,
}

impl Visit for EventFieldVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "message" => self.message = Some(value.to_string()),
            "source" => self.source = Some(value.to_string()),
            name => self.extras.push((name.to_string(), value.to_string())),
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let formatted = format!("{value:?}");
        match field.name() {
            "message" => self.message = Some(formatted),
            "source" => self.source = Some(formatted.trim_matches('"').to_string()),
            name => self.extras.push((name.to_string(), formatted)),
        }
    }
}

impl EventFieldVisitor {
    fn finish_message(self) -> (Option<String>, String) {
        let mut msg = self.message.unwrap_or_default();
        if !self.extras.is_empty() {
            if !msg.is_empty() {
                msg.push_str("  ");
            }
            for (i, (k, v)) in self.extras.iter().enumerate() {
                if i > 0 {
                    msg.push(' ');
                }
                let _ = write!(msg, "{k}={v}");
            }
        }
        (self.source, msg)
    }
}

struct InMemoryLogLayer {
    store: Arc<LogStore>,
}

impl InMemoryLogLayer {
    fn new(store: Arc<LogStore>) -> Self {
        Self { store }
    }
}

impl<S: Subscriber> Layer<S> for InMemoryLogLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let raw_target = meta.target();
        let level = LogLevel::from(meta.level());
        let is_notice = raw_target == NOTICE_TARGET;

        let mut visitor = EventFieldVisitor::default();
        event.record(&mut visitor);
        let (source, message) = visitor.finish_message();

        let display_target = if is_notice {
            source.unwrap_or_else(|| "archon".to_string())
        } else {
            raw_target.to_string()
        };

        self.store
            .push_event(level, raw_target, display_target, is_notice, message);
    }
}

struct BoundedFileWriter {
    path: PathBuf,
    file: Option<File>,
    size: u64,
}

impl BoundedFileWriter {
    fn new(path: PathBuf) -> Self {
        let mut writer = Self {
            path,
            file: None,
            size: 0,
        };
        writer.open_and_check();
        writer
    }

    fn open_and_check(&mut self) {
        if let Ok(file) = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&self.path)
        {
            self.size = file.metadata().map_or(0, |m| m.len());
            self.file = Some(file);
            if self.size > MAX_LOG_BYTES {
                let _ = self.compact();
            }
        }
    }

    /// Retains the newest `RETAIN_LOG_BYTES` aligned to a newline boundary.
    fn compact(&mut self) -> io::Result<()> {
        let Some(file) = self.file.as_mut() else {
            return Ok(());
        };
        file.flush()?;

        let len = file.metadata()?.len();
        if len <= RETAIN_LOG_BYTES {
            self.size = len;
            return Ok(());
        }

        file.seek(SeekFrom::Start(len - RETAIN_LOG_BYTES))?;

        let mut tail = Vec::with_capacity(RETAIN_LOG_BYTES as usize);
        file.read_to_end(&mut tail)?;

        // Align to the first newline so we don't leave a partial log line at the top
        let start_offset = tail.iter().position(|&b| b == b'\n').map_or(0, |p| p + 1);
        let kept = &tail[start_offset..];

        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;

        let header = b"--- [archon.log compacted to stay under size limit] ---\n";
        file.write_all(header)?;
        file.write_all(kept)?;
        file.flush()?;

        self.size = (header.len() + kept.len()) as u64;
        Ok(())
    }
}

impl Write for BoundedFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.file.is_none() {
            self.open_and_check();
        }
        if self.size.saturating_add(buf.len() as u64) > MAX_LOG_BYTES {
            let _ = self.compact();
        }
        let Some(file) = self.file.as_mut() else {
            return Ok(buf.len());
        };
        let written = file.write(buf)?;
        self.size = self.size.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.as_mut() {
            file.flush()?;
        }
        Ok(())
    }
}

pub fn init(
    history_dir: &str,
    explicit_filter: Option<&str>,
) -> tracing_appender::non_blocking::WorkerGuard {
    let log_path = log_file_path(history_dir);
    if let Some(log_dir) = log_path.parent() {
        let _ = fs::create_dir_all(log_dir);
    }

    let writer = BoundedFileWriter::new(log_path);
    let (non_blocking, guard) = tracing_appender::non_blocking(writer);

    // An explicit CLI-provided directive (`-v`/`--quiet`) wins; otherwise honor `RUST_LOG`,
    // falling back to `info`.
    let (filter, initial_spec) = match explicit_filter {
        Some(directive) => (EnvFilter::new(directive), directive.to_string()),
        None => match std::env::var("RUST_LOG") {
            Ok(env_spec) if !env_spec.trim().is_empty() => match EnvFilter::try_new(&env_spec) {
                Ok(parsed) => (parsed, env_spec),
                Err(_) => (EnvFilter::new("info"), "info".to_string()),
            },
            _ => (EnvFilter::new("info"), "info".to_string()),
        },
    };

    let (filter_layer, reload_handle) = reload::Layer::new(filter);
    let _ = FILTER_STATE.set(Mutex::new(FilterState {
        handle: reload_handle,
        current: initial_spec,
    }));

    let store = global_store();

    tracing_subscriber::registry()
        .with(filter_layer)
        .with(
            fmt::layer()
                .with_writer(non_blocking)
                .with_ansi(false)
                .with_target(true),
        )
        .with(InMemoryLogLayer::new(store))
        .init();

    guard
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_store_separates_notices_from_runtime_and_protects_notices_from_bursts() {
        let store = LogStore::new();

        // Explicit notice and archon-scoped WARN/ERROR go into both buffers.
        store.push_event(
            LogLevel::Info,
            NOTICE_TARGET,
            "tts:speak",
            true,
            "Spoke 12 chars",
        );
        store.push_event(
            LogLevel::Warn,
            "archon::skills::parse",
            "archon::skills::parse",
            false,
            "Bad frontmatter",
        );
        store.push_event(
            LogLevel::Error,
            "archon::provider",
            "archon::provider",
            false,
            "HTTP 500",
        );
        // Third-party crate WARN stays in Runtime only (does not pollute Notices).
        store.push_event(
            LogLevel::Warn,
            "ort::session",
            "ort::session",
            false,
            "noisy ort warn",
        );
        // Regular archon INFO stays in Runtime only.
        store.push_event(
            LogLevel::Info,
            "archon::engine",
            "archon::engine",
            false,
            "turn started",
        );

        // Flood Runtime with > MAX_RUNTIME_LOGS debug lines; Notices must remain intact.
        for i in 0..(MAX_RUNTIME_LOGS + 25) {
            store.push_event(
                LogLevel::Debug,
                "archon::provider",
                "archon::provider",
                false,
                format!("chunk-{i}"),
            );
        }

        let (_seq, notices, runtime) = store.snapshot();
        assert_eq!(notices.len(), 3);
        assert_eq!(notices[0].target, "tts:speak");
        assert_eq!(notices[1].target, "archon::skills::parse");
        assert_eq!(notices[2].target, "archon::provider");
        assert_eq!(runtime.len(), MAX_RUNTIME_LOGS);
        assert_eq!(
            runtime.last().map(|e| e.message.as_str()),
            Some(format!("chunk-{}", MAX_RUNTIME_LOGS + 24).as_str())
        );
    }

    #[test]
    fn log_store_unread_counts_and_clear_semantics() {
        let store = LogStore::new();
        assert_eq!(store.unread_warn_error_counts(0), (0, 0));

        store.push_event(LogLevel::Info, NOTICE_TARGET, "bg", true, "started");
        store.push_event(
            LogLevel::Warn,
            "archon::main",
            "archon::main",
            false,
            "unknown tool",
        );
        let after_warn = store.seq();
        assert_eq!(store.unread_warn_error_counts(0), (0, 1));
        assert_eq!(store.unread_warn_error_counts(after_warn), (0, 0));

        store.push_event(
            LogLevel::Error,
            "archon::voice",
            "archon::voice",
            false,
            "mic error",
        );
        store.push_event(
            LogLevel::Warn,
            "archon::skills",
            "archon::skills",
            false,
            "bad skill",
        );
        assert_eq!(store.unread_warn_error_counts(after_warn), (1, 1));
        assert_eq!(store.unread_warn_error_counts(0), (1, 2));

        let seq_before_clear = store.seq();
        store.clear();
        assert!(store.seq() > seq_before_clear);
        let (_seq, notices, runtime) = store.snapshot();
        assert!(notices.is_empty());
        assert!(runtime.is_empty());
        assert_eq!(store.unread_warn_error_counts(0), (0, 0));
    }

    #[test]
    fn normalize_filter_directive_scopes_debug_and_trace_to_archon() {
        assert_eq!(normalize_filter_directive("info"), "info");
        assert_eq!(normalize_filter_directive("DEBUG"), "archon=debug,info");
        assert_eq!(normalize_filter_directive("trace"), "archon=trace,info");
        assert_eq!(
            normalize_filter_directive("archon::provider=trace,warn"),
            "archon::provider=trace,warn"
        );
    }

    #[test]
    fn compact_target_strips_archon_prefix_only() {
        assert_eq!(
            compact_target("archon::provider::ollama"),
            "provider::ollama"
        );
        assert_eq!(compact_target("archon"), "archon");
        assert_eq!(compact_target("tts:speak"), "tts:speak");
        assert_eq!(compact_target("ort::session"), "ort::session");
    }

    #[test]
    fn in_memory_layer_captures_tracing_and_notice_events() {
        let store = Arc::new(LogStore::new());
        let subscriber = tracing_subscriber::registry().with(InMemoryLogLayer::new(store.clone()));

        tracing::subscriber::with_default(subscriber, || {
            notice(LogLevel::Info, "tts:speak", "Spoke 42 chars");
            tracing::warn!(target: "archon::config", key = "foo", "Unknown setting");
            tracing::info!(target: "archon::engine", "Regular info");
            tracing::error!(target: "external_crate", "External failure");
        });

        let (_seq, notices, runtime) = store.snapshot();
        assert_eq!(runtime.len(), 4);
        assert_eq!(notices.len(), 2);
        assert_eq!(notices[0].target, "tts:speak");
        assert_eq!(notices[0].message, "Spoke 42 chars");
        assert!(notices[0].is_notice);
        assert_eq!(notices[1].target, "archon::config");
        assert!(notices[1].message.contains("Unknown setting"));
        assert!(notices[1].message.contains("key=foo"));
        assert!(!notices[1].is_notice);
    }
}
