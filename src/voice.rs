//! Managed local voice-to-text sidecar integration (`archon-voice`).
//!
//! Archon runs `archon-voice --json --loop` as a managed child process with piped
//! `stdin`/`stdout`/`stderr`:
//! - `stdout` carries newline-delimited JSON [`VoiceEvent`]s consumed directly
//!   by the TUI's `tokio::select!` event loop.
//! - `stderr` is drained into Archon's `tracing` log so C-level ALSA/PipeWire
//!   and ONNX Runtime diagnostics never corrupt the alternate-screen terminal.
//! - `stdin` carries graceful `{"cmd":"stop"}` commands (and EOF on exit) so
//!   toggling dictation off releases the microphone immediately while letting
//!   any in-progress utterance finish transcribing.

use crate::cli::VoiceCommand;
use crate::config::{
    Config, DEFAULT_VOICE_MODEL_URL, DEFAULT_WHISPER_MODEL_URL, VOICE_ENGINE_MOONSHINE,
    VOICE_ENGINE_WHISPER, VoiceSettings, expand_tilde, format_tilde_path,
};
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot};

/// Maximum time to wait for `archon-voice` to finish flushing its final
/// utterance after receiving a graceful stop command before force-killing it.
const GRACEFUL_STOP_TIMEOUT: Duration = Duration::from_secs(4);

/// Maximum time to wait during immediate shutdown (e.g. TUI exit).
const IMMEDIATE_STOP_TIMEOUT: Duration = Duration::from_millis(300);

const SIDECAR_BIN_NAME: &str = "archon-voice";

/// Structured events emitted by `archon-voice --json` on stdout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum VoiceEvent {
    Loading { model_dir: String },
    Listening,
    Speaking,
    Transcribing,
    Transcript { text: String },
    Error { message: String },
    Stopped,
}

/// High-level voice dictation state displayed in the TUI.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VoiceState {
    #[default]
    Off,
    Loading,
    Listening,
    Speaking,
    Transcribing,
    Stopping,
}

impl VoiceState {
    pub fn is_active(self) -> bool {
        self != Self::Off
    }

    pub fn badge_label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Loading => "MIC loading...",
            Self::Listening => "MIC listening",
            Self::Speaking => "MIC speaking...",
            Self::Transcribing => "MIC transcribing...",
            Self::Stopping => "MIC stopping...",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopMode {
    /// Send `{"cmd":"stop"}\n`, close stdin, and let any in-progress utterance finish.
    Graceful,
    /// Close stdin immediately (EOF) and exit without flushing.
    Immediate,
}

/// Handle to a running `archon-voice` sidecar process.
///
/// Dropping the handle aborts the supervisor task, which drops the underlying
/// `tokio::process::Child` (`kill_on_drop(true)`) so no orphan process or held
/// microphone stream is ever left behind.
pub struct VoiceSession {
    control_tx: Option<oneshot::Sender<StopMode>>,
    supervisor: Option<tokio::task::JoinHandle<()>>,
    stopping: bool,
}

impl VoiceSession {
    /// Validates configuration and spawns the managed `archon-voice` sidecar.
    pub fn start(settings: &VoiceSettings) -> Result<(Self, mpsc::UnboundedReceiver<VoiceEvent>)> {
        let binary = resolve_voice_binary(settings)?;

        let args = if settings.is_whisper() {
            let model_path = settings.resolved_whisper_model_path();
            validate_whisper_model(&model_path)?;
            build_whisper_sidecar_args(
                &model_path,
                settings.resolved_language(),
                settings.whisper_use_gpu,
            )
        } else {
            let model_dir = settings.resolved_model_dir();
            validate_model_dir(&model_dir)?;
            build_sidecar_args(&model_dir, settings.resolved_language())
        };

        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        Self::start_with_command(&binary, &arg_refs)
    }

    /// Spawns a sidecar command directly (also used in tests with mock scripts).
    pub fn start_with_command(
        binary: &Path,
        args: &[&str],
    ) -> Result<(Self, mpsc::UnboundedReceiver<VoiceEvent>)> {
        Self::start_with_command_timeout(binary, args, GRACEFUL_STOP_TIMEOUT)
    }

    fn start_with_command_timeout(
        binary: &Path,
        args: &[&str],
        graceful_stop_timeout: Duration,
    ) -> Result<(Self, mpsc::UnboundedReceiver<VoiceEvent>)> {
        let mut cmd = Command::new(binary);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn voice sidecar '{}'. Build it with `cargo build --features voice --bin archon-voice`.",
                binary.display()
            )
        })?;

        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .context("Voice sidecar stdout pipe unavailable")?;
        let stderr = child
            .stderr
            .take()
            .context("Voice sidecar stderr pipe unavailable")?;

        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let (control_tx, control_rx) = oneshot::channel();

        // Drain stderr into tracing so C-level ALSA / ONNX Runtime diagnostics
        // never leak into the alternate-screen terminal.
        let stderr_task = tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    tracing::debug!(target: "archon_voice", "{trimmed}");
                }
            }
        });

        let supervisor = tokio::spawn(supervise_sidecar(
            child,
            stdin,
            stdout,
            event_tx,
            control_rx,
            stderr_task,
            graceful_stop_timeout,
        ));

        Ok((
            Self {
                control_tx: Some(control_tx),
                supervisor: Some(supervisor),
                stopping: false,
            },
            event_rx,
        ))
    }

    /// Requests a graceful stop without blocking the caller (e.g. TUI toggle-off).
    ///
    /// The sidecar immediately releases the microphone, finishes transcribing
    /// any in-progress utterance, and emits [`VoiceEvent::Stopped`].
    pub fn request_stop(&mut self) {
        self.stopping = true;
        if let Some(tx) = self.control_tx.take() {
            let _ = tx.send(StopMode::Graceful);
        }
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping
    }

    /// Stops the sidecar immediately (used on TUI exit) and waits briefly for
    /// clean teardown before force-killing.
    pub async fn shutdown_now(&mut self) {
        self.stopping = true;
        if let Some(tx) = self.control_tx.take() {
            let _ = tx.send(StopMode::Immediate);
        }
        if let Some(handle) = self.supervisor.take() {
            let mut handle = handle;
            if tokio::time::timeout(
                IMMEDIATE_STOP_TIMEOUT + Duration::from_millis(100),
                &mut handle,
            )
            .await
            .is_err()
            {
                handle.abort();
            }
        }
    }
}

impl Drop for VoiceSession {
    fn drop(&mut self) {
        if let Some(handle) = self.supervisor.take() {
            handle.abort();
        }
    }
}

async fn send_stop_and_close_stdin(stdin: &mut Option<ChildStdin>, mode: StopMode) {
    if let Some(mut child_stdin) = stdin.take() {
        if mode == StopMode::Graceful {
            let _ = child_stdin.write_all(b"{\"cmd\":\"stop\"}\n").await;
            let _ = child_stdin.flush().await;
        }
        drop(child_stdin);
    }
}

async fn supervise_sidecar(
    mut child: Child,
    mut stdin: Option<ChildStdin>,
    stdout: tokio::process::ChildStdout,
    event_tx: mpsc::UnboundedSender<VoiceEvent>,
    mut control_rx: oneshot::Receiver<StopMode>,
    stderr_task: tokio::task::JoinHandle<()>,
    graceful_stop_timeout: Duration,
) {
    let mut lines = BufReader::new(stdout).lines();
    let mut saw_stopped = false;
    let mut saw_error = false;
    let mut stop_mode: Option<StopMode> = None;
    let mut timed_out_stopping = false;

    let stop_deadline = tokio::time::sleep(graceful_stop_timeout);
    tokio::pin!(stop_deadline);

    loop {
        tokio::select! {
            maybe_line = lines.next_line() => {
                match maybe_line {
                    Ok(Some(line)) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<VoiceEvent>(trimmed) {
                            Ok(event) => {
                                match &event {
                                    VoiceEvent::Stopped => saw_stopped = true,
                                    VoiceEvent::Error { .. } => saw_error = true,
                                    _ => {}
                                }
                                if event_tx.send(event).is_err() {
                                    break;
                                }
                                if saw_stopped {
                                    break;
                                }
                            }
                            Err(_) => {
                                // Non-JSON stdout noise from native libs: log, never break TUI.
                                tracing::debug!(target: "archon_voice_stdout", "{trimmed}");
                            }
                        }
                    }
                    Ok(None) | Err(_) => break,
                }
            }
            ctrl = &mut control_rx, if stop_mode.is_none() => {
                let mode = ctrl.unwrap_or(StopMode::Immediate);
                stop_mode = Some(mode);
                send_stop_and_close_stdin(&mut stdin, mode).await;
                if mode == StopMode::Immediate {
                    break;
                }
                stop_deadline
                    .as_mut()
                    .reset(tokio::time::Instant::now() + graceful_stop_timeout);
            }
            () = &mut stop_deadline, if stop_mode == Some(StopMode::Graceful) => {
                tracing::warn!(
                    "archon-voice did not stop within {graceful_stop_timeout:?}; forcing termination."
                );
                timed_out_stopping = true;
                break;
            }
        }
    }

    // Ensure stdin is closed before waiting on child exit.
    drop(stdin);

    let status = if timed_out_stopping {
        let _ = child.kill().await;
        child.wait().await.ok()
    } else {
        let wait_timeout = match stop_mode {
            Some(StopMode::Immediate) => IMMEDIATE_STOP_TIMEOUT,
            Some(StopMode::Graceful) => graceful_stop_timeout,
            None => Duration::from_secs(1),
        };

        match tokio::time::timeout(wait_timeout, child.wait()).await {
            Ok(Ok(status)) => Some(status),
            Ok(Err(e)) => {
                tracing::warn!("Failed waiting for archon-voice exit: {e}");
                None
            }
            Err(_) => {
                tracing::warn!("archon-voice did not exit within {wait_timeout:?}; killing.");
                let _ = child.kill().await;
                child.wait().await.ok()
            }
        }
    };

    stderr_task.abort();

    if stop_mode.is_none()
        && !saw_error
        && let Some(st) = status
        && !st.success()
    {
        let code_desc = st.code().map_or_else(
            || "terminated by signal".to_string(),
            |c| format!("exit code {c}"),
        );
        let _ = event_tx.send(VoiceEvent::Error {
            message: format!("archon-voice exited unexpectedly ({code_desc})."),
        });
    }

    if !saw_stopped {
        let _ = event_tx.send(VoiceEvent::Stopped);
    }
}

/// Locates the `archon-voice` binary using explicit config, sibling executable
/// lookup, and `$PATH` search.
pub fn resolve_voice_binary(settings: &VoiceSettings) -> Result<PathBuf> {
    let bin_name = format!("{SIDECAR_BIN_NAME}{}", std::env::consts::EXE_SUFFIX);

    let configured = settings.binary_path.trim();
    if !configured.is_empty() {
        let path = expand_tilde(configured);
        if path.is_file() {
            return Ok(path);
        }
        bail!(
            "Configured voice.binary_path '{}' does not exist or is not a file.",
            path.display()
        );
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(&bin_name);
        if sibling.is_file() {
            return Ok(sibling);
        }
        // When running integration tests under `target/debug/deps/`, check `target/debug/`.
        if dir.file_name().is_some_and(|n| n == "deps")
            && let Some(parent) = dir.parent()
        {
            let parent_bin = parent.join(&bin_name);
            if parent_bin.is_file() {
                return Ok(parent_bin);
            }
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(&bin_name);
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
        }
    }

    bail!(
        "Could not find `{bin_name}` binary next to `archon` or on PATH.\n\
         Build it with `cargo build --features voice --bin archon-voice`, \
         or set `voice.binary_path` in config.toml."
    );
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Verifies that `model_dir` exists and contains extracted model files.
pub fn validate_model_dir(model_dir: &Path) -> Result<()> {
    if !model_dir.is_dir() {
        bail!(
            "Moonshine model directory not found at '{}'.\n\
             Run `archon voice download` (or extract {DEFAULT_VOICE_MODEL_URL} there).",
            format_tilde_path(model_dir)
        );
    }

    let has_file = std::fs::read_dir(model_dir)
        .with_context(|| format!("Failed to read model directory '{}'", model_dir.display()))?
        .filter_map(Result::ok)
        .any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_none_or(|name| !name.starts_with('.'))
        });

    if !has_file {
        bail!(
            "Moonshine model directory '{}' is empty.\n\
             Run `archon voice download` (or extract {DEFAULT_VOICE_MODEL_URL} there).",
            format_tilde_path(model_dir)
        );
    }

    Ok(())
}

/// Counts non-hidden entries in `dir` if it exists.
fn count_model_files(dir: &Path) -> Option<usize> {
    let rd = std::fs::read_dir(dir).ok()?;
    Some(
        rd.filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_none_or(|name| !name.starts_with('.'))
            })
            .count(),
    )
}

/// Formats a human-readable voice status summary for `/voice status` and
/// `archon voice status`.
pub fn format_voice_status(settings: &VoiceSettings, state: VoiceState) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Voice dictation status: {}", state.badge_label());

    match resolve_voice_binary(settings) {
        Ok(bin) => {
            let _ = writeln!(out, "  Sidecar binary: {}", format_tilde_path(&bin));
        }
        Err(_) => {
            let _ = writeln!(
                out,
                "  Sidecar binary: MISSING (run `cargo build --features voice --bin archon-voice`)"
            );
        }
    }

    if settings.is_whisper() {
        let model_path = settings.resolved_whisper_model_path();
        let display = format_tilde_path(&model_path);
        let _ = writeln!(out, "  Engine:         whisper");
        let _ = writeln!(
            out,
            "  GPU:            {}",
            if settings.whisper_use_gpu {
                "enabled"
            } else {
                "disabled"
            }
        );
        match std::fs::metadata(&model_path) {
            Ok(m) if m.is_file() && m.len() > 0 => {
                let mb = m.len() as f64 / (1024.0 * 1024.0);
                let _ = writeln!(out, "  Model file:     {display} ({mb:.1} MiB)");
            }
            _ => {
                let _ = writeln!(
                    out,
                    "  Model file:     {display} (MISSING — run `archon voice download --engine whisper`)"
                );
            }
        }
    } else {
        let model_dir = settings.resolved_model_dir();
        let model_display = format_tilde_path(&model_dir);
        let _ = writeln!(out, "  Engine:         moonshine");
        match count_model_files(&model_dir) {
            Some(n) if n > 0 => {
                let _ = writeln!(out, "  Model dir:      {model_display} ({n} entries)");
            }
            Some(_) => {
                let _ = writeln!(
                    out,
                    "  Model dir:      {model_display} (EMPTY — run `archon voice download`)"
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "  Model dir:      {model_display} (MISSING — run `archon voice download`)"
                );
            }
        }
    }

    let _ = writeln!(out, "  Language:       {}", settings.resolved_language());
    let mode = if settings.auto_submit {
        "auto-submit when idle"
    } else {
        "stage in prompt box (review before send)"
    };
    let _ = write!(out, "  Dictation mode: {mode}");
    let auto_stop = if settings.auto_stop {
        format!(
            "on (closes after {}s of silence)",
            settings.auto_stop_delay_secs
        )
    } else {
        "off (stays open until toggled off)".to_string()
    };
    let _ = writeln!(out, "\n  Auto-stop:      {auto_stop}");
    out
}

/// Builds the CLI arguments for the managed TUI `archon-voice` sidecar.
///
/// Passes `--loop` because the standalone `archon-voice` CLI defaults to
/// one-shot capture, whereas the TUI manages session lifetime itself via
/// `voice.auto_stop` / `voice.auto_stop_delay_secs` and manual toggling.
fn build_sidecar_args(model_dir: &Path, language: &str) -> Vec<String> {
    vec![
        "--json".to_string(),
        "--loop".to_string(),
        "--model-dir".to_string(),
        model_dir.to_string_lossy().into_owned(),
        "--language".to_string(),
        language.to_string(),
    ]
}

/// Builds the CLI arguments for the managed TUI `archon-voice` sidecar when the
/// Whisper engine is active.
fn build_whisper_sidecar_args(model_path: &Path, language: &str, use_gpu: bool) -> Vec<String> {
    let mut args = vec![
        "--json".to_string(),
        "--loop".to_string(),
        "--engine".to_string(),
        VOICE_ENGINE_WHISPER.to_string(),
        "--whisper-model".to_string(),
        model_path.to_string_lossy().into_owned(),
        "--language".to_string(),
        language.to_string(),
    ];
    if use_gpu {
        args.push("--gpu".to_string());
    }
    args
}

/// Verifies that the Whisper GGML model file exists and is non-empty.
pub fn validate_whisper_model(model_path: &Path) -> Result<()> {
    if !model_path.is_file() {
        bail!(
            "Whisper model file not found at '{}'.\n\
             Run `archon voice download --engine whisper` (or download a GGML model there).",
            format_tilde_path(model_path)
        );
    }

    let size = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        bail!(
            "Whisper model file '{}' is empty.",
            format_tilde_path(model_path)
        );
    }

    Ok(())
}

/// Finds the extracted model root inside `extract_dir` (either a single nested
/// subdirectory like `moonshine-base/` or `extract_dir` itself).
fn resolve_extracted_model_root(extract_dir: &Path) -> Result<PathBuf> {
    let entries: Vec<PathBuf> = std::fs::read_dir(extract_dir)
        .with_context(|| format!("Failed to read '{}'", extract_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_none_or(|name| !name.starts_with('.'))
        })
        .collect();

    if entries.is_empty() {
        bail!("Downloaded archive extracted no files.");
    }

    let candidate = if entries.len() == 1 && entries[0].is_dir() {
        entries[0].clone()
    } else {
        extract_dir.to_path_buf()
    };

    let has_onnx = std::fs::read_dir(&candidate)
        .with_context(|| format!("Failed to inspect '{}'", candidate.display()))?
        .filter_map(Result::ok)
        .any(|e| {
            e.path()
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
        });

    if !has_onnx {
        bail!(
            "Extracted archive at '{}' does not contain any `.onnx` model files.",
            candidate.display()
        );
    }

    Ok(candidate)
}

/// Downloads and extracts the Moonshine base model archive into `dest`.
pub async fn download_moonshine_model(dest: &Path, force: bool) -> Result<()> {
    if !force && validate_model_dir(dest).is_ok() {
        println!(
            "Moonshine model is already installed at '{}' (pass --force to re-download).",
            format_tilde_path(dest)
        );
        return Ok(());
    }

    let parent = dest
        .parent()
        .context("Voice model directory must have a parent directory")?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create directory '{}'", parent.display()))?;

    // Stage inside `parent` so the final `rename` stays on the same filesystem
    // (avoids EXDEV when `/tmp` is tmpfs and `$HOME` is on disk).
    let staging = tempfile::Builder::new()
        .prefix(".archon-voice-download-")
        .tempdir_in(parent)
        .with_context(|| {
            format!(
                "Failed to create staging directory in '{}'",
                parent.display()
            )
        })?;

    let archive_path = staging.path().join("moonshine-base.tar.gz");
    let extract_dir = staging.path().join("extracted");
    std::fs::create_dir_all(&extract_dir)?;

    println!("Downloading Moonshine base model from {DEFAULT_VOICE_MODEL_URL}...");
    let client = reqwest::Client::new();
    let resp = client
        .get(DEFAULT_VOICE_MODEL_URL)
        .send()
        .await
        .context("Failed to connect to model download server")?
        .error_for_status()
        .context("Model download failed")?;

    let total_bytes = resp.content_length();
    let mut file = tokio::fs::File::create(&archive_path)
        .await
        .with_context(|| format!("Failed to create '{}'", archive_path.display()))?;

    let mut downloaded: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("Error while downloading model archive")?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;
    }
    file.flush().await?;
    drop(file);

    let mb = downloaded as f64 / (1024.0 * 1024.0);
    if let Some(total) = total_bytes {
        let total_mb = total as f64 / (1024.0 * 1024.0);
        println!("Downloaded {mb:.1} / {total_mb:.1} MiB. Extracting...");
    } else {
        println!("Downloaded {mb:.1} MiB. Extracting...");
    }

    let tar_output = Command::new("tar")
        .arg("-xzf")
        .arg(&archive_path)
        .arg("-C")
        .arg(&extract_dir)
        .output()
        .await
        .context("Failed to execute `tar` to extract the model archive")?;

    if !tar_output.status.success() {
        let stderr = String::from_utf8_lossy(&tar_output.stderr);
        bail!("`tar -xzf` failed: {}", stderr.trim());
    }

    let model_root = resolve_extracted_model_root(&extract_dir)?;

    if dest.exists() {
        std::fs::remove_dir_all(dest)
            .with_context(|| format!("Failed to replace existing '{}'", dest.display()))?;
    }

    std::fs::rename(&model_root, dest).with_context(|| {
        format!(
            "Failed to move extracted model from '{}' to '{}'",
            model_root.display(),
            dest.display()
        )
    })?;

    println!(
        "Installed Moonshine base model to '{}'.",
        format_tilde_path(dest)
    );
    Ok(())
}

/// Resolves the target engine for a download request: an explicit `--engine`
/// value wins, otherwise the configured `voice.engine` is used.
fn resolve_download_engine(
    explicit: Option<&str>,
    settings: &VoiceSettings,
) -> Result<&'static str> {
    let raw = match explicit {
        Some(e) => e.trim().to_ascii_lowercase(),
        None => settings.resolved_engine().to_string(),
    };
    match raw.as_str() {
        VOICE_ENGINE_WHISPER => Ok(VOICE_ENGINE_WHISPER),
        VOICE_ENGINE_MOONSHINE => Ok(VOICE_ENGINE_MOONSHINE),
        other => bail!("Unknown voice engine '{other}' (expected 'moonshine' or 'whisper')."),
    }
}

/// Downloads the Whisper GGML model file to `dest` (a single-file download,
/// unlike Moonshine's extracted ONNX directory).
pub async fn download_whisper_model(dest: &Path, force: bool) -> Result<()> {
    let already = dest.is_file()
        && std::fs::metadata(dest)
            .map(|m| m.len() > 0)
            .unwrap_or(false);
    if !force && already {
        println!(
            "Whisper model is already installed at '{}' (pass --force to re-download).",
            format_tilde_path(dest)
        );
        return Ok(());
    }

    let parent = dest
        .parent()
        .context("Whisper model path must have a parent directory")?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create directory '{}'", parent.display()))?;

    // Stage in the same directory so the final `rename` stays on one filesystem.
    // Remove the partial staging file automatically if the download fails or is
    // cancelled before the atomic rename completes.
    struct StagingFileGuard {
        path: Option<PathBuf>,
    }
    impl StagingFileGuard {
        fn disarm(&mut self) {
            self.path = None;
        }
    }
    impl Drop for StagingFileGuard {
        fn drop(&mut self) {
            if let Some(path) = self.path.take() {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("whisper.bin");
    let staging = dest.with_file_name(format!(".{file_name}.part"));
    let mut staging_guard = StagingFileGuard {
        path: Some(staging.clone()),
    };

    println!("Downloading Whisper model from {DEFAULT_WHISPER_MODEL_URL}...");
    let client = reqwest::Client::new();
    let resp = client
        .get(DEFAULT_WHISPER_MODEL_URL)
        .send()
        .await
        .context("Failed to connect to model download server")?
        .error_for_status()
        .context("Model download failed")?;

    let total_bytes = resp.content_length();
    let mut file = tokio::fs::File::create(&staging)
        .await
        .with_context(|| format!("Failed to create '{}'", staging.display()))?;

    let mut downloaded: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.context("Error while downloading model file")?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;
    }
    file.flush().await?;
    drop(file);

    if dest.exists() {
        std::fs::remove_file(dest)
            .with_context(|| format!("Failed to replace existing '{}'", dest.display()))?;
    }
    std::fs::rename(&staging, dest).with_context(|| {
        format!(
            "Failed to move Whisper model into place at '{}'",
            dest.display()
        )
    })?;
    staging_guard.disarm();

    let mb = downloaded as f64 / (1024.0 * 1024.0);
    if let Some(total) = total_bytes {
        let total_mb = total as f64 / (1024.0 * 1024.0);
        println!("Downloaded {mb:.1} / {total_mb:.1} MiB.");
    } else {
        println!("Downloaded {mb:.1} MiB.");
    }
    println!("Installed Whisper model to '{}'.", format_tilde_path(dest));
    Ok(())
}

/// Dispatches `archon voice <subcommand>` from the CLI.
pub async fn handle_command(cmd: VoiceCommand, config: &Config) -> Result<()> {
    match cmd {
        VoiceCommand::Download { force, engine } => {
            let target = resolve_download_engine(engine.as_deref(), &config.voice)?;
            if target == VOICE_ENGINE_WHISPER {
                let dest = config.voice.resolved_whisper_model_path();
                download_whisper_model(&dest, force).await
            } else {
                let dest = config.voice.resolved_model_dir();
                download_moonshine_model(&dest, force).await
            }
        }
        VoiceCommand::Status => {
            println!("{}", format_voice_status(&config.voice, VoiceState::Off));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn voice_event_json_roundtrip() {
        let cases = [
            (
                r#"{"event":"loading","model_dir":"/tmp/m"}"#,
                VoiceEvent::Loading {
                    model_dir: "/tmp/m".into(),
                },
            ),
            (r#"{"event":"listening"}"#, VoiceEvent::Listening),
            (r#"{"event":"speaking"}"#, VoiceEvent::Speaking),
            (r#"{"event":"transcribing"}"#, VoiceEvent::Transcribing),
            (
                r#"{"event":"transcript","text":"fix the borrow checker error"}"#,
                VoiceEvent::Transcript {
                    text: "fix the borrow checker error".into(),
                },
            ),
            (
                r#"{"event":"error","message":"no mic"}"#,
                VoiceEvent::Error {
                    message: "no mic".into(),
                },
            ),
            (r#"{"event":"stopped"}"#, VoiceEvent::Stopped),
        ];

        for (raw, expected) in cases {
            let parsed: VoiceEvent = serde_json::from_str(raw).unwrap();
            assert_eq!(parsed, expected);
            let serialized = serde_json::to_string(&expected).unwrap();
            assert_eq!(serialized, raw);
        }
    }

    #[test]
    fn voice_settings_defaults_and_overrides() {
        let settings = VoiceSettings::default();
        assert!(!settings.auto_submit);
        assert!(settings.auto_stop);
        assert_eq!(settings.auto_stop_delay_secs, 3);
        assert_eq!(settings.resolved_language(), "en");
        assert!(!settings.is_whisper());
        assert!(settings.whisper_use_gpu);
        let default_dir = settings.resolved_model_dir();
        assert!(
            default_dir.ends_with("archon/models/moonshine-base"),
            "got: {}",
            default_dir.display()
        );

        let custom = VoiceSettings {
            model_dir: "/opt/moonshine".into(),
            binary_path: String::new(),
            language: "fr".into(),
            auto_submit: true,
            auto_stop: false,
            auto_stop_delay_secs: 5,
            engine: crate::config::VOICE_ENGINE_WHISPER.into(),
            whisper_model_path: "/opt/whisper.bin".into(),
            whisper_use_gpu: true,
        };
        assert_eq!(custom.resolved_model_dir(), PathBuf::from("/opt/moonshine"));
        assert_eq!(custom.resolved_language(), "fr");
        assert!(custom.auto_submit);
        assert!(!custom.auto_stop);
        assert_eq!(custom.auto_stop_delay_secs, 5);
        assert!(custom.is_whisper());
        assert_eq!(
            custom.resolved_engine(),
            crate::config::VOICE_ENGINE_WHISPER
        );
        assert_eq!(
            custom.resolved_whisper_model_path(),
            PathBuf::from("/opt/whisper.bin")
        );
    }

    #[test]
    fn sidecar_args_pass_json_and_loop_for_tui_managed_lifetime() {
        let args = build_sidecar_args(Path::new("/opt/moonshine"), "fr");
        assert_eq!(
            args,
            vec![
                "--json",
                "--loop",
                "--model-dir",
                "/opt/moonshine",
                "--language",
                "fr",
            ]
        );
    }

    #[test]
    fn whisper_sidecar_args_pass_engine_model_and_gpu() {
        let args = build_whisper_sidecar_args(Path::new("/opt/w.bin"), "en", true);
        assert_eq!(
            args,
            vec![
                "--json",
                "--loop",
                "--engine",
                "whisper",
                "--whisper-model",
                "/opt/w.bin",
                "--language",
                "en",
                "--gpu",
            ]
        );

        let no_gpu = build_whisper_sidecar_args(Path::new("/opt/w.bin"), "en", false);
        assert!(!no_gpu.iter().any(|a| a == "--gpu"));
    }

    #[test]
    fn resolve_download_engine_prefers_explicit_then_config() {
        let moonshine = VoiceSettings::default();
        assert_eq!(
            resolve_download_engine(None, &moonshine).unwrap(),
            "moonshine"
        );
        assert_eq!(
            resolve_download_engine(Some("whisper"), &moonshine).unwrap(),
            "whisper"
        );
        assert_eq!(
            resolve_download_engine(Some("WHISPER"), &moonshine).unwrap(),
            "whisper"
        );

        let whisper = VoiceSettings {
            engine: "whisper".into(),
            ..VoiceSettings::default()
        };
        assert_eq!(resolve_download_engine(None, &whisper).unwrap(), "whisper");
        // Explicit moonshine overrides a whisper config.
        assert_eq!(
            resolve_download_engine(Some("moonshine"), &whisper).unwrap(),
            "moonshine"
        );

        assert!(resolve_download_engine(Some("parakeet"), &moonshine).is_err());
    }

    #[test]
    fn validate_model_dir_checks_existence_and_contents() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("does-not-exist");
        assert!(validate_model_dir(&missing).is_err());

        let empty = tmp.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(validate_model_dir(&empty).is_err());

        std::fs::write(empty.join("encoder_model.onnx"), b"stub").unwrap();
        assert!(validate_model_dir(&empty).is_ok());
    }

    #[test]
    fn resolve_extracted_model_root_handles_nested_and_flat_archives() {
        let tmp = tempfile::tempdir().unwrap();
        let nested = tmp.path().join("nested");
        let inner = nested.join("moonshine-base");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(inner.join("encoder.onnx"), b"ok").unwrap();
        assert_eq!(resolve_extracted_model_root(&nested).unwrap(), inner);

        let flat = tmp.path().join("flat");
        std::fs::create_dir_all(&flat).unwrap();
        std::fs::write(flat.join("encoder.onnx"), b"ok").unwrap();
        assert_eq!(resolve_extracted_model_root(&flat).unwrap(), flat);

        let invalid = tmp.path().join("invalid");
        std::fs::create_dir_all(&invalid).unwrap();
        std::fs::write(invalid.join("readme.txt"), b"no onnx").unwrap();
        assert!(resolve_extracted_model_root(&invalid).is_err());
    }

    #[test]
    fn resolve_voice_binary_respects_explicit_path() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = VoiceSettings {
            binary_path: tmp
                .path()
                .join("missing-bin")
                .to_string_lossy()
                .into_owned(),
            ..VoiceSettings::default()
        };
        assert!(resolve_voice_binary(&missing).is_err());

        let fake_bin = tmp.path().join("archon-voice");
        std::fs::write(&fake_bin, b"#!/bin/sh\n").unwrap();
        let valid = VoiceSettings {
            binary_path: fake_bin.to_string_lossy().into_owned(),
            ..VoiceSettings::default()
        };
        assert_eq!(resolve_voice_binary(&valid).unwrap(), fake_bin);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sidecar_streams_json_isolates_stderr_and_stops_gracefully() {
        // Simulated sidecar: emits noisy ALSA stderr, streams events, waits for
        // stdin `stop`, flushes a final transcript, and emits `stopped`.
        let script = r#"
            echo "ALSA lib pcm.c:2664:(snd_pcm_open_noupdate) Unknown PCM" >&2
            echo '{"event":"loading","model_dir":"/tmp/test"}'
            echo '{"event":"listening"}'
            echo '{"event":"speaking"}'
            read line
            echo '{"event":"transcript","text":"final flushed words"}'
            echo '{"event":"stopped"}'
        "#;

        let (mut session, mut rx) =
            VoiceSession::start_with_command(Path::new("/bin/sh"), &["-c", script]).unwrap();

        assert_eq!(
            rx.recv().await,
            Some(VoiceEvent::Loading {
                model_dir: "/tmp/test".into()
            })
        );
        assert_eq!(rx.recv().await, Some(VoiceEvent::Listening));
        assert_eq!(rx.recv().await, Some(VoiceEvent::Speaking));

        session.request_stop();
        assert!(session.is_stopping());

        assert_eq!(
            rx.recv().await,
            Some(VoiceEvent::Transcript {
                text: "final flushed words".into()
            })
        );
        assert_eq!(rx.recv().await, Some(VoiceEvent::Stopped));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sidecar_reports_unexpected_crash_cleanly() {
        let script = r#"
            echo "ORT fatal warning" >&2
            exit 42
        "#;

        let (_session, mut rx) =
            VoiceSession::start_with_command(Path::new("/bin/sh"), &["-c", script]).unwrap();

        let first = rx.recv().await.unwrap();
        match first {
            VoiceEvent::Error { message } => {
                assert!(message.contains("42"), "got: {message}");
            }
            other => panic!("expected Error event, got {other:?}"),
        }
        assert_eq!(rx.recv().await, Some(VoiceEvent::Stopped));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sidecar_force_kills_unresponsive_child_on_graceful_stop_timeout() {
        // Simulates a stalled sidecar that keeps stdout open and ignores stdin.
        let script = r#"
            echo '{"event":"listening"}'
            exec sleep 60
        "#;

        let (mut session, mut rx) = VoiceSession::start_with_command_timeout(
            Path::new("/bin/sh"),
            &["-c", script],
            Duration::from_millis(150),
        )
        .unwrap();

        assert_eq!(rx.recv().await, Some(VoiceEvent::Listening));
        session.request_stop();

        let stopped = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("graceful stop must not hang when sidecar ignores stop");
        assert_eq!(stopped, Some(VoiceEvent::Stopped));
    }
}
