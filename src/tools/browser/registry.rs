use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::{Mutex, oneshot};
use tokio::time::{Instant, sleep};
use tracing::{debug, info, warn};

use super::cdp::{
    CdpSession, REALISTIC_UA, find_chrome_binary, list_page_targets, random_window_size,
    resolve_page_target,
};
use super::event_hub::{BrowserEventHub, send_browser_close};
use super::types::CDP_START_TIMEOUT_SECS;
use crate::config::expand_tilde;
use crate::processes::{ProcessRegistry, SpawnOptions};

// ── Persistent browser runtime helpers ──────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct BrowserLaunchMeta {
    pub pid: u32,
    pub port: u16,
    pub profile_dir: String,
    pub launch_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub systemd_unit: Option<String>,
    pub started_at_ms: i64,
}

impl BrowserLaunchMeta {
    pub(crate) fn status_label(&self) -> String {
        match &self.systemd_unit {
            Some(unit) => format!("CDP (persistent, {unit}, pid {})", self.pid),
            None => format!("CDP (persistent, {}, pid {})", self.launch_mode, self.pid),
        }
    }
}

fn browser_runtime_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("archon");
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("archon")
}

fn browser_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("archon")
}

fn launch_lock_path(port: u16) -> PathBuf {
    browser_runtime_dir().join(format!("browser-{port}.lock"))
}

fn launch_meta_path(port: u16) -> PathBuf {
    browser_runtime_dir().join(format!("browser-{port}.json"))
}

fn chrome_log_path(port: u16) -> PathBuf {
    browser_cache_dir().join(format!("chrome-cdp-{port}.log"))
}

fn write_launch_meta(meta: &BrowserLaunchMeta) {
    let path = launch_meta_path(meta.port);
    if let Some(parent) = path.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        debug!(
            "Failed to create runtime dir for browser metadata {}: {e}",
            parent.display()
        );
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(meta)
        && let Err(e) = std::fs::write(&path, json)
    {
        debug!("Failed to write browser metadata {}: {e}", path.display());
    }
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    let Ok(pid) = i32::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: `kill(pid, 0)` performs existence/permission checks without
    // delivering a signal.
    let rc = unsafe { kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    // EPERM means the process exists even though we cannot signal it.
    std::io::Error::last_os_error().kind() == std::io::ErrorKind::PermissionDenied
}

#[cfg(not(unix))]
fn is_pid_alive(pid: u32) -> bool {
    pid > 0
}

fn read_launch_meta(port: u16) -> Option<BrowserLaunchMeta> {
    let raw = std::fs::read_to_string(launch_meta_path(port)).ok()?;
    let meta: BrowserLaunchMeta = serde_json::from_str(&raw).ok()?;
    if !is_pid_alive(meta.pid) {
        remove_launch_meta(port);
        return None;
    }
    Some(meta)
}

fn remove_launch_meta(port: u16) {
    let _ = std::fs::remove_file(launch_meta_path(port));
}

/// Exclusive cross-process file lock guarding Chrome launch on a given CDP port
/// so concurrent Archon sessions never race to spawn two Chrome processes
/// against the same `--user-data-dir`.
struct LaunchLockGuard {
    _file: std::fs::File,
}

impl LaunchLockGuard {
    async fn acquire(port: u16) -> Result<Self> {
        let path = launch_lock_path(port);
        let file = tokio::task::spawn_blocking(move || -> Result<std::fs::File> {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create browser runtime dir {}", parent.display())
                })?;
            }
            let file = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&path)
                .with_context(|| {
                    format!("Failed to open browser launch lock {}", path.display())
                })?;
            file.lock().with_context(|| {
                format!("Failed to acquire browser launch lock {}", path.display())
            })?;
            Ok(file)
        })
        .await
        .context("Browser launch lock task panicked")??;
        Ok(Self { _file: file })
    }
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Returns the `systemd-run` binary path when running on Linux with an active
/// systemd user session bus, so we can launch Chrome in its own transient scope
/// unit (`archon-browser-{port}.scope`).
#[cfg(target_os = "linux")]
pub(crate) fn systemd_run_available() -> Option<PathBuf> {
    let bin = find_in_path("systemd-run")?;
    let has_dbus_env = std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some_and(|v| !v.is_empty());
    let has_runtime_bus = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .is_some_and(|dir| PathBuf::from(dir).join("bus").exists());
    (has_dbus_env || has_runtime_bus).then_some(bin)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn systemd_run_available() -> Option<PathBuf> {
    None
}

pub(crate) fn build_systemd_scope_args(
    port: u16,
    chrome_bin: &Path,
    chrome_args: &[String],
) -> (String, Vec<String>) {
    let unit_base = format!("archon-browser-{port}");
    let unit_name = format!("{unit_base}.scope");
    let mut args = vec![
        "--user".into(),
        "--scope".into(),
        "--collect".into(),
        "--quiet".into(),
        format!("--description=Archon persistent Chrome (CDP port {port})"),
        format!("--unit={unit_base}"),
        "--".into(),
        chrome_bin.to_string_lossy().into_owned(),
    ];
    args.extend(chrome_args.iter().cloned());
    (unit_name, args)
}

fn open_chrome_log_stdio(port: u16) -> (Stdio, Stdio, Option<PathBuf>) {
    let path = chrome_log_path(port);
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return (Stdio::null(), Stdio::null(), None);
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)
    {
        Ok(out_file) => match out_file.try_clone() {
            Ok(err_file) => (Stdio::from(out_file), Stdio::from(err_file), Some(path)),
            Err(_) => (Stdio::from(out_file), Stdio::null(), Some(path)),
        },
        Err(_) => (Stdio::null(), Stdio::null(), None),
    }
}

fn tail_log_file(path: Option<&Path>, max_lines: usize) -> String {
    let Some(path) = path else {
        return String::new();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

#[cfg(unix)]
fn configure_detached_session(cmd: &mut tokio::process::Command) {
    // SAFETY: `setsid()` is async-signal-safe and takes no pointers or shared
    // memory; calling it in `pre_exec` places Chrome in its own Unix session
    // and process group so it is unaffected by terminal SIGHUP or Archon exit.
    unsafe {
        cmd.pre_exec(|| {
            unsafe extern "C" {
                fn setsid() -> i32;
            }
            if setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(not(unix))]
fn configure_detached_session(_cmd: &mut tokio::process::Command) {}

#[derive(Debug)]
enum DetachedLaunchError {
    SpawnFailed(anyhow::Error),
    ExitedEarly {
        status: Option<ExitStatus>,
        log_tail: String,
    },
    TimedOut {
        log_tail: String,
    },
}

impl std::fmt::Display for DetachedLaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SpawnFailed(e) => write!(f, "failed to spawn process: {e}"),
            Self::ExitedEarly { status, log_tail } => {
                write!(
                    f,
                    "process exited before CDP was ready (status: {status:?})"
                )?;
                if !log_tail.is_empty() {
                    write!(f, "\n{log_tail}")?;
                }
                Ok(())
            }
            Self::TimedOut { log_tail } => {
                write!(f, "timed out waiting for CDP endpoint")?;
                if !log_tail.is_empty() {
                    write!(f, "\n{log_tail}")?;
                }
                Ok(())
            }
        }
    }
}

async fn launch_detached_once(
    program: &Path,
    args: &[String],
    port: u16,
) -> std::result::Result<u32, DetachedLaunchError> {
    let (stdout, stderr, log_path) = open_chrome_log_stdio(port);
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .kill_on_drop(false);
    configure_detached_session(&mut cmd);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn '{}'", program.display()))
        .map_err(DetachedLaunchError::SpawnFailed)?;
    let pid = child.id().unwrap_or(0);

    // Lightweight reaper task: if Chrome exits while this Archon process is
    // still running, `child.wait()` reaps it cleanly (avoiding zombies). If
    // Archon exits first, `kill_on_drop(false)` leaves Chrome running and
    // reparented to init / systemd --user.
    let (exit_tx, mut exit_rx) = oneshot::channel::<Option<ExitStatus>>();
    tokio::spawn(async move {
        let status = child.wait().await.ok();
        let _ = exit_tx.send(status);
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(500))
        .build()
        .map_err(|e| DetachedLaunchError::SpawnFailed(e.into()))?;
    let url = format!("http://127.0.0.1:{port}/json");
    let deadline = Instant::now() + Duration::from_secs(CDP_START_TIMEOUT_SECS);

    while Instant::now() < deadline {
        if let Ok(resp) = client.get(&url).send().await
            && resp.status().is_success()
        {
            return Ok(pid);
        }
        if let Ok(status) = exit_rx.try_recv() {
            // Chrome exits 0 immediately when handing off to an existing
            // instance sharing the same profile; re-check CDP once before failing.
            if let Ok(resp) = client.get(&url).send().await
                && resp.status().is_success()
            {
                return Ok(pid);
            }
            let log_tail = tail_log_file(log_path.as_deref(), 20);
            return Err(DetachedLaunchError::ExitedEarly { status, log_tail });
        }
        sleep(Duration::from_millis(100)).await;
    }

    // Do not leave a hung, half-started Chrome behind on startup timeout.
    #[cfg(unix)]
    if pid > 0 {
        crate::processes::kill_process_group(pid);
    }

    let log_tail = tail_log_file(log_path.as_deref(), 20);
    Err(DetachedLaunchError::TimedOut { log_tail })
}

async fn spawn_detached_chrome(
    chrome_bin: &Path,
    chrome_args: &[String],
    port: u16,
    profile: &Path,
) -> Result<()> {
    let profile_str = profile.to_string_lossy().into_owned();

    // Prefer launching inside a transient systemd user scope on Linux for full
    // cgroup isolation and `systemctl --user` observability, falling back to a
    // direct `setsid()` detached launch if unavailable or if systemd-run fails.
    if let Some(systemd_run) = systemd_run_available() {
        let (unit_name, sd_args) = build_systemd_scope_args(port, chrome_bin, chrome_args);
        info!(
            "Spawning persistent Chrome via systemd-run scope '{}': {} {}",
            unit_name,
            chrome_bin.display(),
            chrome_args.join(" ")
        );
        match launch_detached_once(&systemd_run, &sd_args, port).await {
            Ok(pid) => {
                write_launch_meta(&BrowserLaunchMeta {
                    pid,
                    port,
                    profile_dir: profile_str,
                    launch_mode: "systemd-scope".into(),
                    systemd_unit: Some(unit_name),
                    started_at_ms: chrono::Utc::now().timestamp_millis(),
                });
                return Ok(());
            }
            Err(e) => {
                if BrowserRegistry::cdp_reachable(port).await {
                    return Ok(());
                }
                warn!(
                    "systemd-run --user --scope launch failed ({e}); falling back to direct setsid() launch"
                );
            }
        }
    }

    info!(
        "Spawning persistent detached Chrome (setsid): {} {}",
        chrome_bin.display(),
        chrome_args.join(" ")
    );
    match launch_detached_once(chrome_bin, chrome_args, port).await {
        Ok(pid) => {
            write_launch_meta(&BrowserLaunchMeta {
                pid,
                port,
                profile_dir: profile_str,
                launch_mode: "setsid".into(),
                systemd_unit: None,
                started_at_ms: chrono::Utc::now().timestamp_millis(),
            });
            Ok(())
        }
        Err(e) => {
            bail!("Failed to launch persistent Chrome on CDP port {port}: {e}");
        }
    }
}

// ── BrowserRegistry ─────────────────────────────────────────────────────────

pub struct BrowserRegistry {
    pub session: Mutex<Option<Arc<CdpSession>>>,
    hub: Mutex<Option<Arc<BrowserEventHub>>>,
}

impl BrowserRegistry {
    #[cfg(test)]
    pub(crate) fn new_for_test() -> Self {
        Self {
            session: Mutex::new(None),
            hub: Mutex::new(None),
        }
    }

    pub fn global() -> Arc<Self> {
        static INSTANCE: OnceLock<Arc<BrowserRegistry>> = OnceLock::new();
        INSTANCE
            .get_or_init(|| {
                Arc::new(Self {
                    session: Mutex::new(None),
                    hub: Mutex::new(None),
                })
            })
            .clone()
    }

    /// Ensure the persistent `BrowserEventHub` is connected to Chrome on `port`.
    pub async fn ensure_hub(&self, port: u16) -> Result<Arc<BrowserEventHub>> {
        let mut guard = self.hub.lock().await;
        if let Some(ref existing) = *guard {
            if existing.port == port && existing.is_connected() {
                return Ok(Arc::clone(existing));
            }
            existing.close();
            *guard = None;
        }
        let hub = BrowserEventHub::connect(port).await?;
        *guard = Some(Arc::clone(&hub));
        Ok(hub)
    }

    pub async fn current_hub(&self, port: u16) -> Option<Arc<BrowserEventHub>> {
        let guard = self.hub.lock().await;
        guard
            .as_ref()
            .filter(|h| h.port == port && h.is_connected())
            .cloned()
    }

    /// `true` if a CDP endpoint is already serving on `port`.
    pub(crate) async fn cdp_reachable(port: u16) -> bool {
        reqwest::get(format!("http://127.0.0.1:{port}/json"))
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    /// Wait for a freshly spawned managed Chrome (non-persistent mode) to
    /// expose its CDP endpoint on `port`. Bails early if the Chrome job exited
    /// before it was ready.
    async fn wait_for_cdp_ready(port: u16, job_id: &str) -> Result<()> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(500))
            .build()?;
        let url = format!("http://127.0.0.1:{port}/json");
        let deadline = Instant::now() + Duration::from_secs(CDP_START_TIMEOUT_SECS);
        let reg = ProcessRegistry::global();

        while Instant::now() < deadline {
            let job_finished = reg
                .list()
                .await
                .into_iter()
                .find(|j| j.id == job_id)
                .is_some_and(|j| j.finished);
            if job_finished {
                let out = reg.output(job_id, 20).await.unwrap_or_default();
                bail!(
                    "Managed Chrome exited before its CDP endpoint was ready (job {job_id}).\n{out}"
                );
            }
            if let Ok(resp) = client.get(&url).send().await
                && resp.status().is_success()
            {
                return Ok(());
            }
            sleep(Duration::from_millis(100)).await;
        }

        let out = reg.output(job_id, 20).await.unwrap_or_default();
        bail!("Timed out waiting for managed Chrome to serve CDP at {url}\n{out}");
    }

    /// Connect to Chrome over CDP on `port`.
    ///
    /// Attaches if a Chrome with remote debugging is already listening.
    /// Otherwise spawns a visible Chrome instance:
    /// - When `persistent` is `true` (default): launches Chrome detached
    ///   (`systemd-run --user --scope` on Linux when available, with `setsid()`
    ///   fallback) under a cross-process file lock so it survives Archon exit
    ///   and any Archon session can connect to it.
    /// - When `persistent` is `false`: spawns Chrome as a `ProcessRegistry`
    ///   background job owned by this Archon process and terminated on exit.
    pub async fn connect_cdp(
        port: u16,
        profile_dir: &str,
        persistent: bool,
    ) -> Result<Arc<CdpSession>> {
        // Fast path: attach to an already-running Chrome without acquiring any lock.
        if Self::cdp_reachable(port).await {
            return Ok(Arc::new(CdpSession::connect(port).await?));
        }

        let _lock = LaunchLockGuard::acquire(port).await?;

        // Re-check after acquiring the lock: another Archon session may have
        // launched Chrome while we were waiting.
        if Self::cdp_reachable(port).await {
            return Ok(Arc::new(CdpSession::connect(port).await?));
        }

        let chrome_bin = find_chrome_binary().with_context(|| {
            format!(
                "Nothing is listening on CDP port {port} and no Chrome/Chromium binary was found. \n\
                 Install one (e.g. google-chrome-stable), set CHROME_BIN, or start Chrome manually \n\
                 with --remote-debugging-port={port}"
            )
        })?;

        let profile = expand_tilde(profile_dir);
        std::fs::create_dir_all(&profile).with_context(|| {
            format!(
                "Failed to create CDP profile directory {}",
                profile.display()
            )
        })?;

        let args: Vec<String> = vec![
            format!("--remote-debugging-port={port}"),
            format!("--user-data-dir={}", profile.display()),
            "--remote-allow-origins=*".into(),
            "--no-first-run".into(),
            "--no-default-browser-check".into(),
            format!("--window-size={}", random_window_size()),
            format!("--user-agent={REALISTIC_UA}"),
            "about:blank".into(),
        ];

        if persistent {
            spawn_detached_chrome(&chrome_bin, &args, port, &profile).await?;
            return Ok(Arc::new(CdpSession::connect(port).await?));
        }

        let reg = ProcessRegistry::global();
        let job = reg
            .start_with(&SpawnOptions {
                command: chrome_bin.to_string_lossy().into_owned(),
                args: args.clone(),
                cwd: None,
                env: vec![],
                source: "browser".into(),
            })
            .await?;
        info!(
            "Spawning managed Chrome for CDP (job {}): {} {}",
            job.id,
            chrome_bin.display(),
            args.join(" ")
        );

        let connected = async {
            Self::wait_for_cdp_ready(port, &job.id).await?;
            CdpSession::connect(port).await
        }
        .await;

        match connected {
            Ok(session) => {
                session.set_managed_job(Some(job.id));
                Ok(Arc::new(session))
            }
            Err(e) => {
                // Don't leave a half-started Chrome running.
                let _ = reg.kill(&job.id).await;
                Err(e)
            }
        }
    }

    pub async fn get_or_init(
        &self,
        port: u16,
        cdp_profile_dir: &str,
        persistent: bool,
        tab_selector: Option<&str>,
    ) -> Result<Arc<CdpSession>> {
        let tab_sel = tab_selector.map(str::trim).filter(|s| !s.is_empty());
        let mut guard = self.session.lock().await;

        if let Some(ref existing) = *guard {
            let hub = self.ensure_hub(port).await.ok();
            let dialog_blocking = hub
                .as_ref()
                .is_some_and(|h| h.has_pending_dialog(&existing.target_id));
            let alive = dialog_blocking || existing.is_alive().await;
            if alive {
                match list_page_targets(port).await {
                    Ok(pages) if !pages.is_empty() => {
                        let desired = match hub.as_ref() {
                            Some(h) => h.resolve_active_target(&pages, tab_sel).await?,
                            None => resolve_page_target(&pages, tab_sel)?,
                        };
                        if desired.id == existing.target_id {
                            return Ok(Arc::clone(existing));
                        }
                        info!(
                            "Switching CDP session from tab '{}' to '{}'",
                            existing.target_id, desired.id
                        );
                        let next = CdpSession::connect_target(desired).await?;
                        next.set_managed_job(existing.take_managed_job());
                        let next = Arc::new(next);
                        *guard = Some(Arc::clone(&next));
                        return Ok(next);
                    }
                    Ok(_) if tab_sel.is_some() => {
                        bail!("No 'page' target found in CDP target list. Is a tab open?");
                    }
                    Err(e) if tab_sel.is_some() => {
                        return Err(e);
                    }
                    Ok(_) | Err(_) => {
                        return Ok(Arc::clone(existing));
                    }
                }
            }
            warn!("Existing browser session is stale; reconnecting...");
            if let Some(stale) = guard.take() {
                let _ = stale.close().await;
            }
        }

        let session = Self::connect_cdp(port, cdp_profile_dir, persistent).await?;
        // Store immediately so a managed Chrome process is never leaked if tab switching fails.
        *guard = Some(Arc::clone(&session));

        // Start the persistent browser-level Event Hub now that Chrome is guaranteed up.
        let hub = self.ensure_hub(port).await.ok();

        if let Ok(pages) = list_page_targets(port).await
            && !pages.is_empty()
        {
            let desired = match hub.as_ref() {
                Some(h) => h.resolve_active_target(&pages, tab_sel).await?,
                None => resolve_page_target(&pages, tab_sel)?,
            };
            if desired.id != session.target_id {
                let next = CdpSession::connect_target(desired).await?;
                next.set_managed_job(session.take_managed_job());
                let next = Arc::new(next);
                *guard = Some(Arc::clone(&next));
                return Ok(next);
            }
        } else if let Some(sel) = tab_sel {
            let pages = list_page_targets(port).await?;
            let desired = resolve_page_target(&pages, Some(sel))?;
            if desired.id != session.target_id {
                let next = CdpSession::connect_target(desired).await?;
                next.set_managed_job(session.take_managed_job());
                let next = Arc::new(next);
                *guard = Some(Arc::clone(&next));
                return Ok(next);
            }
        }

        Ok(session)
    }

    pub async fn status(&self, port: u16, tab_selector: Option<&str>) -> String {
        let reachable = Self::cdp_reachable(port).await;
        if !reachable {
            remove_launch_meta(port);
            let has_session = self.session.lock().await.is_some();
            if !has_session {
                return "Browser status: inactive (no open session).".into();
            }
            return "Browser status: disconnected (CDP endpoint unreachable).".into();
        }

        let launch_meta = read_launch_meta(port);
        let hub = self.ensure_hub(port).await.ok();
        let pages = list_page_targets(port).await.unwrap_or_default();

        // Re-resolve the live active tab (or explicit tab_id) instead of returning stale state.
        let resolved_page = if !pages.is_empty() {
            match hub.as_ref() {
                Some(h) => h
                    .resolve_active_target(&pages, tab_selector)
                    .await
                    .ok()
                    .cloned(),
                None => resolve_page_target(&pages, tab_selector).ok().cloned(),
            }
        } else {
            None
        };

        let (label, url, title, target_id) = {
            let mut guard = self.session.lock().await;
            if let Some(ref desired) = resolved_page {
                let need_switch = match guard.as_ref() {
                    Some(existing) => {
                        // A pending JS dialog blocks CDP commands on that session,
                        // so we skip the liveness probe to avoid a 2 s timeout.
                        // Assumption: stale dialog entries are cleaned up by
                        // `Target.targetDestroyed`; the only gap is an abrupt
                        // WebSocket drop without a destroy event (rare).
                        let dialog_open = hub
                            .as_ref()
                            .is_some_and(|h| h.has_pending_dialog(&existing.target_id));
                        existing.target_id != desired.id
                            || (!dialog_open && !existing.is_alive().await)
                    }
                    None => true,
                };
                if need_switch && let Ok(next) = CdpSession::connect_target(desired).await {
                    if let Some(ref prev) = *guard {
                        next.set_managed_job(prev.take_managed_job());
                    }
                    *guard = Some(Arc::new(next));
                }
            }

            if let Some(ref session) = *guard {
                let dialog_open = hub
                    .as_ref()
                    .is_some_and(|h| h.has_pending_dialog(&session.target_id));
                let (u, t) = if dialog_open {
                    let fallback = resolved_page.as_ref();
                    (
                        fallback.map(|p| p.url.clone()).unwrap_or_default(),
                        fallback.map(|p| p.title.clone()).unwrap_or_default(),
                    )
                } else {
                    (
                        session.current_url().await.unwrap_or_else(|_| {
                            resolved_page
                                .as_ref()
                                .map(|p| p.url.clone())
                                .unwrap_or_default()
                        }),
                        session.title().await.unwrap_or_else(|_| {
                            resolved_page
                                .as_ref()
                                .map(|p| p.title.clone())
                                .unwrap_or_default()
                        }),
                    )
                };
                let lbl = if session.has_managed_job() {
                    session.label()
                } else if let Some(ref meta) = launch_meta {
                    meta.status_label()
                } else {
                    session.label()
                };
                (lbl, u, t, session.target_id.clone())
            } else if let Some(ref page) = resolved_page {
                let lbl = launch_meta
                    .as_ref()
                    .map_or_else(|| "CDP (attached)".into(), BrowserLaunchMeta::status_label);
                (lbl, page.url.clone(), page.title.clone(), page.id.clone())
            } else {
                return "Browser status: active (no open page tabs).".into();
            }
        };

        let mut out = format!(
            "Browser status: active ({label})\nActive Tab: {target_id}\nURL: {url}\nTitle: {title}\nOpen Tabs: {}",
            pages.len()
        );

        if let Some(ref h) = hub {
            let counts = h.summary_counts(Some(&target_id));
            let _ = write!(
                out,
                "\nEvent Hub: connected ({} tracked tab(s), {} buffered event(s))\nTab Telemetry: {} console error(s), {} in-flight request(s), {} failed/4xx+ request(s)\nDialog Policy: {}",
                counts.tracked_targets,
                counts.total_events,
                counts.console_errors,
                counts.in_flight_requests,
                counts.failed_requests,
                counts.dialog_policy,
            );
            if counts.active_downloads > 0 {
                let _ = write!(out, "\nActive Downloads: {}", counts.active_downloads);
            }
            let dialogs = h.pending_dialogs();
            if !dialogs.is_empty() {
                for d in dialogs {
                    let _ = write!(
                        out,
                        "\nPending Dialog [{}]: {} {:?}",
                        d.target_id, d.dialog_type, d.message
                    );
                }
            }
        } else {
            out.push_str("\nEvent Hub: unavailable");
        }

        out
    }

    /// Detach this Archon session from the browser (closes this session's
    /// WebSockets and Event Hub; leaves a persistent Chrome instance running).
    /// In non-persistent mode (`browser.persistent = false`), stops the owned
    /// managed Chrome job.
    pub async fn close(&self) -> Result<String> {
        let had_hub = if let Some(hub) = self.hub.lock().await.take() {
            hub.disconnect().await;
            true
        } else {
            false
        };
        let existing = self.session.lock().await.take();
        match existing {
            Some(session) => {
                let was_managed = session.has_managed_job();
                let _ = session.close().await;
                if was_managed {
                    Ok("Browser session closed and managed Chrome stopped.".into())
                } else {
                    Ok("Detached from browser session (Chrome left running; use action=\"quit\" to shut down Chrome).".into())
                }
            }
            None if had_hub => Ok(
                "Detached Event Hub from browser (Chrome left running; use action=\"quit\" to shut down Chrome)."
                    .into(),
            ),
            None => Ok("No active browser session to detach.".into()),
        }
    }

    /// Shut down the Chrome browser itself on `port` via CDP `Browser.close`
    /// (works from any Archon session, regardless of which session spawned it).
    pub async fn quit(&self, port: u16) -> Result<String> {
        let hub = self.hub.lock().await.take();
        let session = self.session.lock().await.take();

        if let Some(ref s) = session
            && s.has_managed_job()
        {
            if let Some(h) = hub {
                h.close();
            }
            let _ = s.close().await;
            remove_launch_meta(port);
            return Ok("Managed Chrome browser stopped.".into());
        }

        if !Self::cdp_reachable(port).await {
            if let Some(h) = hub {
                h.close();
            }
            if let Some(s) = session {
                let _ = s.close().await;
            }
            remove_launch_meta(port);
            return Ok(format!("No running browser found on CDP port {port}."));
        }

        let close_res = if let Some(ref h) = hub
            && h.port == port
            && h.is_connected()
        {
            h.close_browser().await
        } else {
            send_browser_close(port).await
        };

        if let Some(h) = hub {
            h.close();
        }
        if let Some(s) = session {
            let _ = s.close().await;
        }

        close_res.with_context(|| {
            format!("Failed to send CDP Browser.close to Chrome on port {port}")
        })?;

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if !Self::cdp_reachable(port).await {
                break;
            }
            sleep(Duration::from_millis(100)).await;
        }

        remove_launch_meta(port);

        if Self::cdp_reachable(port).await {
            Ok(format!(
                "Sent CDP Browser.close to Chrome on port {port}, but the endpoint is still shutting down."
            ))
        } else {
            Ok(format!(
                "Chrome browser on CDP port {port} shut down cleanly."
            ))
        }
    }

    /// Called by `CoreEngine::run` on shutdown.
    ///
    /// Detaches this Archon process's WebSockets and Event Hub cleanly.
    /// Persistent Chrome instances are left running so other or future Archon
    /// sessions can continue using them; non-persistent managed Chrome jobs are
    /// stopped.
    pub async fn shutdown(&self) {
        if let Some(hub) = self.hub.lock().await.take() {
            hub.disconnect().await;
        }
        if let Some(session) = self.session.lock().await.take() {
            if session.has_managed_job() {
                info!("Shutting down managed browser session...");
            } else {
                info!("Detaching from persistent browser session...");
            }
            let _ = session.close().await;
        }
    }
}
