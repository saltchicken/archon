use anyhow::{Context, Result, bail};
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep};
use tracing::{info, warn};

use super::cdp::{
    CdpSession, REALISTIC_UA, find_chrome_binary, list_page_targets, random_window_size,
    resolve_page_target,
};
use super::event_hub::BrowserEventHub;
use super::types::CDP_START_TIMEOUT_SECS;
use crate::config::expand_tilde;
use crate::processes::{ProcessRegistry, SpawnOptions};

pub struct BrowserRegistry {
    pub session: Mutex<Option<Arc<CdpSession>>>,
    hub: Mutex<Option<Arc<BrowserEventHub>>>,
}

impl BrowserRegistry {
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
    async fn cdp_reachable(port: u16) -> bool {
        reqwest::get(format!("http://127.0.0.1:{port}/json"))
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    /// Wait for a freshly spawned Chrome to expose its CDP endpoint on `port`.
    /// Bails early if the Chrome job exited before it was ready.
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
    /// Attaches if a Chrome with remote debugging is already listening;
    /// otherwise spawns a visible Chrome instance as a background job (via
    /// [`ProcessRegistry::start_with`]) and attaches once it is ready.
    pub async fn connect_cdp(port: u16, profile_dir: &str) -> Result<Arc<CdpSession>> {
        // Fast path: attach to an already-running Chrome.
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

        let session = Self::connect_cdp(port, cdp_profile_dir).await?;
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
            let has_session = self.session.lock().await.is_some();
            if !has_session {
                return "Browser status: inactive (no open session).".into();
            }
            return "Browser status: disconnected (CDP endpoint unreachable).".into();
        }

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
                (session.label(), u, t, session.target_id.clone())
            } else if let Some(ref page) = resolved_page {
                (
                    "CDP (attached)".into(),
                    page.url.clone(),
                    page.title.clone(),
                    page.id.clone(),
                )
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

    pub async fn close(&self) -> Result<String> {
        if let Some(hub) = self.hub.lock().await.take() {
            hub.close();
        }
        let existing = self.session.lock().await.take();
        match existing {
            Some(session) => {
                let _ = session.close().await;
                Ok("Browser session closed.".into())
            }
            None => Ok("No active browser session.".into()),
        }
    }

    /// Called by `CoreEngine::run` on shutdown.
    pub async fn shutdown(&self) {
        if let Some(hub) = self.hub.lock().await.take() {
            hub.close();
        }
        if let Some(session) = self.session.lock().await.take() {
            info!("Shutting down active browser session...");
            let _ = session.close().await;
        }
    }
}
