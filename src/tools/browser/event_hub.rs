use anyhow::{Context, Result, bail};
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio::time::{Instant, sleep, timeout};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tracing::{debug, info};

use super::cdp::{PageTarget, resolve_page_target};
use super::types::{
    EVENT_BROADCAST_CAPACITY, HUB_CMD_TIMEOUT_SECS, MAX_CONSOLE_LOG, MAX_EVENT_LOG, MAX_NETWORK_LOG,
};

/// JS hook injected into every attached page target so Chrome pushes real-time
/// tab visibility and focus transitions to `BrowserEventHub` via `Runtime.bindingCalled`.
const JS_VISIBILITY_HOOK: &str = r#"(() => {
    const readState = () => ({
        state: document.visibilityState || 'hidden',
        focused: typeof document.hasFocus === 'function' ? document.hasFocus() : false,
        url: location.href || '',
        title: document.title || '',
    });
    if (!window.__archonFocusHooked) {
        window.__archonFocusHooked = true;
        const report = (reason) => {
            try {
                if (typeof window.__archonVisibility === 'function') {
                    const s = readState();
                    window.__archonVisibility(JSON.stringify({
                        state: s.state,
                        focused: s.focused,
                        reason,
                        url: s.url,
                        title: s.title,
                    }));
                }
            } catch (_) {}
        };
        document.addEventListener('visibilitychange', () => report('visibilitychange'), true);
        window.addEventListener('focus', () => report('focus'), true);
        window.addEventListener('pageshow', () => report('pageshow'), true);
        report('init');
    }
    return readState();
})()"#;

fn now_epoch_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

fn push_capped<T>(buf: &mut VecDeque<T>, item: T, cap: usize) {
    if cap == 0 {
        return;
    }
    if buf.len() >= cap {
        buf.pop_front();
    }
    buf.push_back(item);
}

fn should_ignore_page_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("devtools://") || lower.starts_with("chrome-extension://")
}

/// Format CDP `Runtime.consoleAPICalled` arguments into a readable message.
fn format_cdp_console_args(args: &[serde_json::Value]) -> String {
    let mut parts = Vec::with_capacity(args.len());
    for arg in args {
        if let Some(val) = arg.get("value") {
            match val {
                serde_json::Value::String(s) => parts.push(s.clone()),
                other => parts.push(other.to_string()),
            }
        } else if let Some(desc) = arg.get("description").and_then(|v| v.as_str()) {
            parts.push(desc.to_string());
        } else if let Some(unser) = arg.get("unserializableValue").and_then(|v| v.as_str()) {
            parts.push(unser.to_string());
        } else if let Some(ty) = arg.get("type").and_then(|v| v.as_str()) {
            parts.push(format!("[{ty}]"));
        }
    }
    parts.join(" ")
}

/// Extract `(message, url, line_number)` from CDP `Runtime.exceptionThrown` `exceptionDetails`.
fn format_cdp_exception(details: &serde_json::Value) -> (String, Option<String>, Option<i64>) {
    let desc = details
        .pointer("/exception/description")
        .and_then(|v| v.as_str())
        .or_else(|| details.pointer("/exception/value").and_then(|v| v.as_str()))
        .or_else(|| details.get("text").and_then(|v| v.as_str()))
        .unwrap_or("Uncaught exception")
        .to_string();
    let url = details
        .get("url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let line = details
        .get("lineNumber")
        .and_then(|v| v.as_i64())
        .map(|l| l + 1); // CDP lineNumber is 0-based
    (desc, url, line)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DialogPolicy {
    Manual,
    AutoAccept,
    AutoDismiss,
}

impl DialogPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::AutoAccept => "auto_accept",
            Self::AutoDismiss => "auto_dismiss",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrackedTarget {
    pub id: String,
    pub title: String,
    pub url: String,
    pub visible: bool,
    pub focused: bool,
    pub is_loading: bool,
    pub last_visible_at: Option<Instant>,
    pub last_focused_at: Option<Instant>,
    pub last_navigation_at: Option<Instant>,
    pub last_load_finished_at: Option<Instant>,
}

impl TrackedTarget {
    pub fn new(id: String, title: String, url: String) -> Self {
        Self {
            id,
            title,
            url,
            visible: false,
            focused: false,
            is_loading: false,
            last_visible_at: None,
            last_focused_at: None,
            last_navigation_at: None,
            last_load_finished_at: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BrowserEventRecord {
    pub seq: u64,
    pub timestamp_ms: i64,
    pub category: String,
    pub event: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConsoleEntry {
    pub seq: u64,
    pub timestamp_ms: i64,
    pub target_id: String,
    pub level: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct InFlightRequest {
    pub target_id: String,
    pub method: String,
    pub url: String,
    pub resource_type: String,
    pub started_at: Instant,
    pub started_at_ms: i64,
    pub status: Option<u64>,
    pub mime_type: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NetworkEntry {
    pub seq: u64,
    pub timestamp_ms: i64,
    pub target_id: String,
    pub method: String,
    pub url: String,
    pub resource_type: String,
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoded_bytes: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DialogInfo {
    pub target_id: String,
    pub dialog_type: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_prompt: Option<String>,
    pub url: String,
    pub opened_at_ms: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadInfo {
    pub guid: String,
    pub url: String,
    pub suggested_filename: String,
    pub state: String,
    pub received_bytes: f64,
    pub total_bytes: f64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Default)]
pub struct TargetBadges {
    pub visible: bool,
    pub focused: bool,
    pub loading: bool,
    pub has_dialog: bool,
    pub in_flight_requests: usize,
    pub console_errors: usize,
}

#[derive(Debug, Clone, Default)]
pub struct HubSummaryCounts {
    pub tracked_targets: usize,
    pub total_events: usize,
    pub console_errors: usize,
    pub in_flight_requests: usize,
    pub failed_requests: usize,
    pub active_downloads: usize,
    pub dialog_policy: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct IdleWaitReport {
    pub target_id: String,
    pub settled: bool,
    pub elapsed_ms: u64,
    pub idle_window_ms: u64,
    pub remaining_in_flight: usize,
    pub console_errors_during_wait: usize,
    pub failed_requests_during_wait: usize,
}

/// Side effects emitted by pure `HubState::process_event` transitions so the
/// async event loop can execute CDP follow-up commands without holding the state lock.
pub enum HubSideEffect {
    AttachTarget {
        target_id: String,
        url: String,
    },
    AutoHandleDialog {
        session_id: String,
        accept: bool,
        prompt_text: Option<String>,
    },
    Broadcast(BrowserEventRecord),
}

pub fn is_idle_blocking_request(req: &InFlightRequest, now: Instant) -> bool {
    if matches!(req.resource_type.as_str(), "EventSource" | "WebSocket") {
        return false;
    }
    if req.url.starts_with("data:") || req.url.starts_with("blob:") {
        return false;
    }
    now.saturating_duration_since(req.started_at) < Duration::from_secs(30)
}

/// Choose the most likely active/focused tab among `pages` using tracked
/// visibility & focus timestamps from `BrowserEventHub`.
pub fn pick_active_target_id<'a>(
    pages: &'a [PageTarget],
    targets: &HashMap<String, TrackedTarget>,
    active_hint: Option<&str>,
) -> Option<&'a str> {
    if pages.is_empty() {
        return None;
    }

    // Prefer tabs currently known to be visible; break ties (e.g. multiple
    // browser windows) by most recent OS focus, then most recent visibility.
    let mut best_visible: Option<(&str, Option<Instant>, Option<Instant>)> = None;
    for page in pages {
        if let Some(t) = targets.get(&page.id)
            && t.visible
        {
            let candidate = (page.id.as_str(), t.last_focused_at, t.last_visible_at);
            let is_better = match best_visible {
                None => true,
                Some((_, best_focus, best_vis)) => {
                    (candidate.1, candidate.2) > (best_focus, best_vis)
                }
            };
            if is_better {
                best_visible = Some(candidate);
            }
        }
    }
    if let Some((id, _, _)) = best_visible {
        return Some(id);
    }

    // Fall back to explicit active hint if that tab is still open.
    if let Some(hint) = active_hint
        && let Some(p) = pages.iter().find(|p| p.id == hint)
    {
        return Some(p.id.as_str());
    }

    None
}

pub struct HubState {
    pub next_seq: u64,
    pub targets: HashMap<String, TrackedTarget>,
    pub session_to_target: HashMap<String, String>,
    pub target_to_session: HashMap<String, String>,
    /// `session_id -> Page.addScriptToEvaluateOnNewDocument` identifier so we
    /// can cleanly remove injected hooks when detaching from a persistent Chrome.
    pub script_ids: HashMap<String, String>,
    pub attaching: HashSet<String>,
    pub active_target_id: Option<String>,
    pub events: VecDeque<BrowserEventRecord>,
    pub console: VecDeque<ConsoleEntry>,
    pub in_flight: HashMap<String, InFlightRequest>,
    pub network: VecDeque<NetworkEntry>,
    pub pending_dialogs: HashMap<String, DialogInfo>,
    pub dialog_policy: DialogPolicy,
    pub downloads: HashMap<String, DownloadInfo>,
    pub last_network_change: HashMap<String, Instant>,
}

impl HubState {
    pub fn new() -> Self {
        Self {
            next_seq: 1,
            targets: HashMap::new(),
            session_to_target: HashMap::new(),
            target_to_session: HashMap::new(),
            script_ids: HashMap::new(),
            attaching: HashSet::new(),
            active_target_id: None,
            events: VecDeque::with_capacity(MAX_EVENT_LOG),
            console: VecDeque::with_capacity(MAX_CONSOLE_LOG),
            in_flight: HashMap::new(),
            network: VecDeque::with_capacity(MAX_NETWORK_LOG),
            pending_dialogs: HashMap::new(),
            dialog_policy: DialogPolicy::Manual,
            downloads: HashMap::new(),
            last_network_change: HashMap::new(),
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        seq
    }

    fn record_event(
        &mut self,
        category: &str,
        event: &str,
        target_id: Option<String>,
        summary: String,
        details: Option<serde_json::Value>,
    ) -> BrowserEventRecord {
        let rec = BrowserEventRecord {
            seq: self.alloc_seq(),
            timestamp_ms: now_epoch_ms(),
            category: category.to_string(),
            event: event.to_string(),
            target_id,
            summary,
            details,
        };
        push_capped(&mut self.events, rec.clone(), MAX_EVENT_LOG);
        rec
    }

    fn update_target_visibility(
        &mut self,
        target_id: &str,
        visible: bool,
        focused: bool,
        reason: &str,
        url: Option<&str>,
        title: Option<&str>,
    ) -> Option<BrowserEventRecord> {
        let now = Instant::now();
        let entry = self
            .targets
            .entry(target_id.to_string())
            .or_insert_with(|| {
                TrackedTarget::new(target_id.to_string(), String::new(), String::new())
            });

        let prev_visible = entry.visible;
        let prev_focused = entry.focused;
        entry.visible = visible;
        entry.focused = focused;
        if let Some(u) = url
            && !u.is_empty()
        {
            entry.url = u.to_string();
        }
        if let Some(t) = title
            && !t.is_empty()
        {
            entry.title = t.to_string();
        }
        if visible {
            entry.last_visible_at = Some(now);
        }
        if focused {
            entry.last_focused_at = Some(now);
        }

        let target_url = entry.url.clone();
        let target_title = entry.title.clone();

        if visible && (focused || reason != "init" || self.active_target_id.is_none()) {
            self.active_target_id = Some(target_id.to_string());
        } else if !visible && self.active_target_id.as_deref() == Some(target_id) {
            // Re-point active_target_id to another visible target if one exists.
            let next_visible = self
                .targets
                .values()
                .filter(|t| t.visible && t.id != target_id)
                .max_by_key(|t| (t.last_focused_at, t.last_visible_at))
                .map(|t| t.id.clone());
            if let Some(next_id) = next_visible {
                self.active_target_id = Some(next_id);
            }
        }

        // Only emit a focus timeline event on real transitions (not duplicate init probes).
        if (visible && !prev_visible) || (focused && !prev_focused && reason != "init") {
            let label = if target_title.is_empty() {
                target_url.as_str()
            } else {
                target_title.as_str()
            };
            return Some(self.record_event(
                "focus",
                "tab_focus",
                Some(target_id.to_string()),
                format!("Active tab switched ({reason}): {label}"),
                Some(serde_json::json!({
                    "visible": visible,
                    "focused": focused,
                    "reason": reason,
                    "url": target_url,
                    "title": target_title,
                })),
            ));
        }

        None
    }

    pub fn process_event(
        &mut self,
        session_id: Option<&str>,
        method: &str,
        params: &serde_json::Value,
    ) -> Vec<HubSideEffect> {
        let mut effects = Vec::new();
        let target_id_for_session = session_id
            .and_then(|sid| self.session_to_target.get(sid))
            .cloned();

        match method {
            "Target.targetCreated" => {
                if let Some(info) = params.get("targetInfo")
                    && info.get("type").and_then(|v| v.as_str()) == Some("page")
                    && let Some(id) = info.get("targetId").and_then(|v| v.as_str())
                {
                    let url = info
                        .get("url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let title = info
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if should_ignore_page_url(&url) {
                        return effects;
                    }
                    let is_new = !self.targets.contains_key(id);
                    self.targets
                        .entry(id.to_string())
                        .and_modify(|t| {
                            if !title.is_empty() {
                                t.title = title.clone();
                            }
                            if !url.is_empty() {
                                t.url = url.clone();
                            }
                        })
                        .or_insert_with(|| {
                            TrackedTarget::new(id.to_string(), title.clone(), url.clone())
                        });

                    if is_new {
                        let rec = self.record_event(
                            "target",
                            "target_created",
                            Some(id.to_string()),
                            format!(
                                "Tab opened: {}",
                                if url.is_empty() { "(blank)" } else { &url }
                            ),
                            Some(serde_json::json!({ "url": url, "title": title })),
                        );
                        effects.push(HubSideEffect::Broadcast(rec));
                    }

                    if !self.target_to_session.contains_key(id) && !self.attaching.contains(id) {
                        effects.push(HubSideEffect::AttachTarget {
                            target_id: id.to_string(),
                            url,
                        });
                    }
                }
            }

            "Target.targetInfoChanged" => {
                if let Some(info) = params.get("targetInfo")
                    && info.get("type").and_then(|v| v.as_str()) == Some("page")
                    && let Some(id) = info.get("targetId").and_then(|v| v.as_str())
                {
                    let url = info
                        .get("url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let title = info
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if should_ignore_page_url(&url) {
                        return effects;
                    }
                    let changed = if let Some(existing) = self.targets.get_mut(id) {
                        let diff = existing.url != url || existing.title != title;
                        existing.url = url.clone();
                        existing.title = title.clone();
                        diff
                    } else {
                        self.targets.insert(
                            id.to_string(),
                            TrackedTarget::new(id.to_string(), title.clone(), url.clone()),
                        );
                        true
                    };
                    if changed {
                        let rec = self.record_event(
                            "target",
                            "target_changed",
                            Some(id.to_string()),
                            format!("Tab updated: {} ({})", title, url),
                            Some(serde_json::json!({ "url": url, "title": title })),
                        );
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }

            "Target.targetDestroyed" => {
                if let Some(id) = params.get("targetId").and_then(|v| v.as_str()) {
                    let removed = self.targets.remove(id);
                    if let Some(sid) = self.target_to_session.remove(id) {
                        self.session_to_target.remove(&sid);
                        self.script_ids.remove(&sid);
                    }
                    self.attaching.remove(id);
                    self.pending_dialogs.remove(id);
                    self.last_network_change.remove(id);
                    self.in_flight.retain(|_, req| req.target_id != id);
                    if self.active_target_id.as_deref() == Some(id) {
                        self.active_target_id = self
                            .targets
                            .values()
                            .filter(|t| t.visible)
                            .max_by_key(|t| (t.last_focused_at, t.last_visible_at))
                            .map(|t| t.id.clone());
                    }
                    if let Some(t) = removed {
                        let rec = self.record_event(
                            "target",
                            "target_destroyed",
                            Some(id.to_string()),
                            format!(
                                "Tab closed: {}",
                                if t.title.is_empty() { t.url } else { t.title }
                            ),
                            None,
                        );
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }

            "Target.detachedFromTarget" => {
                if let Some(sid) = params.get("sessionId").and_then(|v| v.as_str())
                    && let Some(tid) = self.session_to_target.remove(sid)
                {
                    if self.target_to_session.get(&tid).map(String::as_str) == Some(sid) {
                        self.target_to_session.remove(&tid);
                    }
                    self.script_ids.remove(sid);
                    self.attaching.remove(&tid);
                }
            }

            "Runtime.bindingCalled" => {
                if params.get("name").and_then(|v| v.as_str()) == Some("__archonVisibility")
                    && let Some(tid) = target_id_for_session
                    && let Some(payload_str) = params.get("payload").and_then(|v| v.as_str())
                    && let Ok(payload) = serde_json::from_str::<serde_json::Value>(payload_str)
                {
                    let visible = payload.get("state").and_then(|v| v.as_str()) == Some("visible");
                    let focused = payload
                        .get("focused")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let reason = payload
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("visibilitychange");
                    let url = payload.get("url").and_then(|v| v.as_str());
                    let title = payload.get("title").and_then(|v| v.as_str());
                    if let Some(rec) =
                        self.update_target_visibility(&tid, visible, focused, reason, url, title)
                    {
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }

            "Runtime.consoleAPICalled" => {
                if let Some(tid) = target_id_for_session {
                    let level = params
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("log")
                        .to_string();
                    let args = params
                        .get("args")
                        .and_then(|v| v.as_array())
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let message = format_cdp_console_args(args);
                    let url = params
                        .pointer("/stackTrace/callFrames/0/url")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    let line = params
                        .pointer("/stackTrace/callFrames/0/lineNumber")
                        .and_then(|v| v.as_i64())
                        .map(|l| l + 1);
                    let seq = self.alloc_seq();
                    let entry = ConsoleEntry {
                        seq,
                        timestamp_ms: now_epoch_ms(),
                        target_id: tid.clone(),
                        level: level.clone(),
                        message: message.clone(),
                        url: url.clone(),
                        line,
                    };
                    push_capped(&mut self.console, entry, MAX_CONSOLE_LOG);

                    if matches!(level.as_str(), "error" | "warning" | "assert") {
                        let truncated: String = message.chars().take(200).collect();
                        let rec = self.record_event(
                            "console",
                            &format!("console_{level}"),
                            Some(tid),
                            format!("[console.{level}] {truncated}"),
                            Some(serde_json::json!({ "level": level, "url": url, "line": line })),
                        );
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }

            "Runtime.exceptionThrown" => {
                if let Some(tid) = target_id_for_session
                    && let Some(details) = params.get("exceptionDetails")
                {
                    let (message, url, line) = format_cdp_exception(details);
                    let seq = self.alloc_seq();
                    let entry = ConsoleEntry {
                        seq,
                        timestamp_ms: now_epoch_ms(),
                        target_id: tid.clone(),
                        level: "exception".into(),
                        message: message.clone(),
                        url: url.clone(),
                        line,
                    };
                    push_capped(&mut self.console, entry, MAX_CONSOLE_LOG);

                    let truncated: String = message.chars().take(200).collect();
                    let rec = self.record_event(
                        "exception",
                        "exception_thrown",
                        Some(tid),
                        format!("Uncaught JS exception: {truncated}"),
                        Some(serde_json::json!({ "url": url, "line": line })),
                    );
                    effects.push(HubSideEffect::Broadcast(rec));
                }
            }

            "Page.frameStartedLoading" => {
                if let Some(tid) = target_id_for_session {
                    if let Some(t) = self.targets.get_mut(&tid) {
                        t.is_loading = true;
                    }
                    self.last_network_change.insert(tid.clone(), Instant::now());
                    let rec = self.record_event(
                        "navigation",
                        "frame_started_loading",
                        Some(tid),
                        "Page started loading".into(),
                        None,
                    );
                    effects.push(HubSideEffect::Broadcast(rec));
                }
            }

            "Page.frameNavigated" => {
                if let Some(tid) = target_id_for_session
                    && let Some(frame) = params.get("frame")
                    && frame.get("parentId").is_none()
                {
                    let url = frame
                        .get("url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if let Some(t) = self.targets.get_mut(&tid) {
                        t.url = url.clone();
                        t.last_navigation_at = Some(Instant::now());
                    }
                    let rec = self.record_event(
                        "navigation",
                        "frame_navigated",
                        Some(tid),
                        format!("Navigated to {url}"),
                        Some(serde_json::json!({ "url": url })),
                    );
                    effects.push(HubSideEffect::Broadcast(rec));
                }
            }

            "Page.frameStoppedLoading" | "Page.loadEventFired" => {
                if let Some(tid) = target_id_for_session {
                    if let Some(t) = self.targets.get_mut(&tid) {
                        t.is_loading = false;
                        t.last_load_finished_at = Some(Instant::now());
                    }
                    self.last_network_change.insert(tid.clone(), Instant::now());
                    let rec = self.record_event(
                        "navigation",
                        "load_complete",
                        Some(tid),
                        "Page load finished".into(),
                        Some(serde_json::json!({ "source": method })),
                    );
                    effects.push(HubSideEffect::Broadcast(rec));
                }
            }

            "Page.javascriptDialogOpening" => {
                if let Some(tid) = target_id_for_session {
                    let dialog_type = params
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("alert")
                        .to_string();
                    let message = params
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let default_prompt = params
                        .get("defaultPrompt")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    let url = params
                        .get("url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();

                    let info = DialogInfo {
                        target_id: tid.clone(),
                        dialog_type: dialog_type.clone(),
                        message: message.clone(),
                        default_prompt: default_prompt.clone(),
                        url: url.clone(),
                        opened_at_ms: now_epoch_ms(),
                    };
                    self.pending_dialogs.insert(tid.clone(), info);

                    let policy = self.dialog_policy;
                    let rec = self.record_event(
                        "dialog",
                        "dialog_opened",
                        Some(tid.clone()),
                        format!(
                            "JS {dialog_type} dialog opened: {message:?} (policy={})",
                            policy.as_str()
                        ),
                        Some(serde_json::json!({
                            "type": dialog_type,
                            "message": message,
                            "default_prompt": default_prompt,
                            "url": url,
                            "policy": policy.as_str(),
                        })),
                    );
                    effects.push(HubSideEffect::Broadcast(rec));

                    if let Some(sid) = session_id {
                        match policy {
                            DialogPolicy::AutoAccept => {
                                effects.push(HubSideEffect::AutoHandleDialog {
                                    session_id: sid.to_string(),
                                    accept: true,
                                    prompt_text: default_prompt,
                                });
                            }
                            DialogPolicy::AutoDismiss => {
                                effects.push(HubSideEffect::AutoHandleDialog {
                                    session_id: sid.to_string(),
                                    accept: false,
                                    prompt_text: None,
                                });
                            }
                            DialogPolicy::Manual => {}
                        }
                    }
                }
            }

            "Page.javascriptDialogClosed" => {
                if let Some(tid) = target_id_for_session {
                    self.pending_dialogs.remove(&tid);
                    let accepted = params
                        .get("result")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let rec = self.record_event(
                        "dialog",
                        "dialog_closed",
                        Some(tid),
                        format!("JS dialog closed (accepted={accepted})"),
                        Some(serde_json::json!({ "accepted": accepted })),
                    );
                    effects.push(HubSideEffect::Broadcast(rec));
                }
            }

            "Network.requestWillBeSent" => {
                if let Some(tid) = target_id_for_session
                    && let Some(req_id) = params.get("requestId").and_then(|v| v.as_str())
                {
                    let url = params
                        .pointer("/request/url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if url.starts_with("data:") {
                        return effects;
                    }
                    let method_str = params
                        .pointer("/request/method")
                        .and_then(|v| v.as_str())
                        .unwrap_or("GET")
                        .to_string();
                    let resource_type = params
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Other")
                        .to_string();
                    let key = format!("{tid}:{req_id}");
                    let now = Instant::now();
                    self.in_flight.insert(
                        key,
                        InFlightRequest {
                            target_id: tid.clone(),
                            method: method_str,
                            url,
                            resource_type,
                            started_at: now,
                            started_at_ms: now_epoch_ms(),
                            status: None,
                            mime_type: None,
                        },
                    );
                    self.last_network_change.insert(tid, now);
                }
            }

            "Network.responseReceived" => {
                if let Some(tid) = target_id_for_session
                    && let Some(req_id) = params.get("requestId").and_then(|v| v.as_str())
                {
                    let key = format!("{tid}:{req_id}");
                    let status = params.pointer("/response/status").and_then(|v| v.as_u64());
                    let mime_type = params
                        .pointer("/response/mimeType")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned);
                    let resp_url = params
                        .pointer("/response/url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let method_str = if let Some(req) = self.in_flight.get_mut(&key) {
                        req.status = status;
                        req.mime_type = mime_type.clone();
                        req.method.clone()
                    } else {
                        "GET".to_string()
                    };
                    if let Some(code) = status
                        && code >= 400
                    {
                        let rec = self.record_event(
                            "network",
                            "network_http_error",
                            Some(tid),
                            format!("HTTP {code} {method_str} {resp_url}"),
                            Some(serde_json::json!({
                                "status": code,
                                "method": method_str,
                                "url": resp_url,
                                "mime_type": mime_type,
                            })),
                        );
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }

            "Network.loadingFinished" => {
                if let Some(tid) = target_id_for_session
                    && let Some(req_id) = params.get("requestId").and_then(|v| v.as_str())
                {
                    let key = format!("{tid}:{req_id}");
                    let now = Instant::now();
                    self.last_network_change.insert(tid.clone(), now);
                    if let Some(req) = self.in_flight.remove(&key) {
                        let duration_ms =
                            now.saturating_duration_since(req.started_at).as_millis() as u64;
                        let encoded_bytes =
                            params.get("encodedDataLength").and_then(|v| v.as_f64());
                        let summary = format!("{} {}", req.method, req.url);
                        let seq = self.alloc_seq();
                        let entry = NetworkEntry {
                            seq,
                            timestamp_ms: now_epoch_ms(),
                            target_id: req.target_id,
                            method: req.method,
                            url: req.url,
                            resource_type: req.resource_type,
                            state: "completed".into(),
                            status: req.status,
                            mime_type: req.mime_type,
                            duration_ms: Some(duration_ms),
                            encoded_bytes,
                            error_text: None,
                        };
                        push_capped(&mut self.network, entry, MAX_NETWORK_LOG);
                        let rec = BrowserEventRecord {
                            seq: self.alloc_seq(),
                            timestamp_ms: now_epoch_ms(),
                            category: "network".into(),
                            event: "network_finished".into(),
                            target_id: Some(tid),
                            summary,
                            details: None,
                        };
                        // Broadcast internally so `wait_idle` wakes up immediately, without
                        // flooding the user-facing unified event log with every asset request.
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }

            "Network.loadingFailed" => {
                if let Some(tid) = target_id_for_session
                    && let Some(req_id) = params.get("requestId").and_then(|v| v.as_str())
                {
                    let key = format!("{tid}:{req_id}");
                    let now = Instant::now();
                    self.last_network_change.insert(tid.clone(), now);
                    let error_text = params
                        .get("errorText")
                        .and_then(|v| v.as_str())
                        .unwrap_or("request failed")
                        .to_string();
                    let canceled = params
                        .get("canceled")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if let Some(req) = self.in_flight.remove(&key) {
                        let duration_ms =
                            now.saturating_duration_since(req.started_at).as_millis() as u64;
                        let seq = self.alloc_seq();
                        let entry = NetworkEntry {
                            seq,
                            timestamp_ms: now_epoch_ms(),
                            target_id: req.target_id.clone(),
                            method: req.method.clone(),
                            url: req.url.clone(),
                            resource_type: req.resource_type.clone(),
                            state: "failed".into(),
                            status: req.status,
                            mime_type: req.mime_type,
                            duration_ms: Some(duration_ms),
                            encoded_bytes: None,
                            error_text: Some(error_text.clone()),
                        };
                        push_capped(&mut self.network, entry, MAX_NETWORK_LOG);
                        if !canceled {
                            let rec = self.record_event(
                                "network",
                                "network_failed",
                                Some(tid),
                                format!(
                                    "Network failed ({error_text}): {} {}",
                                    req.method, req.url
                                ),
                                Some(serde_json::json!({
                                    "method": req.method,
                                    "url": req.url,
                                    "resource_type": req.resource_type,
                                    "error_text": error_text,
                                })),
                            );
                            effects.push(HubSideEffect::Broadcast(rec));
                        } else {
                            let rec = BrowserEventRecord {
                                seq: self.alloc_seq(),
                                timestamp_ms: now_epoch_ms(),
                                category: "network".into(),
                                event: "network_canceled".into(),
                                target_id: Some(tid),
                                summary: String::new(),
                                details: None,
                            };
                            effects.push(HubSideEffect::Broadcast(rec));
                        }
                    }
                }
            }

            "Browser.downloadWillBegin" => {
                if let Some(guid) = params.get("guid").and_then(|v| v.as_str()) {
                    let url = params
                        .get("url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let suggested = params
                        .get("suggestedFilename")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    self.downloads.insert(
                        guid.to_string(),
                        DownloadInfo {
                            guid: guid.to_string(),
                            url: url.clone(),
                            suggested_filename: suggested.clone(),
                            state: "inProgress".into(),
                            received_bytes: 0.0,
                            total_bytes: 0.0,
                            updated_at_ms: now_epoch_ms(),
                        },
                    );
                    let rec = self.record_event(
                        "download",
                        "download_begin",
                        None,
                        format!("Browser download started: {suggested} ({url})"),
                        Some(serde_json::json!({
                            "guid": guid,
                            "url": url,
                            "suggested_filename": suggested,
                        })),
                    );
                    effects.push(HubSideEffect::Broadcast(rec));
                }
            }

            "Browser.downloadProgress" => {
                if let Some(guid) = params.get("guid").and_then(|v| v.as_str()) {
                    let state = params
                        .get("state")
                        .and_then(|v| v.as_str())
                        .unwrap_or("inProgress")
                        .to_string();
                    let received = params
                        .get("receivedBytes")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    let total = params
                        .get("totalBytes")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    let filename = if let Some(dl) = self.downloads.get_mut(guid) {
                        dl.state = state.clone();
                        dl.received_bytes = received;
                        dl.total_bytes = total;
                        dl.updated_at_ms = now_epoch_ms();
                        dl.suggested_filename.clone()
                    } else {
                        guid.to_string()
                    };
                    if state == "completed" || state == "canceled" {
                        let rec = self.record_event(
                            "download",
                            "download_progress",
                            None,
                            format!(
                                "Browser download {state}: {filename} ({} bytes)",
                                received as u64
                            ),
                            Some(serde_json::json!({
                                "guid": guid,
                                "state": state,
                                "received_bytes": received,
                                "total_bytes": total,
                            })),
                        );
                        effects.push(HubSideEffect::Broadcast(rec));
                    }
                }
            }
            _ => {}
        }

        effects
    }
}

async fn fetch_browser_ws_url(port: u16) -> Result<String> {
    let url = format!("http://127.0.0.1:{port}/json/version");
    let info: serde_json::Value = reqwest::get(&url)
        .await
        .with_context(|| format!("Failed to query CDP browser endpoint at {url}"))?
        .json()
        .await
        .context("Failed to parse CDP /json/version response")?;
    info.get("webSocketDebuggerUrl")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("CDP /json/version response missing 'webSocketDebuggerUrl'"))
}

/// Send CDP `Browser.close` directly over the browser-level WebSocket on `port`.
///
/// Allows any Archon session (even one that has not opened a `BrowserEventHub`
/// or `CdpSession` yet) to cleanly shut down a persistent Chrome instance.
pub async fn send_browser_close(port: u16) -> Result<()> {
    let ws_url = fetch_browser_ws_url(port).await?;
    info!("Sending CDP Browser.close to {ws_url}");
    let (mut ws, _) = connect_async(&ws_url)
        .await
        .with_context(|| format!("Failed to connect to CDP browser WebSocket at {ws_url}"))?;
    let payload = serde_json::json!({
        "id": 1,
        "method": "Browser.close",
        "params": {},
    });
    ws.send(Message::text(payload.to_string()))
        .await
        .context("Failed to send CDP Browser.close command")?;
    // Chrome may reply with a result frame or immediately close the socket as
    // it shuts down; either outcome means the close command was delivered.
    let _ = timeout(Duration::from_secs(2), async {
        while let Some(frame) = ws.next().await {
            match frame {
                Ok(Message::Text(text)) => {
                    if let Ok(json) = serde_json::from_str::<serde_json::Value>(text.as_str())
                        && json.get("id").and_then(|v| v.as_u64()) == Some(1)
                    {
                        break;
                    }
                }
                Ok(Message::Close(_)) | Err(_) => break,
                _ => {}
            }
        }
    })
    .await;
    let _ = timeout(Duration::from_millis(250), ws.close(None)).await;
    Ok(())
}

/// Persistent browser-level CDP event hub.
///
/// Maintains a single multiplexed WebSocket connection to Chrome's browser
/// target (`/devtools/browser/...`), subscribes to target lifecycle events,
/// attaches flattened sessions to open page targets, and streams real-time
/// tab focus, navigation, console/exception, network, dialog, and download
/// state without polling.
pub struct BrowserEventHub {
    pub port: u16,
    connected: AtomicBool,
    next_id: AtomicU64,
    outgoing_tx: mpsc::UnboundedSender<String>,
    pending: Arc<std::sync::Mutex<HashMap<u64, oneshot::Sender<Result<serde_json::Value>>>>>,
    state: Arc<std::sync::Mutex<HubState>>,
    broadcast_tx: broadcast::Sender<BrowserEventRecord>,
    tasks: std::sync::Mutex<Vec<tokio::task::AbortHandle>>,
}

impl BrowserEventHub {
    pub async fn connect(port: u16) -> Result<Arc<Self>> {
        let ws_url = fetch_browser_ws_url(port).await?;
        info!("Connecting BrowserEventHub to {ws_url}");
        let (ws, _) = connect_async(&ws_url)
            .await
            .with_context(|| format!("BrowserEventHub WebSocket connection failed at {ws_url}"))?;

        let (mut ws_sink, mut ws_stream) = ws.split();
        let (outgoing_tx, mut outgoing_rx) = mpsc::unbounded_channel::<String>();
        let (broadcast_tx, _) = broadcast::channel(EVENT_BROADCAST_CAPACITY);

        let hub = Arc::new(Self {
            port,
            connected: AtomicBool::new(true),
            next_id: AtomicU64::new(1),
            outgoing_tx,
            pending: Arc::new(std::sync::Mutex::new(HashMap::new())),
            state: Arc::new(std::sync::Mutex::new(HubState::new())),
            broadcast_tx,
            tasks: std::sync::Mutex::new(Vec::new()),
        });

        let writer_hub = Arc::clone(&hub);
        let writer_handle = tokio::spawn(async move {
            while let Some(msg) = outgoing_rx.recv().await {
                if let Err(e) = ws_sink.send(Message::text(msg)).await {
                    debug!("BrowserEventHub writer closed: {e}");
                    break;
                }
            }
            writer_hub.connected.store(false, Ordering::SeqCst);
        });

        let reader_hub = Arc::clone(&hub);
        let reader_handle = tokio::spawn(async move {
            while let Some(frame) = ws_stream.next().await {
                match frame {
                    Ok(Message::Text(text)) => {
                        let Ok(json) = serde_json::from_str::<serde_json::Value>(text.as_str())
                        else {
                            continue;
                        };
                        if let Some(id) = json.get("id").and_then(|v| v.as_u64()) {
                            let tx = reader_hub
                                .pending
                                .lock()
                                .ok()
                                .and_then(|mut map| map.remove(&id));
                            if let Some(tx) = tx {
                                if let Some(err) = json.get("error") {
                                    let _ = tx.send(Err(anyhow::anyhow!("CDP error: {err}")));
                                } else {
                                    let res = json
                                        .get("result")
                                        .cloned()
                                        .unwrap_or(serde_json::Value::Null);
                                    let _ = tx.send(Ok(res));
                                }
                            }
                        } else if let Some(method) = json.get("method").and_then(|v| v.as_str()) {
                            let sid = json.get("sessionId").and_then(|v| v.as_str());
                            let params = json
                                .get("params")
                                .cloned()
                                .unwrap_or(serde_json::Value::Null);
                            let effects = {
                                match reader_hub.state.lock() {
                                    Ok(mut st) => st.process_event(sid, method, &params),
                                    Err(_) => Vec::new(),
                                }
                            };
                            reader_hub.dispatch_side_effects(effects);
                        }
                    }
                    Ok(Message::Close(_)) => break,
                    Ok(_) => {}
                    Err(e) => {
                        debug!("BrowserEventHub reader error: {e}");
                        break;
                    }
                }
            }

            reader_hub.connected.store(false, Ordering::SeqCst);
            if let Ok(mut pending) = reader_hub.pending.lock() {
                for (_, tx) in pending.drain() {
                    let _ = tx.send(Err(anyhow::anyhow!("BrowserEventHub WebSocket closed")));
                }
            }
            debug!("BrowserEventHub reader exited (port {})", reader_hub.port);
        });

        if let Ok(mut tasks) = hub.tasks.lock() {
            tasks.push(writer_handle.abort_handle());
            tasks.push(reader_handle.abort_handle());
        }

        // Enable target discovery across the entire browser.
        hub.send_cmd(
            None,
            "Target.setDiscoverTargets",
            serde_json::json!({ "discover": true }),
        )
        .await?;

        // Enable download progress events without changing Chrome's default download behavior.
        let _ = hub
            .send_cmd_timeout(
                None,
                "Browser.setDownloadBehavior",
                serde_json::json!({ "behavior": "default", "eventsEnabled": true }),
                Duration::from_secs(2),
            )
            .await;

        // Deterministically attach to all currently open page targets so initial
        // focus/visibility state is populated before the first browser action runs.
        if let Ok(res) = hub
            .send_cmd_timeout(
                None,
                "Target.getTargets",
                serde_json::json!({}),
                Duration::from_secs(3),
            )
            .await
            && let Some(infos) = res.get("targetInfos").and_then(|v| v.as_array())
        {
            let mut initial_pages = Vec::new();
            for info in infos {
                if info.get("type").and_then(|v| v.as_str()) != Some("page") {
                    continue;
                }
                let Some(id) = info.get("targetId").and_then(|v| v.as_str()) else {
                    continue;
                };
                let url = info.get("url").and_then(|v| v.as_str()).unwrap_or("");
                let title = info.get("title").and_then(|v| v.as_str()).unwrap_or("");
                if should_ignore_page_url(url) {
                    continue;
                }
                if let Ok(mut st) = hub.state.lock() {
                    st.targets.entry(id.to_string()).or_insert_with(|| {
                        TrackedTarget::new(id.to_string(), title.into(), url.into())
                    });
                }
                initial_pages.push((id.to_string(), url.to_string()));
            }

            let mut handles = Vec::with_capacity(initial_pages.len());
            for (tid, url) in initial_pages {
                let h = Arc::clone(&hub);
                handles.push(tokio::spawn(async move {
                    let _ = h.attach_page_target(&tid, Some(&url)).await;
                }));
            }
            for h in handles {
                let _ = timeout(Duration::from_secs(3), h).await;
            }
        }

        info!("BrowserEventHub ready on port {port}");
        Ok(hub)
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    fn dispatch_side_effects(self: &Arc<Self>, effects: Vec<HubSideEffect>) {
        for effect in effects {
            match effect {
                HubSideEffect::Broadcast(rec) => {
                    let _ = self.broadcast_tx.send(rec);
                }
                HubSideEffect::AttachTarget { target_id, url } => {
                    let hub = Arc::clone(self);
                    tokio::spawn(async move {
                        if let Err(e) = hub.attach_page_target(&target_id, Some(&url)).await {
                            debug!("BrowserEventHub attach failed for target {target_id}: {e}");
                        }
                    });
                }
                HubSideEffect::AutoHandleDialog {
                    session_id,
                    accept,
                    prompt_text,
                } => {
                    let hub = Arc::clone(self);
                    tokio::spawn(async move {
                        let mut params = serde_json::json!({ "accept": accept });
                        if let Some(txt) = prompt_text {
                            params["promptText"] = serde_json::json!(txt);
                        }
                        if let Err(e) = hub
                            .send_cmd_timeout(
                                Some(&session_id),
                                "Page.handleJavaScriptDialog",
                                params,
                                Duration::from_secs(3),
                            )
                            .await
                        {
                            debug!("BrowserEventHub auto-handle dialog failed: {e}");
                        }
                    });
                }
            }
        }
    }

    pub async fn send_cmd(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value> {
        self.send_cmd_timeout(
            session_id,
            method,
            params,
            Duration::from_secs(HUB_CMD_TIMEOUT_SECS),
        )
        .await
    }

    pub async fn send_cmd_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: serde_json::Value,
        dur: Duration,
    ) -> Result<serde_json::Value> {
        if !self.is_connected() {
            bail!("BrowserEventHub is disconnected");
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut msg = serde_json::json!({
            "id": id,
            "method": method,
            "params": params,
        });
        if let Some(sid) = session_id {
            msg["sessionId"] = serde_json::json!(sid);
        }

        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("BrowserEventHub pending lock poisoned"))?;
            pending.insert(id, tx);
        }

        if let Err(e) = self.outgoing_tx.send(msg.to_string()) {
            if let Ok(mut pending) = self.pending.lock() {
                pending.remove(&id);
            }
            bail!("Failed to enqueue BrowserEventHub command {method}: {e}");
        }

        match timeout(dur, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => bail!("BrowserEventHub command {method} canceled (connection closed)"),
            Err(_) => {
                if let Ok(mut pending) = self.pending.lock() {
                    pending.remove(&id);
                }
                bail!(
                    "BrowserEventHub command {method} timed out after {}ms",
                    dur.as_millis()
                );
            }
        }
    }

    async fn attach_page_target(
        self: &Arc<Self>,
        target_id: &str,
        url: Option<&str>,
    ) -> Result<()> {
        if let Some(u) = url
            && should_ignore_page_url(u)
        {
            return Ok(());
        }

        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("HubState lock poisoned"))?;
            if st.target_to_session.contains_key(target_id)
                || !st.attaching.insert(target_id.to_string())
            {
                return Ok(());
            }
        }

        let attach_res = self
            .send_cmd_timeout(
                None,
                "Target.attachToTarget",
                serde_json::json!({
                    "targetId": target_id,
                    "flatten": true,
                }),
                Duration::from_secs(3),
            )
            .await;

        let session_id = match attach_res {
            Ok(val) => match val.get("sessionId").and_then(|v| v.as_str()) {
                Some(sid) => sid.to_string(),
                None => {
                    if let Ok(mut st) = self.state.lock() {
                        st.attaching.remove(target_id);
                    }
                    bail!("Target.attachToTarget returned no sessionId");
                }
            },
            Err(e) => {
                if let Ok(mut st) = self.state.lock() {
                    st.attaching.remove(target_id);
                }
                return Err(e);
            }
        };

        if let Ok(mut st) = self.state.lock() {
            st.attaching.remove(target_id);
            st.session_to_target
                .insert(session_id.clone(), target_id.to_string());
            st.target_to_session
                .insert(target_id.to_string(), session_id.clone());
        }

        // Best-effort domain enables and visibility hook on the flattened session.
        let short = Duration::from_secs(2);
        let _ = self
            .send_cmd_timeout(
                Some(&session_id),
                "Page.enable",
                serde_json::json!({}),
                short,
            )
            .await;
        let _ = self
            .send_cmd_timeout(
                Some(&session_id),
                "Runtime.enable",
                serde_json::json!({}),
                short,
            )
            .await;
        let _ = self
            .send_cmd_timeout(
                Some(&session_id),
                "Network.enable",
                serde_json::json!({}),
                short,
            )
            .await;
        let _ = self
            .send_cmd_timeout(
                Some(&session_id),
                "Runtime.addBinding",
                serde_json::json!({ "name": "__archonVisibility" }),
                short,
            )
            .await;
        if let Ok(script_res) = self
            .send_cmd_timeout(
                Some(&session_id),
                "Page.addScriptToEvaluateOnNewDocument",
                serde_json::json!({ "source": JS_VISIBILITY_HOOK }),
                short,
            )
            .await
            && let Some(identifier) = script_res.get("identifier").and_then(|v| v.as_str())
            && let Ok(mut st) = self.state.lock()
        {
            st.script_ids
                .insert(session_id.clone(), identifier.to_string());
        }

        // Immediately evaluate the hook so we capture current visibility/focus
        // even for tabs that were already open before the hub connected.
        if let Ok(eval_res) = self
            .send_cmd_timeout(
                Some(&session_id),
                "Runtime.evaluate",
                serde_json::json!({
                    "expression": JS_VISIBILITY_HOOK,
                    "returnByValue": true,
                }),
                Duration::from_millis(800),
            )
            .await
            && let Some(val) = eval_res.pointer("/result/value")
        {
            let visible = val.get("state").and_then(|v| v.as_str()) == Some("visible");
            let focused = val
                .get("focused")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let page_url = val.get("url").and_then(|v| v.as_str());
            let page_title = val.get("title").and_then(|v| v.as_str());
            if let Ok(mut st) = self.state.lock() {
                let _ = st.update_target_visibility(
                    target_id, visible, focused, "init", page_url, page_title,
                );
            }
        }

        Ok(())
    }

    async fn ensure_targets_attached(self: &Arc<Self>, pages: &[PageTarget]) {
        let missing: Vec<(String, String)> = {
            let Ok(st) = self.state.lock() else {
                return;
            };
            pages
                .iter()
                .filter(|p| {
                    !should_ignore_page_url(&p.url)
                        && !st.target_to_session.contains_key(&p.id)
                        && !st.attaching.contains(&p.id)
                })
                .map(|p| (p.id.clone(), p.url.clone()))
                .collect()
        };

        if missing.is_empty() {
            return;
        }

        let mut handles = Vec::with_capacity(missing.len());
        for (tid, url) in missing {
            let hub = Arc::clone(self);
            handles.push(tokio::spawn(async move {
                let _ = hub.attach_page_target(&tid, Some(&url)).await;
            }));
        }
        for h in handles {
            let _ = timeout(Duration::from_secs(2), h).await;
        }
    }

    /// Lightweight live visibility probe across attached page sessions when
    /// no tab is currently marked visible (e.g. after closing the active tab).
    async fn probe_visibility(self: &Arc<Self>, pages: &[PageTarget]) {
        let targets_to_probe: Vec<(String, String)> = {
            let Ok(st) = self.state.lock() else {
                return;
            };
            pages
                .iter()
                .filter_map(|p| {
                    if st.pending_dialogs.contains_key(&p.id) {
                        return None;
                    }
                    let sid = st.target_to_session.get(&p.id)?;
                    Some((p.id.clone(), sid.clone()))
                })
                .collect()
        };

        let mut handles = Vec::with_capacity(targets_to_probe.len());
        for (tid, sid) in targets_to_probe {
            let hub = Arc::clone(self);
            handles.push(tokio::spawn(async move {
                let expr = "({ state: document.visibilityState || 'hidden', focused: typeof document.hasFocus === 'function' ? document.hasFocus() : false, url: location.href || '', title: document.title || '' })";
                if let Ok(res) = hub
                    .send_cmd_timeout(
                        Some(&sid),
                        "Runtime.evaluate",
                        serde_json::json!({ "expression": expr, "returnByValue": true }),
                        Duration::from_millis(400),
                    )
                    .await
                    && let Some(val) = res.pointer("/result/value")
                {
                    let visible = val.get("state").and_then(|v| v.as_str()) == Some("visible");
                    let focused = val
                        .get("focused")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let url = val.get("url").and_then(|v| v.as_str());
                    let title = val.get("title").and_then(|v| v.as_str());
                    if let Ok(mut st) = hub.state.lock() {
                        let _ = st.update_target_visibility(
                            &tid, visible, focused, "probe", url, title,
                        );
                    }
                }
            }));
        }
        for h in handles {
            let _ = timeout(Duration::from_millis(500), h).await;
        }
    }

    pub async fn resolve_active_target<'a>(
        self: &Arc<Self>,
        pages: &'a [PageTarget],
        tab_selector: Option<&str>,
    ) -> Result<&'a PageTarget> {
        if pages.is_empty() {
            bail!("No 'page' target found in CDP target list. Is a tab open?");
        }
        if tab_selector.is_some_and(|s| !s.trim().is_empty()) {
            return resolve_page_target(pages, tab_selector);
        }

        self.ensure_targets_attached(pages).await;

        if pages.len() == 1 {
            return Ok(&pages[0]);
        }

        let picked = self.state.lock().ok().and_then(|st| {
            pick_active_target_id(pages, &st.targets, st.active_target_id.as_deref())
                .map(str::to_owned)
        });
        if let Some(id) = picked
            && let Some(found) = pages.iter().find(|p| p.id == id)
        {
            return Ok(found);
        }

        // No visible tab recorded yet — probe attached sessions directly.
        self.probe_visibility(pages).await;
        let picked = self.state.lock().ok().and_then(|st| {
            pick_active_target_id(pages, &st.targets, st.active_target_id.as_deref())
                .map(str::to_owned)
        });
        if let Some(id) = picked
            && let Some(found) = pages.iter().find(|p| p.id == id)
        {
            return Ok(found);
        }

        Ok(&pages[0])
    }

    pub fn has_pending_dialog(&self, target_id: &str) -> bool {
        self.state
            .lock()
            .ok()
            .is_some_and(|st| st.pending_dialogs.contains_key(target_id))
    }

    pub fn pending_dialogs(&self) -> Vec<DialogInfo> {
        self.state
            .lock()
            .ok()
            .map(|st| st.pending_dialogs.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn dialog_policy(&self) -> DialogPolicy {
        self.state
            .lock()
            .ok()
            .map(|st| st.dialog_policy)
            .unwrap_or(DialogPolicy::Manual)
    }

    pub fn set_dialog_policy(&self, policy: DialogPolicy) {
        if let Ok(mut st) = self.state.lock() {
            st.dialog_policy = policy;
        }
    }

    pub async fn handle_dialog(
        self: &Arc<Self>,
        target_id: Option<&str>,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> Result<String> {
        let (tid, sid, dialog) = {
            let st = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("HubState lock poisoned"))?;
            let chosen = if let Some(id) = target_id {
                st.pending_dialogs.get(id).cloned()
            } else if let Some(ref active) = st.active_target_id {
                st.pending_dialogs
                    .get(active)
                    .cloned()
                    .or_else(|| st.pending_dialogs.values().next().cloned())
            } else {
                st.pending_dialogs.values().next().cloned()
            };
            let Some(info) = chosen else {
                bail!("No open JavaScript dialog found.");
            };
            let Some(sid) = st.target_to_session.get(&info.target_id).cloned() else {
                bail!(
                    "Dialog is open on tab '{}', but the Event Hub has no attached session for it.",
                    info.target_id
                );
            };
            (info.target_id.clone(), sid, info)
        };

        let mut params = serde_json::json!({ "accept": accept });
        if let Some(txt) = prompt_text {
            params["promptText"] = serde_json::json!(txt);
        }
        self.send_cmd_timeout(
            Some(&sid),
            "Page.handleJavaScriptDialog",
            params,
            Duration::from_secs(5),
        )
        .await?;

        if let Ok(mut st) = self.state.lock() {
            st.pending_dialogs.remove(&tid);
        }

        let verb = if accept { "Accepted" } else { "Dismissed" };
        Ok(format!(
            "{verb} {} dialog on tab {tid}: {:?}",
            dialog.dialog_type, dialog.message
        ))
    }

    fn active_blocking_requests(&self, target_id: &str) -> usize {
        let now = Instant::now();
        self.state
            .lock()
            .ok()
            .map(|st| {
                st.in_flight
                    .values()
                    .filter(|r| r.target_id == target_id && is_idle_blocking_request(r, now))
                    .count()
            })
            .unwrap_or(0)
    }

    fn is_target_loading(&self, target_id: &str) -> bool {
        self.state
            .lock()
            .ok()
            .and_then(|st| st.targets.get(target_id).map(|t| t.is_loading))
            .unwrap_or(false)
    }

    pub fn latest_event_seq(&self) -> u64 {
        self.state
            .lock()
            .ok()
            .map(|st| st.next_seq.saturating_sub(1))
            .unwrap_or(0)
    }

    pub fn target_badges(&self, target_id: &str) -> TargetBadges {
        let now = Instant::now();
        let Ok(st) = self.state.lock() else {
            return TargetBadges::default();
        };
        let target = st.targets.get(target_id);
        let in_flight_requests = st
            .in_flight
            .values()
            .filter(|r| r.target_id == target_id && is_idle_blocking_request(r, now))
            .count();
        let console_errors = st
            .console
            .iter()
            .filter(|c| {
                c.target_id == target_id && matches!(c.level.as_str(), "error" | "exception")
            })
            .count();
        TargetBadges {
            visible: target.is_some_and(|t| t.visible),
            focused: target.is_some_and(|t| t.focused),
            loading: target.is_some_and(|t| t.is_loading),
            has_dialog: st.pending_dialogs.contains_key(target_id),
            in_flight_requests,
            console_errors,
        }
    }

    pub fn summary_counts(&self, target_id: Option<&str>) -> HubSummaryCounts {
        let now = Instant::now();
        let Ok(st) = self.state.lock() else {
            return HubSummaryCounts::default();
        };
        let matches_target = |tid: &str| target_id.is_none_or(|wanted| wanted == tid);
        HubSummaryCounts {
            tracked_targets: st.targets.len(),
            total_events: st.events.len(),
            console_errors: st
                .console
                .iter()
                .filter(|c| {
                    matches_target(&c.target_id)
                        && matches!(c.level.as_str(), "error" | "exception")
                })
                .count(),
            in_flight_requests: st
                .in_flight
                .values()
                .filter(|r| matches_target(&r.target_id) && is_idle_blocking_request(r, now))
                .count(),
            failed_requests: st
                .network
                .iter()
                .filter(|n| {
                    matches_target(&n.target_id)
                        && (n.state == "failed" || n.status.is_some_and(|s| s >= 400))
                })
                .count(),
            active_downloads: st
                .downloads
                .values()
                .filter(|d| d.state == "inProgress")
                .count(),
            dialog_policy: st.dialog_policy.as_str(),
        }
    }

    pub fn query_events(
        &self,
        target_id: Option<&str>,
        category: Option<&str>,
        text: Option<&str>,
        since: Option<u64>,
        limit: usize,
    ) -> (Vec<BrowserEventRecord>, u64) {
        let Ok(st) = self.state.lock() else {
            return (Vec::new(), 0);
        };
        let cat_lower = category
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let text_lower = text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let mut matched: Vec<BrowserEventRecord> = st
            .events
            .iter()
            .filter(|e| since.is_none_or(|s| e.seq > s))
            .filter(|e| target_id.is_none_or(|tid| e.target_id.as_deref() == Some(tid)))
            .filter(|e| {
                cat_lower.as_ref().is_none_or(|c| {
                    e.category.to_ascii_lowercase() == *c
                        || e.event.to_ascii_lowercase().contains(c)
                })
            })
            .filter(|e| {
                text_lower.as_ref().is_none_or(|q| {
                    e.summary.to_ascii_lowercase().contains(q)
                        || e.event.to_ascii_lowercase().contains(q)
                        || e.details
                            .as_ref()
                            .is_some_and(|d| d.to_string().to_ascii_lowercase().contains(q))
                })
            })
            .cloned()
            .collect();

        if matched.len() > limit {
            matched = matched.split_off(matched.len() - limit);
        }
        let latest_seq = st.next_seq.saturating_sub(1);
        (matched, latest_seq)
    }

    pub fn query_console(
        &self,
        target_id: Option<&str>,
        level: Option<&str>,
        text: Option<&str>,
        limit: usize,
    ) -> Vec<ConsoleEntry> {
        let Ok(st) = self.state.lock() else {
            return Vec::new();
        };
        let level_lower = level
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let text_lower = text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let mut matched: Vec<ConsoleEntry> = st
            .console
            .iter()
            .filter(|c| target_id.is_none_or(|tid| c.target_id == tid))
            .filter(|c| {
                level_lower.as_ref().is_none_or(|lvl| match lvl.as_str() {
                    "errors" => matches!(c.level.as_str(), "error" | "exception"),
                    "warn" => c.level == "warning",
                    other => c.level.to_ascii_lowercase() == other,
                })
            })
            .filter(|c| {
                text_lower.as_ref().is_none_or(|q| {
                    c.message.to_ascii_lowercase().contains(q)
                        || c.url
                            .as_deref()
                            .is_some_and(|u| u.to_ascii_lowercase().contains(q))
                })
            })
            .cloned()
            .collect();

        if matched.len() > limit {
            matched = matched.split_off(matched.len() - limit);
        }
        matched
    }

    pub fn query_network(
        &self,
        target_id: Option<&str>,
        filter: Option<&str>,
        text: Option<&str>,
        limit: usize,
    ) -> (Vec<NetworkEntry>, usize) {
        let Ok(st) = self.state.lock() else {
            return (Vec::new(), 0);
        };
        let now = Instant::now();
        let filter_lower = filter
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let text_lower = text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let in_flight_entries: Vec<NetworkEntry> = st
            .in_flight
            .values()
            .filter(|r| target_id.is_none_or(|tid| r.target_id == tid))
            .map(|r| NetworkEntry {
                seq: 0,
                timestamp_ms: r.started_at_ms,
                target_id: r.target_id.clone(),
                method: r.method.clone(),
                url: r.url.clone(),
                resource_type: r.resource_type.clone(),
                state: "in_flight".into(),
                status: r.status,
                mime_type: r.mime_type.clone(),
                duration_ms: Some(now.saturating_duration_since(r.started_at).as_millis() as u64),
                encoded_bytes: None,
                error_text: None,
            })
            .collect();
        let in_flight_count = in_flight_entries.len();

        let mut combined: Vec<NetworkEntry> = st
            .network
            .iter()
            .filter(|n| target_id.is_none_or(|tid| n.target_id == tid))
            .cloned()
            .collect();
        combined.extend(in_flight_entries);

        let mut matched: Vec<NetworkEntry> = combined
            .into_iter()
            .filter(|n| {
                filter_lower.as_ref().is_none_or(|f| match f.as_str() {
                    "failed" | "error" | "errors" => {
                        n.state == "failed" || n.status.is_some_and(|s| s >= 400)
                    }
                    "in_flight" | "pending" | "active" => n.state == "in_flight",
                    "completed" | "ok" => {
                        n.state == "completed" && n.status.is_none_or(|s| s < 400)
                    }
                    other => n.resource_type.to_ascii_lowercase() == other,
                })
            })
            .filter(|n| {
                text_lower.as_ref().is_none_or(|q| {
                    n.url.to_ascii_lowercase().contains(q)
                        || n.method.to_ascii_lowercase().contains(q)
                        || n.mime_type
                            .as_deref()
                            .is_some_and(|m| m.to_ascii_lowercase().contains(q))
                        || n.error_text
                            .as_deref()
                            .is_some_and(|e| e.to_ascii_lowercase().contains(q))
                })
            })
            .collect();

        if matched.len() > limit {
            matched = matched.split_off(matched.len() - limit);
        }
        (matched, in_flight_count)
    }

    pub fn reset_events(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.events.clear();
        }
    }

    pub fn reset_console(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.console.clear();
        }
    }

    pub fn reset_network(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.network.clear();
        }
    }

    /// Event-driven wait until `target_id` finishes loading and has zero
    /// blocking in-flight network requests for `idle_window`, up to `max_wait`.
    pub async fn wait_for_idle(
        &self,
        target_id: &str,
        idle_window: Duration,
        max_wait: Duration,
    ) -> IdleWaitReport {
        let start = Instant::now();
        let deadline = start + max_wait;
        let baseline_seq = self.latest_event_seq();
        let mut rx = self.broadcast_tx.subscribe();
        let mut quiet_since: Option<Instant> = None;

        let settled = loop {
            let now = Instant::now();
            let busy =
                self.is_target_loading(target_id) || self.active_blocking_requests(target_id) > 0;
            if busy {
                quiet_since = None;
            } else {
                let since = *quiet_since.get_or_insert(now);
                if now.saturating_duration_since(since) >= idle_window {
                    break true;
                }
            }

            if now >= deadline {
                break false;
            }

            let next_wake = match quiet_since {
                Some(since) => (since + idle_window).min(deadline),
                None => (now + Duration::from_millis(200)).min(deadline),
            };
            let wait_dur = next_wake.saturating_duration_since(Instant::now());

            tokio::select! {
                ev = rx.recv() => {
                    match ev {
                        Ok(rec) if rec.target_id.as_deref() == Some(target_id) => {
                            if matches!(
                                rec.event.as_str(),
                                "frame_started_loading" | "frame_navigated"
                            ) {
                                quiet_since = None;
                            }
                        }
                        Ok(_) => {}
                        Err(broadcast::error::RecvError::Lagged(_)) => {}
                        Err(broadcast::error::RecvError::Closed) => break false,
                    }
                }
                _ = sleep(wait_dur) => {}
            }
        };

        let (console_errors, failed_requests) = self
            .state
            .lock()
            .ok()
            .map(|st| {
                let errs = st
                    .console
                    .iter()
                    .filter(|c| {
                        c.seq > baseline_seq
                            && c.target_id == target_id
                            && matches!(c.level.as_str(), "error" | "exception")
                    })
                    .count();
                let fails = st
                    .network
                    .iter()
                    .filter(|n| {
                        n.seq > baseline_seq
                            && n.target_id == target_id
                            && (n.state == "failed" || n.status.is_some_and(|s| s >= 400))
                    })
                    .count();
                (errs, fails)
            })
            .unwrap_or((0, 0));

        IdleWaitReport {
            target_id: target_id.to_string(),
            settled,
            elapsed_ms: start.elapsed().as_millis() as u64,
            idle_window_ms: idle_window.as_millis() as u64,
            remaining_in_flight: self.active_blocking_requests(target_id),
            console_errors_during_wait: console_errors,
            failed_requests_during_wait: failed_requests,
        }
    }

    /// Send CDP `Browser.close` through this hub's browser-level WebSocket.
    pub async fn close_browser(&self) -> Result<()> {
        // Chrome often drops the WebSocket mid-shutdown before replying; treat
        // a dropped-channel error after sending as delivery success if it happens.
        let res = self
            .send_cmd_timeout(
                None,
                "Browser.close",
                serde_json::json!({}),
                Duration::from_secs(3),
            )
            .await;
        match res {
            Ok(_) => Ok(()),
            Err(e) if !self.is_connected() => {
                debug!("Browser.close dropped connection during shutdown: {e}");
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Gracefully detach from Chrome: best-effort removes our registered
    /// `Page.addScriptToEvaluateOnNewDocument` hooks so long-lived tabs in a
    /// persistent Chrome do not accumulate duplicate scripts across sessions,
    /// then tears down the Event Hub tasks and WebSocket.
    pub async fn disconnect(&self) {
        if self.is_connected() {
            let scripts: Vec<(String, String)> = self
                .state
                .lock()
                .map(|mut st| st.script_ids.drain().collect())
                .unwrap_or_default();
            if !scripts.is_empty() {
                let _ = timeout(Duration::from_secs(1), async {
                    for (sid, identifier) in scripts {
                        let _ = self
                            .send_cmd_timeout(
                                Some(&sid),
                                "Page.removeScriptToEvaluateOnNewDocument",
                                serde_json::json!({ "identifier": identifier }),
                                Duration::from_millis(250),
                            )
                            .await;
                    }
                })
                .await;
            }
        }
        self.close();
    }

    pub fn close(&self) {
        self.connected.store(false, Ordering::SeqCst);
        if let Ok(mut tasks) = self.tasks.lock() {
            for handle in tasks.drain(..) {
                handle.abort();
            }
        }
        if let Ok(mut pending) = self.pending.lock() {
            for (_, tx) in pending.drain() {
                let _ = tx.send(Err(anyhow::anyhow!("BrowserEventHub closed")));
            }
        }
    }
}
