use anyhow::{Context, Result, bail};
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep, timeout};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tracing::{debug, info, warn};

use super::extract::format_ax_tree;
use crate::processes::ProcessRegistry;

/// A realistic modern Chrome user-agent string for Linux.
pub const REALISTIC_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

/// Returns a pseudo-random duration in `[min_ms, max_ms]` milliseconds.
///
/// Uses the current system-time nanosecond component mixed with a golden-ratio
/// multiplier to produce a well-distributed value without requiring a `rand`
/// dependency. Sufficient for simulating human-like timing variation.
pub fn human_delay(min_ms: u64, max_ms: u64) -> Duration {
    let range = max_ms.saturating_sub(min_ms);
    if range == 0 {
        return Duration::from_millis(min_ms);
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    // Mix with a large odd constant to spread the low bits.
    let seed = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(nanos << 32);
    let offset = seed % (range + 1);
    Duration::from_millis(min_ms + offset)
}

/// Returns a pseudo-random pixel offset in `[-max_px, +max_px]`.
///
/// Used to add small positional jitter so clicks don't always land on the
/// exact center pixel of an element (which is a strong bot fingerprint).
pub fn jitter_px(max_px: f64) -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    let seed = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(nanos << 32);
    // Map to [-max_px, +max_px]
    let unit = (seed % 2001) as f64 / 1000.0; // [0, 2]
    (unit - 1.0) * max_px
}

/// Returns a randomized window size string from common desktop resolutions.
///
/// Avoids always launching with the same fixed viewport, which is a detectable
/// bot fingerprint.
pub fn random_window_size() -> &'static str {
    let sizes: [&str; 4] = ["1366,768", "1440,900", "1536,864", "1920,1080"];
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    let seed = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(nanos << 32);
    sizes[(seed % sizes.len() as u64) as usize]
}

/// Locate a Chrome/Chromium binary to spawn a managed CDP instance.
///
/// Resolution order: `CHROME_BIN` env var, then the first match on `PATH`,
/// then a couple of common install directories.
pub fn find_chrome_binary() -> Option<PathBuf> {
    const NAMES: &[&str] = &[
        "google-chrome-stable",
        "google-chrome",
        "chromium",
        "chromium-browser",
    ];
    if let Ok(raw) = std::env::var("CHROME_BIN")
        && !raw.trim().is_empty()
    {
        let path = PathBuf::from(raw.trim());
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in NAMES {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    for name in NAMES {
        for dir in ["/usr/bin", "/usr/local/bin"] {
            let candidate = PathBuf::from(dir).join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Shared JS DOM helpers injected into CDP `Runtime.evaluate` calls for
/// deep (Shadow DOM-piercing) queries, label resolution, and unique selector building.
const JS_DOM_HELPERS: &str = r#"
const __archonIsVisible = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
};

const __archonQueryAllDeep = (root, sel) => {
    const out = [];
    const seen = new Set();
    const visit = (node) => {
        if (!node || !node.querySelectorAll) return;
        for (const el of node.querySelectorAll(sel)) {
            if (!seen.has(el)) {
                seen.add(el);
                out.push(el);
            }
        }
        for (const el of node.querySelectorAll('*')) {
            if (el.shadowRoot) visit(el.shadowRoot);
        }
    };
    visit(root);
    return out;
};

const __archonFindByLabel = (root, label) => {
    const target = label.trim();
    const lower = target.toLowerCase();
    const sel = 'button, a, [role="button"], [role="menuitem"], [role="tab"], [role="link"], [role="combobox"], input, textarea, select, [contenteditable="true"], [aria-label]';
    const els = __archonQueryAllDeep(root, sel).filter(__archonIsVisible);
    const stringsFor = (el) => {
        const list = [];
        const al = el.getAttribute('aria-label');
        if (al) list.push(al.trim());
        const title = el.getAttribute('title');
        if (title) list.push(title.trim());
        const ph = el.getAttribute('placeholder');
        if (ph) list.push(ph.trim());
        if (el.labels && el.labels[0] && el.labels[0].textContent) {
            list.push(el.labels[0].textContent.trim());
        }
        if (el.tagName === 'INPUT' && ['button', 'submit', 'reset'].includes((el.type || '').toLowerCase()) && el.value) {
            list.push(el.value.trim());
        }
        const txt = (el.textContent || '').trim();
        if (txt) list.push(txt);
        return list;
    };
    let ciMatch = null;
    for (const el of els) {
        const vals = stringsFor(el);
        if (vals.some(v => v === target)) return el;
        if (!ciMatch && vals.some(v => v.toLowerCase() === lower)) ciMatch = el;
    }
    return ciMatch;
};

const __archonEscapeAttr = (val) => val.replace(/\\/g, '\\\\').replace(/"/g, '\\"');

const __archonBuildSelector = (el) => {
    const inShadow = el.getRootNode() !== document;
    const buildInRoot = (node, rootNode) => {
        if (node.id) {
            const idSel = '#' + CSS.escape(node.id);
            if (rootNode.querySelectorAll(idSel).length === 1) return idSel;
        }
        const al = node.getAttribute('aria-label');
        if (al) {
            const alSel = node.tagName.toLowerCase() + '[aria-label="' + __archonEscapeAttr(al) + '"]';
            if (rootNode.querySelectorAll(alSel).length === 1) return alSel;
        }
        const testId = node.getAttribute('data-testid');
        if (testId) {
            const tidSel = '[data-testid="' + __archonEscapeAttr(testId) + '"]';
            if (rootNode.querySelectorAll(tidSel).length === 1) return tidSel;
        }
        const parts = [];
        let cur = node;
        while (cur && cur !== rootNode && cur !== document.body && cur !== document.documentElement) {
            let seg = cur.tagName.toLowerCase();
            if (cur.id) {
                const idSel = '#' + CSS.escape(cur.id);
                if (rootNode.querySelectorAll(idSel).length === 1) {
                    parts.unshift(idSel);
                    break;
                }
            }
            const parent = cur.parentElement;
            if (parent) {
                const sibs = Array.from(parent.children).filter(c => c.tagName === cur.tagName);
                if (sibs.length > 1) {
                    seg += ':nth-of-type(' + (sibs.indexOf(cur) + 1) + ')';
                }
            }
            parts.unshift(seg);
            cur = parent;
        }
        return parts.join(' > ');
    };
    const rootNode = el.getRootNode();
    const sel = buildInRoot(el, rootNode);
    if (!inShadow) return { selector: sel, in_shadow: false, shadow_host: '' };
    const host = rootNode.host;
    return {
        selector: sel,
        in_shadow: true,
        shadow_host: host ? buildInRoot(host, host.getRootNode()) : ''
    };
};
"#;

#[derive(Clone, Copy)]
pub enum ElementTarget<'a> {
    Selector {
        selector: &'a str,
        scope: Option<&'a str>,
    },
    Label {
        label: &'a str,
        scope: Option<&'a str>,
    },
}

impl<'a> ElementTarget<'a> {
    pub fn from_args(
        selector: Option<&'a str>,
        label: Option<&'a str>,
        scope: Option<&'a str>,
        action: &str,
    ) -> Result<Self> {
        let sel = selector.map(str::trim).filter(|s| !s.is_empty());
        let lbl = label.map(str::trim).filter(|s| !s.is_empty());
        let sc = scope.map(str::trim).filter(|s| !s.is_empty());
        match (sel, lbl) {
            (Some(s), _) => Ok(Self::Selector {
                selector: s,
                scope: sc,
            }),
            (None, Some(l)) => Ok(Self::Label {
                label: l,
                scope: sc,
            }),
            (None, None) => bail!("'selector' or 'label' is required for browser:{action}"),
        }
    }

    pub fn scope(&self) -> Option<&'a str> {
        match self {
            Self::Selector { scope, .. } | Self::Label { scope, .. } => *scope,
        }
    }

    pub fn display(&self) -> String {
        match (self, self.scope()) {
            (Self::Selector { selector, .. }, None) => format!("'{selector}'"),
            (Self::Selector { selector, .. }, Some(sc)) => format!("'{selector}' in '{sc}'"),
            (Self::Label { label, .. }, None) => format!("label \"{label}\""),
            (Self::Label { label, .. }, Some(sc)) => format!("label \"{label}\" in '{sc}'"),
        }
    }

    /// JS expression returning the resolved DOM `Element` (or `null`).
    /// Assumes `JS_DOM_HELPERS` is in scope when `scope` is set or `Label` is used.
    pub fn resolve_js_expr(&self) -> String {
        match *self {
            Self::Selector {
                selector,
                scope: None,
            } => format!("document.querySelector({})", js_str(selector)),
            Self::Selector {
                selector,
                scope: Some(sc),
            } => format!(
                "(() => {{ const r = document.querySelector({sc}); return r ? (r.querySelector({sel}) || __archonQueryAllDeep(r, {sel})[0] || null) : null; }})()",
                sc = js_str(sc),
                sel = js_str(selector),
            ),
            Self::Label { label, scope } => {
                let root_expr = match scope {
                    Some(sc) => format!("document.querySelector({})", js_str(sc)),
                    None => "document".to_string(),
                };
                format!(
                    "(() => {{ const r = {root_expr}; return r ? __archonFindByLabel(r, {lbl}) : null; }})()",
                    lbl = js_str(label),
                )
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyEventSpec {
    pub key: String,
    pub code: String,
    pub vk: u32,
    pub text: Option<String>,
}

pub fn key_event_spec(raw: &str) -> KeyEventSpec {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "escape" | "esc" => KeyEventSpec {
            key: "Escape".into(),
            code: "Escape".into(),
            vk: 27,
            text: None,
        },
        "enter" | "return" => KeyEventSpec {
            key: "Enter".into(),
            code: "Enter".into(),
            vk: 13,
            text: Some("\r".into()),
        },
        "tab" => KeyEventSpec {
            key: "Tab".into(),
            code: "Tab".into(),
            vk: 9,
            text: None,
        },
        "backspace" => KeyEventSpec {
            key: "Backspace".into(),
            code: "Backspace".into(),
            vk: 8,
            text: None,
        },
        "delete" | "del" => KeyEventSpec {
            key: "Delete".into(),
            code: "Delete".into(),
            vk: 46,
            text: None,
        },
        "space" | "spacebar" => KeyEventSpec {
            key: " ".into(),
            code: "Space".into(),
            vk: 32,
            text: Some(" ".into()),
        },
        "arrowup" | "up" => KeyEventSpec {
            key: "ArrowUp".into(),
            code: "ArrowUp".into(),
            vk: 38,
            text: None,
        },
        "arrowdown" | "down" => KeyEventSpec {
            key: "ArrowDown".into(),
            code: "ArrowDown".into(),
            vk: 40,
            text: None,
        },
        "arrowleft" | "left" => KeyEventSpec {
            key: "ArrowLeft".into(),
            code: "ArrowLeft".into(),
            vk: 37,
            text: None,
        },
        "arrowright" | "right" => KeyEventSpec {
            key: "ArrowRight".into(),
            code: "ArrowRight".into(),
            vk: 39,
            text: None,
        },
        "home" => KeyEventSpec {
            key: "Home".into(),
            code: "Home".into(),
            vk: 36,
            text: None,
        },
        "end" => KeyEventSpec {
            key: "End".into(),
            code: "End".into(),
            vk: 35,
            text: None,
        },
        "pageup" => KeyEventSpec {
            key: "PageUp".into(),
            code: "PageUp".into(),
            vk: 33,
            text: None,
        },
        "pagedown" => KeyEventSpec {
            key: "PageDown".into(),
            code: "PageDown".into(),
            vk: 34,
            text: None,
        },
        _ => {
            if raw == " " {
                return KeyEventSpec {
                    key: " ".into(),
                    code: "Space".into(),
                    vk: 32,
                    text: Some(" ".into()),
                };
            }
            let mut chars = trimmed.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                let code = if ch.is_ascii_alphabetic() {
                    format!("Key{}", ch.to_ascii_uppercase())
                } else if ch.is_ascii_digit() {
                    format!("Digit{ch}")
                } else {
                    String::new()
                };
                let vk = if ch.is_ascii() {
                    ch.to_ascii_uppercase() as u32
                } else {
                    0
                };
                KeyEventSpec {
                    key: ch.to_string(),
                    code,
                    vk,
                    text: Some(ch.to_string()),
                }
            } else {
                KeyEventSpec {
                    key: trimmed.to_string(),
                    code: trimmed.to_string(),
                    vk: 0,
                    text: None,
                }
            }
        }
    }
}

/// Encode a string as a safe JavaScript string literal (double-quoted).
///
/// Uses JSON string escaping, which is a strict subset of valid JS string
/// literal syntax. This prevents injection when interpolating user-supplied
/// CSS selectors into `Runtime.evaluate` expressions.
pub fn js_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageTarget {
    pub id: String,
    pub title: String,
    pub url: String,
    pub ws_url: String,
}

pub async fn list_page_targets(port: u16) -> Result<Vec<PageTarget>> {
    let targets_url = format!("http://127.0.0.1:{port}/json");
    let targets: Vec<serde_json::Value> = reqwest::get(&targets_url)
        .await
        .with_context(|| {
            format!(
                "Failed to query CDP targets at {targets_url}. \n\
                 Ensure Chrome is running with --remote-debugging-port={port}"
            )
        })?
        .json()
        .await
        .context("Failed to parse CDP target list")?;

    let pages = targets
        .into_iter()
        .filter(|t| t.get("type").and_then(|v| v.as_str()) == Some("page"))
        .filter_map(|t| {
            let ws_url = t.get("webSocketDebuggerUrl")?.as_str()?.to_string();
            let id = t
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let title = t
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let url = t
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            Some(PageTarget {
                id,
                title,
                url,
                ws_url,
            })
        })
        .collect();

    Ok(pages)
}

pub fn resolve_page_target<'a>(
    pages: &'a [PageTarget],
    tab_selector: Option<&str>,
) -> Result<&'a PageTarget> {
    if pages.is_empty() {
        bail!("No 'page' target found in CDP target list. Is a tab open?");
    }
    let Some(raw) = tab_selector.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(&pages[0]);
    };
    if let Ok(idx) = raw.parse::<usize>() {
        return pages.get(idx).ok_or_else(|| {
            anyhow::anyhow!(
                "Tab index {idx} is out of range (found {} open tab(s)). Use browser:tabs to list them.",
                pages.len()
            )
        });
    }
    pages
        .iter()
        .find(|p| p.id == raw || p.id.starts_with(raw))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "No open tab matching id '{raw}'. Use browser:tabs to list available tabs."
            )
        })
}

/// Drives Chrome over the Chrome `DevTools` Protocol (CDP).
///
/// Either attaches to an already-running Chrome (started with
/// `--remote-debugging-port=<port>`), or — when nothing is listening on that
/// port — spawns a visible Chrome instance as a background job through the
/// [`ProcessRegistry`]. Only the managed instance is stopped by
/// [`CdpSession::close`]; the user's own browser is never killed.
pub struct CdpSession {
    ws: Mutex<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    >,
    next_id: AtomicU64,
    pub target_id: String,
    /// Id of the background job for the Chrome instance Archon spawned
    /// itself (`None` when attached to a user-launched browser).
    managed_job: std::sync::Mutex<Option<String>>,
}

impl CdpSession {
    /// Connect to a specific CDP page target via WebSocket.
    pub async fn connect_target(target: &PageTarget) -> Result<Self> {
        info!("Connecting to CDP WebSocket: {}", target.ws_url);
        let (ws, _response) = connect_async(target.ws_url.clone())
            .await
            .with_context(|| format!("WebSocket connection to CDP failed at {}", target.ws_url))?;

        let session = Self {
            ws: Mutex::new(ws),
            next_id: AtomicU64::new(1),
            target_id: target.id.clone(),
            managed_job: std::sync::Mutex::new(None),
        };

        // Enable the CDP domains we need.
        session
            .send_cmd("Page.enable", serde_json::json!({}))
            .await?;
        session
            .send_cmd("Runtime.enable", serde_json::json!({}))
            .await?;
        session
            .send_cmd("DOM.enable", serde_json::json!({}))
            .await?;

        info!(
            "CDP session connected to target '{}' and domains enabled",
            target.id
        );
        Ok(session)
    }

    /// Discover the active page target on `localhost:{port}` and connect via WebSocket.
    pub async fn connect(port: u16) -> Result<Self> {
        let pages = list_page_targets(port).await?;
        let target = resolve_page_target(&pages, None)?;
        Self::connect_target(target).await
    }

    pub fn set_managed_job(&self, job_id: Option<String>) {
        if let Ok(mut guard) = self.managed_job.lock() {
            *guard = job_id;
        }
    }

    pub fn take_managed_job(&self) -> Option<String> {
        self.managed_job.lock().ok().and_then(|mut g| g.take())
    }

    pub fn has_managed_job(&self) -> bool {
        self.managed_job.lock().ok().is_some_and(|g| g.is_some())
    }

    /// Send a CDP command and wait for the matching response by `id`.
    pub async fn send_cmd(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = serde_json::json!({
            "id": id,
            "method": method,
            "params": params,
        });

        let mut ws = self.ws.lock().await;
        ws.send(Message::text(msg.to_string()))
            .await
            .with_context(|| format!("Failed to send CDP command {method}"))?;

        // Read frames until we get the response with our id.
        loop {
            let frame = ws
                .next()
                .await
                .ok_or_else(|| anyhow::anyhow!("WebSocket connection closed"))?
                .with_context(|| format!("WebSocket error during {method}"))?;

            let text = frame
                .to_text()
                .with_context(|| format!("CDP response to {method} was not text"))?;
            let json: serde_json::Value =
                serde_json::from_str(text).context("Failed to parse CDP response")?;

            if json.get("id").and_then(serde_json::Value::as_u64) == Some(id) {
                if let Some(error) = json.get("error") {
                    bail!("CDP error in {method}: {error}");
                }
                return Ok(json
                    .get("result")
                    .cloned()
                    .unwrap_or(serde_json::Value::Null));
            }
            // Event or unrelated response — skip
        }
    }

    /// Evaluate a JavaScript expression and return the result value.
    pub async fn evaluate_raw(&self, expression: &str) -> Result<serde_json::Value> {
        let result = self
            .send_cmd(
                "Runtime.evaluate",
                serde_json::json!({
                    "expression": expression,
                    "returnByValue": true,
                }),
            )
            .await?;

        if let Some(exception) = result.get("exceptionDetails") {
            let desc = exception
                .pointer("/exception/description")
                .and_then(|d| d.as_str())
                .unwrap_or("unknown JS error");
            bail!("JS evaluation failed: {desc}");
        }

        Ok(result
            .pointer("/result/value")
            .cloned()
            .unwrap_or(serde_json::Value::Null))
    }

    pub fn label(&self) -> String {
        match self.managed_job.lock().ok().and_then(|g| g.clone()) {
            Some(job_id) => format!("CDP (managed, job {job_id})"),
            None => "CDP (attached)".into(),
        }
    }

    pub async fn goto(&self, url: &str) -> Result<()> {
        self.send_cmd("Page.navigate", serde_json::json!({"url": url}))
            .await?;
        // Poll document.readyState until the page is fully loaded.
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let state = self.evaluate_raw("document.readyState").await?;
            if state.as_str() == Some("complete") {
                // Human-like settle delay: a real user doesn't act the instant
                // the spinner disappears. Randomize 300–800 ms so consecutive
                // navigations don't produce an identical cadence.
                let settle = human_delay(300, 800);
                debug!("goto: page loaded, settling for {} ms", settle.as_millis());
                sleep(settle).await;
                return Ok(());
            }
            if Instant::now() > deadline {
                bail!("Timed out waiting for page to load: {url}");
            }
            sleep(Duration::from_millis(100)).await;
        }
    }

    /// List the first `limit` visible interactive elements with their attributes
    /// and a suggested CSS selector. Used for diagnostics and the `find` action.
    /// Supports optional case-insensitive `text_filter` and subtree `scope` CSS selector.
    pub async fn list_interactive_elements(
        &self,
        limit: usize,
        text_filter: Option<&str>,
        scope: Option<&str>,
    ) -> Result<Vec<serde_json::Value>> {
        let filter_js = text_filter
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| "null".to_string(), |s| js_str(&s.to_lowercase()));
        let scope_js = scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| "null".to_string(), js_str);

        let expr = format!(
            r#"(() => {{
                {JS_DOM_HELPERS}
                const scopeSel = {scope_js};
                const filterText = {filter_js};
                let root = document;
                if (scopeSel !== null) {{
                    try {{
                        root = document.querySelector(scopeSel);
                    }} catch (e) {{
                        return {{ error: 'Invalid scope CSS selector ' + JSON.stringify(scopeSel) + ': ' + String(e) }};
                    }}
                    if (!root) {{
                        return {{ error: 'Scope element ' + JSON.stringify(scopeSel) + ' not found.' }};
                    }}
                }}
                const interactiveSel = 'input, textarea, select, button, a[href], [role="button"], [role="link"], [role="combobox"], [role="menuitem"], [role="tab"], [contenteditable="true"]';
                let els = __archonQueryAllDeep(root, interactiveSel).filter(__archonIsVisible);
                if (filterText !== null) {{
                    els = els.filter(el => {{
                        const labelText = (el.labels && el.labels[0] && el.labels[0].textContent) || '';
                        const haystack = [
                            el.textContent || '',
                            el.value || '',
                            el.getAttribute('aria-label') || '',
                            el.placeholder || '',
                            el.getAttribute('title') || '',
                            labelText,
                            el.name || '',
                        ].join(' ').toLowerCase();
                        return haystack.includes(filterText);
                    }});
                }}
                const items = els.slice(0, {limit}).map(el => {{
                    const tag = el.tagName.toLowerCase();
                    const ariaLabel = el.getAttribute('aria-label') || '';
                    const href = el.tagName === 'A' ? (el.getAttribute('href') || '').slice(0, 100) : '';
                    let suggested = '';
                    if (el.id) {{
                        suggested = '#' + el.id;
                    }} else if (el.name) {{
                        suggested = tag + '[name="' + __archonEscapeAttr(el.name) + '"]';
                    }} else if (ariaLabel) {{
                        suggested = tag + '[aria-label="' + __archonEscapeAttr(ariaLabel) + '"]';
                    }} else if (el.tagName === 'A') {{
                        suggested = 'a[href="' + __archonEscapeAttr(el.getAttribute('href') || '') + '"]';
                    }} else {{
                        suggested = tag + (el.type ? '[type="' + el.type + '"]' : '');
                    }}
                    return {{
                        tag,
                        id: el.id || '',
                        name: el.name || '',
                        type: el.type || '',
                        role: el.getAttribute('role') || '',
                        aria_label: ariaLabel,
                        placeholder: el.placeholder || '',
                        label: (el.labels && el.labels[0] && el.labels[0].textContent) || '',
                        href,
                        text: (el.textContent || el.value || '').trim().slice(0, 60),
                        suggested_selector: suggested,
                    }};
                }});
                return {{ items }};
            }})()"#
        );
        let val = self.evaluate_raw(&expr).await?;
        if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
            bail!("{err}");
        }
        if let Some(items) = val.get("items").and_then(|v| v.as_array()) {
            return Ok(items.clone());
        }
        if let Some(s) = val.as_str()
            && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s)
        {
            if let Some(err) = parsed.get("error").and_then(|v| v.as_str()) {
                bail!("{err}");
            }
            if let Some(items) = parsed.get("items").and_then(|v| v.as_array()) {
                return Ok(items.clone());
            }
        }
        Ok(vec![])
    }

    /// Locate elements matching a natural-language `description` (optionally scoped
    /// to `scope`), returning top ranked candidates with unique CSS selectors.
    pub async fn locate_elements(
        &self,
        description: &str,
        scope: Option<&str>,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let desc_js = js_str(&description.to_lowercase());
        let scope_js = scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(js_str)
            .unwrap_or_else(|| "null".to_string());

        let expr = format!(
            r#"(() => {{
                {JS_DOM_HELPERS}
                const desc = {desc_js};
                const scopeSel = {scope_js};
                let root = document;
                if (scopeSel !== null) {{
                    try {{
                        root = document.querySelector(scopeSel);
                    }} catch (e) {{
                        return {{ error: 'Invalid scope CSS selector ' + JSON.stringify(scopeSel) + ': ' + String(e) }};
                    }}
                    if (!root) {{
                        return {{ error: 'Scope element ' + JSON.stringify(scopeSel) + ' not found.' }};
                    }}
                }}
                const terms = desc.split(/\s+/).map(t => t.trim()).filter(t => t.length > 0);
                if (terms.length === 0) return {{ items: [] }};

                const candidateSel = 'button, a, input, textarea, select, [role="button"], [role="menuitem"], [role="tab"], [role="link"], [role="combobox"], [aria-label], [data-testid], img[alt]';
                const candidates = __archonQueryAllDeep(root, candidateSel).filter(__archonIsVisible);

                const scored = [];
                for (const el of candidates) {{
                    const ariaLabel = el.getAttribute('aria-label') || '';
                    const title = el.getAttribute('title') || '';
                    const placeholder = el.placeholder || '';
                    const alt = el.getAttribute('alt') || '';
                    const testId = el.getAttribute('data-testid') || '';
                    const labelText = (el.labels && el.labels[0] && el.labels[0].textContent) || '';
                    const text = (el.textContent || el.value || '').trim().slice(0, 200);
                    const cls = (typeof el.className === 'string' ? el.className : '') || '';
                    const tag = el.tagName.toLowerCase();

                    const primary = [ariaLabel, title, placeholder, alt, testId, el.id || '', el.name || '', labelText]
                        .join(' ').toLowerCase();
                    const secondary = [text, cls, tag].join(' ').toLowerCase();

                    let score = 0;
                    for (const t of terms) {{
                        if (t.length === 1) {{
                            const re = new RegExp('(^|\\W)' + t.replace(/[.*+?^${{}}()|[\]\\]/g, '\\$&') + '($|\\W)');
                            if (re.test(primary)) score += 2;
                            else if (re.test(secondary)) score += 1;
                        }} else {{
                            if (primary.includes(t)) score += t.length * 2;
                            else if (secondary.includes(t)) score += t.length;
                        }}
                    }}
                    if (score === 0) continue;

                    if (['button', 'a', 'input', 'textarea', 'select'].includes(tag) || el.getAttribute('role') === 'button' || el.getAttribute('role') === 'menuitem') {{
                        score += 1;
                    }}

                    const built = __archonBuildSelector(el);
                    const entry = {{
                        score,
                        tag,
                        text: text.slice(0, 60),
                        aria_label: ariaLabel,
                        selector: built.selector,
                    }};
                    if (built.in_shadow) {{
                        entry.in_shadow = true;
                        entry.shadow_host = built.shadow_host;
                    }}
                    scored.push(entry);
                }}

                scored.sort((a, b) => b.score - a.score);
                return {{ items: scored.slice(0, {limit}) }};
            }})()"#
        );
        let val = self.evaluate_raw(&expr).await?;
        if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
            bail!("{err}");
        }
        if let Some(items) = val.get("items").and_then(|v| v.as_array()) {
            return Ok(items.clone());
        }
        Ok(vec![])
    }

    pub async fn wait_for_target(
        &self,
        target: ElementTarget<'_>,
        timeout: Duration,
    ) -> Result<()> {
        match target {
            ElementTarget::Selector {
                selector,
                scope: None,
            } => self.wait_for_selector(selector, timeout).await,
            ElementTarget::Selector {
                selector,
                scope: Some(sc),
            } => {
                let sc_js = js_str(sc);
                let sel_js = js_str(selector);
                let expr = format!(
                    r"(() => {{
                        {JS_DOM_HELPERS}
                        let root;
                        try {{
                            root = document.querySelector({sc_js});
                        }} catch (e) {{
                            return {{ kind: 'scope_invalid', detail: String(e) }};
                        }}
                        if (!root) return {{ kind: 'scope_missing' }};
                        try {{
                            const found = root.querySelector({sel_js}) || __archonQueryAllDeep(root, {sel_js})[0] || null;
                            return {{ kind: found !== null ? 'found' : 'missing' }};
                        }} catch (e) {{
                            return {{ kind: 'invalid', detail: String(e) }};
                        }}
                    }})()"
                );
                let deadline = Instant::now() + timeout;
                loop {
                    let probe = self.evaluate_raw(&expr).await?;
                    match probe
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .unwrap_or("missing")
                    {
                        "found" => return Ok(()),
                        "scope_invalid" => {
                            let detail = probe.get("detail").and_then(|v| v.as_str());
                            return Err(self.selector_error(sc, true, detail, None, None).await);
                        }
                        "invalid" => {
                            let detail = probe.get("detail").and_then(|v| v.as_str());
                            return Err(self
                                .selector_error(selector, true, detail, None, Some(sc))
                                .await);
                        }
                        "scope_missing" => {
                            if Instant::now() > deadline {
                                return Err(self
                                    .selector_error(sc, false, None, Some(timeout.as_secs()), None)
                                    .await);
                            }
                            sleep(Duration::from_millis(200)).await;
                        }
                        _ => {
                            if Instant::now() > deadline {
                                return Err(self
                                    .selector_error(
                                        selector,
                                        false,
                                        None,
                                        Some(timeout.as_secs()),
                                        Some(sc),
                                    )
                                    .await);
                            }
                            sleep(Duration::from_millis(200)).await;
                        }
                    }
                }
            }
            ElementTarget::Label { label, scope } => {
                let scope_js = scope.map(js_str).unwrap_or_else(|| "null".to_string());
                let label_js = js_str(label);
                let expr = format!(
                    r"(() => {{
                        {JS_DOM_HELPERS}
                        const scopeSel = {scope_js};
                        let root = document;
                        if (scopeSel !== null) {{
                            try {{
                                root = document.querySelector(scopeSel);
                            }} catch (e) {{
                                return {{ kind: 'scope_invalid', detail: String(e) }};
                            }}
                            if (!root) return {{ kind: 'scope_missing' }};
                        }}
                        return {{ kind: __archonFindByLabel(root, {label_js}) !== null ? 'found' : 'missing' }};
                    }})()"
                );
                let deadline = Instant::now() + timeout;
                loop {
                    let probe = self.evaluate_raw(&expr).await?;
                    match probe
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .unwrap_or("missing")
                    {
                        "found" => return Ok(()),
                        "scope_invalid" => {
                            let sc = scope.unwrap_or("");
                            let detail = probe.get("detail").and_then(|v| v.as_str());
                            return Err(self.selector_error(sc, true, detail, None, None).await);
                        }
                        "scope_missing" => {
                            if Instant::now() > deadline {
                                let sc = scope.unwrap_or("");
                                return Err(self
                                    .selector_error(sc, false, None, Some(timeout.as_secs()), None)
                                    .await);
                            }
                            sleep(Duration::from_millis(200)).await;
                        }
                        _ => {
                            if Instant::now() > deadline {
                                let elements =
                                    self.list_interactive_elements(15, None, scope).await.ok();
                                let el_list = match elements {
                                    Some(ref list) => serde_json::to_string_pretty(list)
                                        .unwrap_or_else(|_| "(unable to enumerate elements)".into()),
                                    None => {
                                        "(unable to enumerate elements — the page may be restricted)"
                                            .into()
                                    }
                                };
                                let scope_note =
                                    scope.map_or_default(|sc| format!(" within scope '{sc}'"));
                                bail!(
                                    "No visible element with label \"{label}\"{scope_note} found within {}s.\n\nAvailable interactive elements (first 15):\n{el_list}",
                                    timeout.as_secs()
                                );
                            }
                            sleep(Duration::from_millis(200)).await;
                        }
                    }
                }
            }
        }
    }

    pub async fn wait_for_selector(&self, sel: &str, timeout: Duration) -> Result<()> {
        // Tri-state probe: `found`, `missing` (valid selector, nothing yet — may
        // render late, so keep waiting), or `invalid` (the selector itself is not
        // parseable and can never match, so fail fast). Catching the throw in-page
        // lets us tell the two failure modes apart and attach a useful diagnostic
        // to both, instead of surfacing a raw CDP `SyntaxError`.
        let escaped = js_str(sel);
        let expr = format!(
            r"(() => {{
                try {{
                    return {{kind: document.querySelector({escaped}) !== null ? 'found' : 'missing'}};
                }} catch (e) {{
                    return {{kind: 'invalid', detail: String(e)}};
                }}
            }})()"
        );
        let deadline = Instant::now() + timeout;
        loop {
            let probe = self.evaluate_raw(&expr).await?;
            match probe
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("missing")
            {
                "found" => return Ok(()),
                "invalid" => {
                    let detail = probe.get("detail").and_then(|v| v.as_str());
                    return Err(self.selector_error(sel, true, detail, None, None).await);
                }
                // 'missing' (or unexpected) — the element may render late; wait.
                _ => {
                    if Instant::now() > deadline {
                        return Err(self
                            .selector_error(sel, false, None, Some(timeout.as_secs()), None)
                            .await);
                    }
                    sleep(Duration::from_millis(200)).await;
                }
            }
        }
    }

    /// Build a diagnostic `Error` for a failed selector lookup, appending a
    /// bounded, best-effort menu of visible interactive elements so the caller
    /// can self-correct. Enumeration failure never masks the real problem: the
    /// menu degrades to a note while the original message is preserved.
    async fn selector_error(
        &self,
        sel: &str,
        invalid: bool,
        detail: Option<&str>,
        waited_secs: Option<u64>,
        scope: Option<&str>,
    ) -> anyhow::Error {
        let elements = match self.list_interactive_elements(15, None, scope).await {
            Ok(list) => Some(list),
            Err(e) => {
                warn!("failed to enumerate elements for selector diagnostics: {e}");
                None
            }
        };
        anyhow::anyhow!(format_selector_error(
            sel,
            invalid,
            detail,
            waited_secs,
            elements.as_deref()
        ))
    }

    pub async fn read_target_text(
        &self,
        target: ElementTarget<'_>,
        timeout: Duration,
    ) -> Result<String> {
        self.wait_for_target(target, timeout).await?;
        let resolve = target.resolve_js_expr();
        let expr = format!(
            "(() => {{ {JS_DOM_HELPERS} const el = {resolve}; return el?.textContent ?? ''; }})()"
        );
        let val = self.evaluate_raw(&expr).await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    pub async fn read_selector_text(&self, sel: &str, timeout: Duration) -> Result<String> {
        self.read_target_text(
            ElementTarget::Selector {
                selector: sel,
                scope: None,
            },
            timeout,
        )
        .await
    }

    pub async fn read_page_text(&self) -> Result<String> {
        let val = self.evaluate_raw("document.body?.innerText ?? ''").await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    pub async fn read_selection(&self) -> Result<String> {
        let val = self
            .evaluate_raw("window.getSelection()?.toString() ?? ''")
            .await?;
        Ok(val.as_str().unwrap_or("").trim().to_string())
    }

    pub async fn get_outer_html(&self) -> Result<String> {
        let val = self
            .evaluate_raw("document.documentElement.outerHTML")
            .await?;
        val.as_str()
            .map(str::to_owned)
            .ok_or_else(|| anyhow::anyhow!("document outerHTML was not a string"))
    }

    async fn target_center_coords(
        &self,
        target: ElementTarget<'_>,
        action_verb: &str,
    ) -> Result<(f64, f64)> {
        let resolve = target.resolve_js_expr();
        let expr = format!(
            r"(() => {{
                {JS_DOM_HELPERS}
                const el = {resolve};
                if (!el) return null;
                el.scrollIntoView({{block:'center'}});
                const r = el.getBoundingClientRect();
                return {{x: r.x + r.width/2, y: r.y + r.height/2, w: r.width, h: r.height}};
            }})()"
        );
        let desc = target.display();
        let coords = self.evaluate_raw(&expr).await?;
        let x = coords
            .get("x")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                anyhow::anyhow!("Element {desc} is no longer available to {action_verb}")
            })?;
        let y = coords
            .get("y")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                anyhow::anyhow!("Element {desc} is no longer available to {action_verb}")
            })?;
        let w = coords
            .get("w")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let h = coords
            .get("h")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);

        let max_jitter = (f64::min(w, h) / 2.0 - 1.0).max(0.0);
        Ok((x + jitter_px(max_jitter), y + jitter_px(max_jitter)))
    }

    pub async fn hover_target(&self, target: ElementTarget<'_>, timeout: Duration) -> Result<()> {
        self.wait_for_target(target, timeout).await?;
        let (cx, cy) = self.target_center_coords(target, "hover").await?;

        self.send_cmd(
            "Input.dispatchMouseEvent",
            serde_json::json!({
                "type": "mouseMoved", "x": cx, "y": cy,
                "button": "none", "clickCount": 0
            }),
        )
        .await?;

        // Give hover-revealed menus/tooltips a moment to render.
        sleep(human_delay(120, 300)).await;
        Ok(())
    }

    pub async fn click_target(&self, target: ElementTarget<'_>, timeout: Duration) -> Result<()> {
        // Resolve the element first so an invalid selector or a missing one
        // surfaces the same self-correcting diagnostic as `type`/`read`.
        self.wait_for_target(target, timeout).await?;
        let (cx, cy) = self.target_center_coords(target, "click").await?;

        // Simulate cursor movement to the target before clicking.
        self.send_cmd(
            "Input.dispatchMouseEvent",
            serde_json::json!({
                "type": "mouseMoved", "x": cx, "y": cy,
                "button": "none", "clickCount": 0
            }),
        )
        .await?;

        // Brief pause between cursor arrival and press (human micro-hesitation).
        sleep(human_delay(30, 80)).await;

        self.send_cmd(
            "Input.dispatchMouseEvent",
            serde_json::json!({
                "type": "mousePressed", "x": cx, "y": cy,
                "button": "left", "clickCount": 1
            }),
        )
        .await?;

        // Randomized press duration (50-150 ms) instead of instant release.
        sleep(human_delay(50, 150)).await;

        self.send_cmd(
            "Input.dispatchMouseEvent",
            serde_json::json!({
                "type": "mouseReleased", "x": cx, "y": cy,
                "button": "left", "clickCount": 1
            }),
        )
        .await?;

        // Wait for any navigation triggered by the click to settle.
        // Give the browser a moment to start the transition, then poll
        // document.readyState until the new page is fully loaded.
        sleep(Duration::from_millis(150)).await;
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let state = self.evaluate_raw("document.readyState").await?;
            if state.as_str() == Some("complete") {
                return Ok(());
            }
            if Instant::now() > deadline {
                // Not necessarily an error — the click may not have
                // triggered a full navigation. Return Ok regardless.
                return Ok(());
            }
            sleep(Duration::from_millis(100)).await;
        }
    }

    pub async fn type_target(
        &self,
        target: ElementTarget<'_>,
        text: &str,
        clear: bool,
        timeout: Duration,
    ) -> Result<()> {
        self.wait_for_target(target, timeout).await?;
        let resolve = target.resolve_js_expr();

        // Focus the element.
        self.evaluate_raw(&format!(
            "(() => {{ {JS_DOM_HELPERS} const el = {resolve}; el?.focus(); }})()"
        ))
        .await?;

        // Clear if requested.
        if clear {
            self.evaluate_raw(&format!(
                r"(() => {{
                    {JS_DOM_HELPERS}
                    const el = {resolve};
                    if (el) {{ el.value = ''; el.dispatchEvent(new Event('input', {{bubbles:true}})); }}
                }})()"
            ))
            .await?;
        }

        // Insert text via CDP Input domain with human-like pacing.
        // Short text (≤200 chars): per-character with 30-120 ms gaps.
        // Long text (>200 chars): word-chunked with 80-200 ms gaps to
        // keep total time reasonable while still looking organic.
        if text.len() <= 200 {
            for ch in text.chars() {
                self.send_cmd(
                    "Input.insertText",
                    serde_json::json!({"text": ch.to_string()}),
                )
                .await?;
                sleep(human_delay(30, 120)).await;
            }
        } else {
            // Word-chunked: split on spaces, insert each word + trailing space.
            let words = text.split_inclusive(' ');
            for word in words {
                self.send_cmd("Input.insertText", serde_json::json!({"text": word}))
                    .await?;
                sleep(human_delay(80, 200)).await;
            }
        }
        Ok(())
    }

    /// Paste text into an input, textarea, or contenteditable element by
    /// setting the value directly (bypassing per-keystroke insertion), so
    /// large payloads are inserted instantaneously.
    ///
    /// Returns `true` when the target was a contenteditable element: rich
    /// editors track their own internal state and may ignore or revert the
    /// programmatic change, so the caller should temper the confirmation.
    pub async fn paste_target(
        &self,
        target: ElementTarget<'_>,
        text: &str,
        clear: bool,
        timeout: Duration,
    ) -> Result<bool> {
        self.wait_for_target(target, timeout).await?;
        let resolve = target.resolve_js_expr();
        let escaped_text = js_str(text);
        let clear_flag = if clear { "true" } else { "false" };

        let expr = format!(
            r"(() => {{
                {JS_DOM_HELPERS}
                const el = {resolve};
                if (!el) return false;
                el.focus();
                const text = {escaped_text};
                const clear = {clear_flag};

                if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {{
                    const proto = el instanceof HTMLTextAreaElement
                        ? window.HTMLTextAreaElement.prototype
                        : window.HTMLInputElement.prototype;
                    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
                    const next = clear ? text : (el.value + text);
                    if (setter) {{
                        setter.call(el, next);
                    }} else {{
                        el.value = next;
                    }}
                    el.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    el.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    return 'input';
                }}

                if (el.isContentEditable) {{
                    if (clear) {{
                        el.textContent = text;
                    }} else {{
                        const span = document.createElement('span');
                        span.textContent = text;
                        el.appendChild(span);
                    }}
                    el.dispatchEvent(new InputEvent('input', {{
                        bubbles: true,
                        inputType: 'insertText',
                        data: text,
                    }}));
                    return 'contenteditable';
                }}

                return false;
            }})()"
        );

        let desc = target.display();
        match self.evaluate_raw(&expr).await?.as_str() {
            Some("input") => Ok(false),
            Some("contenteditable") => Ok(true),
            _ => bail!("Element {desc} is not an input, textarea, or contenteditable element"),
        }
    }

    pub async fn remove_target(
        &self,
        target: ElementTarget<'_>,
        ancestors: u32,
        all: bool,
        timeout: Duration,
    ) -> Result<String> {
        self.wait_for_target(target, timeout).await?;

        let collect_expr = match target {
            ElementTarget::Selector { selector, scope } if all => {
                let sel_js = js_str(selector);
                let root_expr = match scope {
                    Some(sc) => format!("document.querySelector({})", js_str(sc)),
                    None => "document".to_string(),
                };
                format!(
                    "(() => {{ const r = {root_expr}; return r ? __archonQueryAllDeep(r, {sel_js}) : []; }})()"
                )
            }
            _ => {
                let resolve = target.resolve_js_expr();
                format!("(() => {{ const el = {resolve}; return el ? [el] : []; }})()")
            }
        };

        let expr = format!(
            r"(() => {{
                {JS_DOM_HELPERS}
                const matches = {collect_expr};
                if (!matches || matches.length === 0) {{
                    return {{ error: 'No matching elements found to remove.' }};
                }}
                const up = {ancestors};
                const targets = new Set();
                for (const m of matches) {{
                    let cur = m;
                    for (let i = 0; i < up; i++) {{
                        if (!cur.parentElement) {{
                            return {{ error: 'Cannot walk up ' + up + ' ancestor(s): reached root.' }};
                        }}
                        cur = cur.parentElement;
                    }}
                    if (cur === document.body || cur === document.documentElement) {{
                        return {{ error: 'Refusing to remove <' + cur.tagName.toLowerCase() + '> (ancestors=' + up + ' walked too far).' }};
                    }}
                    targets.add(cur);
                }}
                const removed = [];
                for (const el of targets) {{
                    const desc = '<' + el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + '>';
                    el.remove();
                    removed.push(desc);
                }}
                return {{ count: removed.length, removed: removed.slice(0, 10) }};
            }})()"
        );

        let val = self.evaluate_raw(&expr).await?;
        if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
            bail!("{err}");
        }
        let count = val
            .get("count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let removed: Vec<&str> = val
            .get("removed")
            .and_then(|v| v.as_array())
            .map_or_default(|arr| arr.iter().filter_map(|v| v.as_str()).collect());
        if count == 1 && !removed.is_empty() {
            Ok(format!("Removed {}.", removed[0]))
        } else {
            let suffix = if count as usize > removed.len() {
                format!(" (showing first {})", removed.len())
            } else {
                String::new()
            };
            Ok(format!(
                "Removed {count} element(s){suffix}: {}",
                removed.join(", ")
            ))
        }
    }

    pub async fn press_key(
        &self,
        key: &str,
        target: Option<ElementTarget<'_>>,
        timeout: Duration,
    ) -> Result<()> {
        if let Some(t) = target {
            self.wait_for_target(t, timeout).await?;
            let resolve = t.resolve_js_expr();
            self.evaluate_raw(&format!(
                "(() => {{ {JS_DOM_HELPERS} const el = {resolve}; el?.focus(); }})()"
            ))
            .await?;
        }

        let spec = key_event_spec(key);
        let down_type = if spec.text.is_some() {
            "keyDown"
        } else {
            "rawKeyDown"
        };
        let mut down_params = serde_json::json!({
            "type": down_type,
            "key": spec.key,
            "windowsVirtualKeyCode": spec.vk,
            "nativeVirtualKeyCode": spec.vk,
        });
        if !spec.code.is_empty() {
            down_params["code"] = serde_json::json!(spec.code);
        }
        if let Some(ref text) = spec.text {
            down_params["text"] = serde_json::json!(text);
        }
        self.send_cmd("Input.dispatchKeyEvent", down_params).await?;

        sleep(human_delay(40, 100)).await;

        let mut up_params = serde_json::json!({
            "type": "keyUp",
            "key": spec.key,
            "windowsVirtualKeyCode": spec.vk,
            "nativeVirtualKeyCode": spec.vk,
        });
        if !spec.code.is_empty() {
            up_params["code"] = serde_json::json!(spec.code);
        }
        self.send_cmd("Input.dispatchKeyEvent", up_params).await?;
        Ok(())
    }

    pub async fn evaluate(&self, script: &str) -> Result<serde_json::Value> {
        // `Runtime.evaluate` runs in the global scope where `return` is a
        // SyntaxError. If the script uses top-level `return`, wrap it in an IIFE.
        let expr = if has_return_statement(script) {
            format!("(() => {{ {script} }})()")
        } else {
            script.to_string()
        };
        self.evaluate_raw(&expr).await
    }

    pub async fn screenshot(&self, sel: Option<&str>, full_page: bool) -> Result<Vec<u8>> {
        let params = if let Some(s) = sel {
            let escaped = js_str(s);
            let box_expr = format!(
                r"(() => {{
                    const el = document.querySelector({escaped});
                    if (!el) return null;
                    el.scrollIntoView();
                    const r = el.getBoundingClientRect();
                    return {{x:r.x, y:r.y, width:r.width, height:r.height}};
                }})()"
            );
            let rect = self.evaluate_raw(&box_expr).await?;
            serde_json::json!({
                "format": "png",
                "clip": {
                    "x": rect.get("x").cloned().unwrap_or(serde_json::json!(0)),
                    "y": rect.get("y").cloned().unwrap_or(serde_json::json!(0)),
                    "width": rect.get("width").cloned().unwrap_or(serde_json::json!(1440)),
                    "height": rect.get("height").cloned().unwrap_or(serde_json::json!(900)),
                    "scale": 1
                }
            })
        } else if full_page {
            serde_json::json!({"format": "png", "captureBeyondViewport": true})
        } else {
            serde_json::json!({"format": "png"})
        };

        let result = self.send_cmd("Page.captureScreenshot", params).await?;
        let b64 = result
            .get("data")
            .and_then(|d| d.as_str())
            .context("CDP screenshot response had no 'data' field")?;
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .context("Failed to decode CDP screenshot base64")
    }

    pub async fn snapshot_ax_tree(&self) -> Result<String> {
        self.send_cmd("Accessibility.enable", serde_json::json!({}))
            .await?;

        let res = async {
            let frame_tree = self
                .send_cmd("Page.getFrameTree", serde_json::json!({}))
                .await?;
            let frame_id = frame_tree
                .pointer("/frameTree/frame/id")
                .and_then(|v| v.as_str());

            let params = match frame_id {
                Some(id) => serde_json::json!({ "frameId": id }),
                None => serde_json::json!({}),
            };
            self.send_cmd("Accessibility.getFullAXTree", params).await
        }
        .await;

        let _ = self
            .send_cmd("Accessibility.disable", serde_json::json!({}))
            .await;

        let tree = res?;
        let nodes = tree
            .get("nodes")
            .and_then(|v| v.as_array())
            .context("CDP Accessibility.getFullAXTree response had no 'nodes' array")?;

        Ok(format_ax_tree(nodes))
    }

    pub async fn current_url(&self) -> Result<String> {
        let val = self.evaluate_raw("location.href").await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    pub async fn title(&self) -> Result<String> {
        let val = self.evaluate_raw("document.title").await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    pub async fn is_alive(&self) -> bool {
        timeout(Duration::from_secs(2), self.evaluate_raw("'alive'"))
            .await
            .is_ok_and(|res| res.is_ok())
    }

    pub async fn close(&self) -> Result<()> {
        if let Some(job_id) = self.take_managed_job() {
            // Non-persistent mode: Archon owns this Chrome instance — stop it.
            match ProcessRegistry::global().kill(&job_id).await {
                Ok(msg) => debug!("Stopped managed CDP Chrome: {msg}"),
                Err(e) => debug!("Failed to stop managed CDP Chrome job {job_id}: {e}"),
            }
        } else {
            // Persistent or externally launched browser — never kill it.
            // Send a brief close handshake so Chrome cleans up this client
            // immediately, then drop the WebSocket.
            let _ = timeout(Duration::from_millis(500), async {
                let mut ws = self.ws.lock().await;
                let _ = ws.close(None).await;
            })
            .await;
            debug!("CDP session detached (Chrome left running)");
        }
        Ok(())
    }
}

/// Returns `true` if the script contains a *top-level* `return` statement.
///
/// A `return` only counts as top-level when it is **not** nested inside a
/// function body (a `function (...) { ... }`, `function { ... }`, or
/// `=> { ... }` body). This correctly ignores `return`s that belong to an
/// inner callback (for example
/// `[1,2,3].map(function (x) { return x * 2; })`), which would otherwise
/// suppress the required top-level `return` and make the whole expression
/// evaluate to `undefined` (serialised as `null`).
///
/// A `return` inside a *plain* block is still top-level, e.g.
/// `if (x) { return 1; }` or `{ return 'a'; }`.
///
/// String literals, template literals, and line/block comments are skipped,
/// so the substring "return" (e.g. inside a CSS selector such as
/// `.return-btn`) never triggers a false positive.
pub fn has_return_statement(script: &str) -> bool {
    let chars: Vec<char> = script.chars().collect();
    let n = chars.len();
    let is_ident = |ch: char| ch.is_ascii_alphanumeric() || ch == '_';

    let mut i = 0;
    let mut paren_depth: i32 = 0;
    let mut brace_stack: Vec<bool> = Vec::new(); // true = function body
    let mut fn_awaiting_paren = false; // saw `function`; a param-list `(` may follow
    let mut fn_param_depth: Option<i32> = None; // open depth of a function param list
    let mut next_brace_is_fn = false; // the next `{` opens a function body

    while i < n {
        let c = chars[i];

        // Line comment: skip to the end of the line.
        if c == '/' && i + 1 < n && chars[i + 1] == '/' {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // Block comment: skip to the closing `*/`.
        if c == '/' && i + 1 < n && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < n && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i += 2; // consume the closing `*/` (or run off the end)
            continue;
        }
        // String / template literal: skip to the matching (unescaped) quote.
        if c == '"' || c == '\'' || c == '`' {
            let quote = c;
            i += 1;
            while i < n && chars[i] != quote {
                if chars[i] == '\\' {
                    i += 1; // skip the escaped character
                }
                i += 1;
            }
            i += 1; // skip the closing quote (or run off the end)
            continue;
        }
        if c.is_whitespace() {
            i += 1;
            continue;
        }

        // `function` keyword (whole word).
        if c == 'f'
            && chars[i..]
                .iter()
                .collect::<String>()
                .starts_with("function")
            && chars.get(i + 8).is_none_or(|ch| !is_ident(*ch))
        {
            fn_awaiting_paren = true;
            next_brace_is_fn = true; // covers a paramless `function { ... }`
            i += 8;
            continue;
        }

        // Arrow `=>` (a `=` immediately followed by `>`).
        if c == '=' && i + 1 < n && chars[i + 1] == '>' {
            next_brace_is_fn = true;
            i += 2;
            continue;
        }

        match c {
            '(' => {
                paren_depth += 1;
                if fn_awaiting_paren {
                    fn_param_depth = Some(paren_depth);
                    fn_awaiting_paren = false;
                }
                i += 1;
            }
            ')' => {
                paren_depth -= 1;
                if matches!(fn_param_depth, Some(d) if paren_depth == d - 1) {
                    next_brace_is_fn = true;
                    fn_param_depth = None;
                }
                i += 1;
            }
            '{' => {
                brace_stack.push(next_brace_is_fn);
                next_brace_is_fn = false;
                fn_awaiting_paren = false;
                i += 1;
            }
            '}' => {
                brace_stack.pop();
                i += 1;
            }
            'r' if paren_depth == 0 => {
                let is_word = chars.get(i + 6).is_none_or(|ch| !is_ident(*ch));
                if chars[i..].iter().collect::<String>().starts_with("return") && is_word {
                    // A top-level `return` unless we are nested inside a
                    // function body (a callback), in which case it is not the
                    // top-level return the driver needs.
                    if !brace_stack.iter().any(|&b| b) {
                        return true;
                    }
                }
                i += 1;
            }
            _ => {
                // Any other token ends a pending `function`/`=>` body.
                fn_awaiting_paren = false;
                next_brace_is_fn = false;
                i += 1;
            }
        }
    }

    false
}

/// Pure formatting of a selector-failure diagnostic, given an already-fetched
/// interactive-element menu. Split out from the async `selector_error` helper so
/// the wording (invalid-vs-missing, menu presence) is unit-testable without a
/// live browser session. `elements` is `None` only when enumeration itself
/// failed (a page that genuinely has no interactive elements is an empty list).
pub fn format_selector_error(
    sel: &str,
    invalid: bool,
    detail: Option<&str>,
    waited_secs: Option<u64>,
    elements: Option<&[serde_json::Value]>,
) -> String {
    let el_list = match elements {
        Some(list) => serde_json::to_string_pretty(list)
            .unwrap_or_else(|_| "(unable to enumerate elements)".into()),
        None => "(unable to enumerate elements — the page may be restricted)".into(),
    };

    let head = if invalid {
        let d = detail.unwrap_or("unparseable selector");
        format!(
            "Invalid CSS selector '{sel}': {d}.\n\
             Tip: check selector syntax — e.g. attribute values with spaces must be quoted ([value=\"ok\"]).\n\n"
        )
    } else {
        let waited = waited_secs.map_or_default(|s| format!(" within {s}s"));
        format!("Element '{sel}' not found{waited}.\n\n")
    };

    format!("{head}Available interactive elements (first 15):\n{el_list}")
}
