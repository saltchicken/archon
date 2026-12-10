use schemars::JsonSchema;
use serde::Deserialize;
use std::path::PathBuf;

// ── Shared constants ────────────────────────────────────────────────────────

pub const DEFAULT_WAIT_SECS: u64 = 10;
/// How long to wait for a spawned CDP Chrome to become ready.
pub const CDP_START_TIMEOUT_SECS: u64 = 10;
/// Max number of rendered lines for `snapshot` accessibility-tree output.
pub const MAX_AX_TREE_LINES: usize = 500;
/// Max entries retained in the unified browser event ring buffer.
pub const MAX_EVENT_LOG: usize = 400;
/// Max entries retained in the captured console/exception ring buffer.
pub const MAX_CONSOLE_LOG: usize = 250;
/// Max entries retained in the completed/failed network ring buffer.
pub const MAX_NETWORK_LOG: usize = 300;
/// Default number of entries returned by `events`, `console`, and `network`.
pub const DEFAULT_EVENT_LIMIT: usize = 50;
/// Maximum number of entries returned by `events`, `console`, and `network`.
pub const MAX_EVENT_QUERY_LIMIT: usize = 200;
/// Default quiet-network window for `wait_idle`.
pub const DEFAULT_IDLE_MS: u64 = 500;
/// Capacity of the internal broadcast channel for live browser events.
pub const EVENT_BROADCAST_CAPACITY: usize = 256;
/// Default timeout for browser-level CDP commands sent through `BrowserEventHub`.
pub const HUB_CMD_TIMEOUT_SECS: u64 = 10;

// ── Public enums ────────────────────────────────────────────────────────────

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
    /// Generate a full `workspace_snapshot` (`action: "dump"`) in memory and paste it directly.
    WorkspaceSnapshot,
    /// Generate a tree-only `workspace_snapshot` (`action: "tree"`) in memory and paste it directly.
    WorkspaceSnapshotTree,
}

// ── Args struct ─────────────────────────────────────────────────────────────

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
        deserialize_with = "crate::tools::executor::utils::serde_helpers::opt_u32"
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
        deserialize_with = "crate::tools::executor::utils::serde_helpers::opt_u64"
    )]
    pub wait_secs: Option<u64>,
    /// Optional category/level filter for `events` (`target`, `focus`, `navigation`, `console`, `exception`, `network`, `dialog`, `download`), `console` (`error`, `warning`, `log`, `info`, `debug`, `exception`), or `network` (`failed`, `in_flight`, `xhr`, `fetch`, `document`).
    #[serde(default)]
    pub category: Option<String>,
    /// Maximum number of entries to return for `events`, `console`, or `network` (default: 50, max: 200).
    #[serde(
        default,
        deserialize_with = "crate::tools::executor::utils::serde_helpers::opt_usize"
    )]
    pub limit: Option<usize>,
    /// Sequence number cursor for `events` — only return events with `seq > since`.
    #[serde(
        default,
        deserialize_with = "crate::tools::executor::utils::serde_helpers::opt_u64"
    )]
    pub since: Option<u64>,
    /// When true (for `events`, `console`, or `network`), clear the corresponding captured buffer.
    #[serde(default)]
    pub reset: bool,
    /// Quiet-network duration in milliseconds for `wait_idle` (default: 500).
    #[serde(
        default,
        deserialize_with = "crate::tools::executor::utils::serde_helpers::opt_u64"
    )]
    pub idle_ms: Option<u64>,
    /// Sub-action for `dialog` (`status`, `accept`, `dismiss`, `auto_accept`, `auto_dismiss`, or `manual`).
    #[serde(default)]
    pub dialog_action: Option<DialogAction>,
}

// ── Tool struct ─────────────────────────────────────────────────────────────

pub struct Tool;

// ── Helpers ─────────────────────────────────────────────────────────────────

fn default_true() -> bool {
    true
}

pub(crate) fn extract_screenshot_path(output: &str) -> Option<PathBuf> {
    let first_line = output.lines().next()?.trim();
    let (_, path_str) = first_line.split_once(" bytes) to ")?;
    let trimmed = path_str.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}
