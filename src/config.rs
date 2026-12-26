mod memory;

pub use memory::{
    Memory, MemoryScope, archon_config_root, clean_memory_item, global_memory_path, load_memories,
    load_scoped_memory, load_scoped_memory_file, load_workspace_memory_db, reload_memories,
    save_memory_file, save_scoped_memory, save_workspace_memory_db,
};

use crate::provider::Provider;
use crate::skills::SkillDefinition;
use anyhow::{Context, Result, bail};
use figment::{
    Figment,
    providers::{Env, Format, Serialized, Toml},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
};

pub fn expand_tilde(path: &str) -> PathBuf {
    shellexpand::full(path)
        .unwrap_or_else(|_| shellexpand::tilde(path))
        .into_owned()
        .into()
}

pub fn format_tilde_path(path: &Path) -> String {
    if path.is_relative() {
        return path.to_string_lossy().into_owned();
    }
    if let Some(home) = dirs::home_dir()
        && let Ok(stripped) = path.strip_prefix(&home)
    {
        let s = stripped.to_string_lossy();
        return if s.is_empty() {
            "~".into()
        } else {
            format!("~/{s}")
        };
    }
    path.to_string_lossy().into_owned()
}

/// Loads `.env` from the current directory into process environment variables
/// without overwriting variables already set in the shell environment.
pub fn load_dotenv(path: impl AsRef<Path>) {
    let Ok(content) = fs::read_to_string(path) else {
        return;
    };
    for line in content.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line).trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        if k.is_empty() || std::env::var_os(k).is_some() {
            continue;
        }
        let unquoted = v
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(v);
        unsafe { std::env::set_var(k, unquoted) };
    }
}

/// The `.env` files Archon searches for API keys, in priority order.
///
/// Precedence (highest first): variables already present in the shell
/// environment always win; otherwise the current working directory's `.env`
/// is loaded before `~/.config/archon/.env`, so a project-local value shadows
/// the global one. See [`load_dotenv`], which never overwrites existing vars.
pub fn dotenv_search_locations() -> Vec<PathBuf> {
    let mut locs = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        locs.push(cwd.join(".env"));
    }
    locs.push(archon_config_root().join(".env"));
    locs
}

/// Human-readable list of the `.env` locations above, for use in error
/// messages so users know exactly where to place their API key.
pub fn dotenv_locations_hint() -> String {
    let locs = dotenv_search_locations();
    if locs.is_empty() {
        return "your .env file".to_string();
    }
    locs.iter()
        .map(|p| format!("`{}`", format_tilde_path(p)))
        .collect::<Vec<_>>()
        .join(" or ")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub app: AppSettings,
    pub ui: UiSettings,
    pub dotfiles: DotfilesSettings,
    #[serde(skip)]
    pub global_memory: Memory,
    #[serde(skip)]
    pub workspace_memory: Memory,
    pub browser: BrowserSettings,
    pub comfyui: ComfyUiSettings,
    pub knowledge: KnowledgeSettings,
    #[serde(skip)]
    pub knowledge_collections: Vec<crate::tools::knowledge::KnowledgeCollectionEntry>,
    /// Session-snapshotted pinned tool playbooks keyed by tool name for
    /// KV-cache-stable `<tool_playbooks>` system-prompt injection.
    #[serde(skip)]
    pub tool_playbooks: BTreeMap<String, Vec<crate::tools::knowledge::PinnedPlaybookDoc>>,
    /// Active model-aware byte budget cap for `<tool_playbooks>` prompt
    /// rendering (`None` falls back to `knowledge.max_pinned_brief_bytes`).
    #[serde(skip)]
    pub active_tool_playbook_budget: Option<usize>,
    pub process_runner: ProcessRunnerSettings,
    pub ipc: IpcSettings,
    pub ollama: EndpointSettings,
    pub gemini: EndpointSettings,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tool_groups: BTreeMap<String, Vec<String>>,
    pub models: Vec<ModelPreset>,
    #[serde(skip)]
    pub skills: Vec<SkillDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    #[serde(skip)]
    pub workspace_name: Option<String>,
    /// Active profile name (stem of the loaded profile file), if any.
    #[serde(skip)]
    pub profile_name: Option<String>,
    /// True when the model was forced via `--model` (CLI override).
    #[serde(skip)]
    pub cli_model_override: bool,
    /// True when `app.default_model` was set by a workspace config entry.
    #[serde(skip)]
    pub default_model_from_workspace: bool,
    /// Tools allowed via `--allowed-tools` (CLI), if any.
    #[serde(skip)]
    pub cli_allowed_tools: Option<Vec<String>>,
    /// True when a workspace config entry exists for the current directory.
    #[serde(skip)]
    pub has_workspace_config: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DotfilesSettings {
    pub allowed_dirs: Vec<String>,
    pub repo_url: String,
}

impl Default for DotfilesSettings {
    fn default() -> Self {
        Self {
            allowed_dirs: vec!["*".into()],
            repo_url: "saltchicken/dotfiles.git".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BrowserSettings {
    /// CDP port to connect to (or spawn Chrome on if none is listening).
    pub cdp_port: u16,
    /// Profile directory used when Archon has to spawn its own CDP Chrome
    /// instance (i.e. no Chrome with `--remote-debugging-port` is listening on
    /// `cdp_port` yet). A dedicated profile keeps it from clobbering your
    /// daily-driver Chrome session. Tilde is expanded.
    pub cdp_user_data_dir: String,
    /// When `true` (default), Chrome spawned by Archon is detached from the
    /// Archon process tree so it stays running after Archon exits and any
    /// Archon session can connect to it. Use `browser(action: "quit")` to shut
    /// down a persistent Chrome instance. When `false`, Chrome is owned by the
    /// launching Archon process and terminated on exit.
    pub persistent: bool,
}

impl Default for BrowserSettings {
    fn default() -> Self {
        Self {
            cdp_port: 9222,
            cdp_user_data_dir: "~/.config/chrome-cdp".into(),
            persistent: true,
        }
    }
}

pub const DEFAULT_COMFYUI_URL: &str = "http://localhost:8188";
pub const DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_COMFYUI_POLL_TIMEOUT_SECS: u64 = 180;
pub const DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS: u64 = 900;
pub const DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS: u64 = 600;
pub const DEFAULT_COMFYUI_POLL_INTERVAL_MS: u64 = 1000;
const MIN_COMFYUI_POLL_INTERVAL_MS: u64 = 50;

/// Settings for connecting `comfyui`, `image_gen`, `video_gen`, and `audio_gen`
/// to a local or remote ComfyUI instance.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ComfyUiSettings {
    /// Base URL of the ComfyUI server (e.g. `"http://192.168.1.50:8188"` or
    /// `"https://comfy.example.com/comfyui/"`). Blank falls back to
    /// [`DEFAULT_COMFYUI_URL`]. A per-call `server_url` argument takes
    /// precedence over this value.
    pub server_url: String,
    /// Optional Bearer token sent as `Authorization: Bearer <api_key>` on every
    /// ComfyUI HTTP request. When blank, falls back to the `COMFYUI_PASSWORD`
    /// or `COMFYUI_API_KEY` environment variable (including `.env`). Ignored
    /// when `headers` already specifies a non-blank `Authorization` header
    /// (case-insensitive).
    pub api_key: String,
    /// When `true`, allows `image_gen` and `video_gen` to connect to private,
    /// loopback, and reserved IP addresses (e.g. `127.0.0.1`, `192.168.x.x`,
    /// Tailscale `100.64.0.0/10`) for the configured ComfyUI origin without
    /// enabling `app.http_allow_private` globally for `curl` and `fetch_url`.
    /// Default is `false`.
    pub allow_private: bool,
    /// Per-request HTTP timeout in seconds for `/upload/image`, `/prompt`,
    /// `/history/{id}`, and `/view`. `0` falls back to
    /// [`DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS`]. Default is `30`.
    pub request_timeout_secs: u64,
    /// Default generation polling timeout in seconds when `timeout_secs` is
    /// omitted from an `image_gen` call. `0` falls back to
    /// [`DEFAULT_COMFYUI_POLL_TIMEOUT_SECS`]. Default is `180`.
    pub poll_timeout_secs: u64,
    /// Default generation polling timeout in seconds when `timeout_secs` is
    /// omitted from a `video_gen` call. `0` falls back to
    /// [`DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS`]. Default is `900`.
    pub video_poll_timeout_secs: u64,
    /// Default generation polling timeout in seconds when `timeout_secs` is
    /// omitted from an `audio_gen` call. `0` falls back to
    /// [`DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS`]. Default is `600`.
    pub audio_poll_timeout_secs: u64,
    /// Interval in milliseconds between `/history/{id}` poll requests. `0`
    /// falls back to [`DEFAULT_COMFYUI_POLL_INTERVAL_MS`]; non-zero values are
    /// clamped to at least 50 ms. Default is `1000`.
    pub poll_interval_ms: u64,
    /// Directory where generated images are saved. Blank (default) resolves to
    /// `$XDG_CACHE_HOME/archon/images` or `~/.cache/archon/images`. Supports
    /// `~/...` and `$VAR` expansion; relative paths are resolved against the
    /// active workspace root.
    pub output_dir: String,
    /// Directory where generated videos are saved. Blank (default) resolves to
    /// `$XDG_CACHE_HOME/archon/videos` or `~/.cache/archon/videos`. Supports
    /// `~/...` and `$VAR` expansion; relative paths are resolved against the
    /// active workspace root.
    pub video_output_dir: String,
    /// Directory where generated audio and transcribed `.abc` scores are saved.
    /// Blank (default) resolves to `$XDG_CACHE_HOME/archon/audio` or
    /// `~/.cache/archon/audio`. Supports `~/...` and `$VAR` expansion; relative
    /// paths are resolved against the active workspace root.
    pub audio_output_dir: String,
    /// Optional default MiniMax H3 Full-Reference (`ref2va`) UNET filename for
    /// `video_gen ref2vid` (e.g. `"minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors"`).
    /// When blank (default), `video_gen ref2vid` auto-discovers a `*ref2va*`
    /// UNET from ComfyUI's live `/object_info/UNETLoader` endpoint (overridable
    /// per call via `unet_name=`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ref_unet_name: String,
    /// Default model preset for `image_gen` (`txt2img` / `img2img`) when the
    /// caller omits `preset=` (e.g. `"krea2"` or `"moss_image"`). Blank
    /// (default) falls back to `"krea2"`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub image_preset: String,
    /// When non-empty, `video_gen list_models` only shows model entries whose
    /// name starts with one of these prefixes (e.g. `["minimax_h3/"]`).
    /// Empty (default) shows all models reported by ComfyUI.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub video_model_prefixes: Vec<String>,
    /// Optional extra HTTP headers sent on every ComfyUI request (e.g. reverse
    /// proxy headers such as `CF-Access-Client-Id`, `X-API-Key`, or a custom
    /// `Authorization` scheme). Blank header values are ignored. Kept last so
    /// TOML serialization emits all scalar keys before the `[comfyui.headers]`
    /// subtable.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
}

impl std::fmt::Debug for ComfyUiSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_api_key = if !self.api_key.trim().is_empty() {
            "[REDACTED]"
        } else {
            ""
        };
        let redacted_headers: BTreeMap<&str, &str> = self
            .headers
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("ComfyUiSettings")
            .field("server_url", &self.server_url)
            .field("api_key", &redacted_api_key)
            .field("allow_private", &self.allow_private)
            .field("request_timeout_secs", &self.request_timeout_secs)
            .field("poll_timeout_secs", &self.poll_timeout_secs)
            .field("video_poll_timeout_secs", &self.video_poll_timeout_secs)
            .field("audio_poll_timeout_secs", &self.audio_poll_timeout_secs)
            .field("poll_interval_ms", &self.poll_interval_ms)
            .field("output_dir", &self.output_dir)
            .field("video_output_dir", &self.video_output_dir)
            .field("audio_output_dir", &self.audio_output_dir)
            .field("ref_unet_name", &self.ref_unet_name)
            .field("image_preset", &self.image_preset)
            .field("video_model_prefixes", &self.video_model_prefixes)
            .field("headers", &redacted_headers)
            .finish()
    }
}

/// Returns `true` when `a` and `b` share the same scheme, host
/// (case-insensitive), and effective port.
pub(crate) fn same_origin_url(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.scheme().eq_ignore_ascii_case(b.scheme())
        && a.host_str()
            .zip(b.host_str())
            .is_some_and(|(ha, hb)| ha.eq_ignore_ascii_case(hb))
        && a.port_or_known_default() == b.port_or_known_default()
}

/// Returns `true` when two URL strings parse cleanly and share the same origin.
fn comfyui_urls_same_origin(a: &str, b: &str) -> bool {
    let (Ok(ua), Ok(ub)) = (reqwest::Url::parse(a.trim()), reqwest::Url::parse(b.trim())) else {
        return false;
    };
    same_origin_url(&ua, &ub)
}

/// Extracts `comfyui.server_url` / `api_key` / `headers` presence from a raw
/// config layer table so cross-origin overrides can drop inherited credentials.
struct ComfyUiLayerMeta {
    has_server_url: bool,
    has_api_key: bool,
    header_keys: BTreeSet<String>,
}

impl ComfyUiLayerMeta {
    fn from_root_table(root: &toml::Table) -> Option<Self> {
        let comfy = root.get("comfyui").and_then(toml::Value::as_table)?;
        let header_keys = comfy
            .get("headers")
            .and_then(toml::Value::as_table)
            .map(|t| t.keys().cloned().collect())
            .unwrap_or_default();
        Some(Self {
            has_server_url: comfy.contains_key("server_url"),
            has_api_key: comfy.contains_key("api_key"),
            header_keys,
        })
    }
}

impl Default for ComfyUiSettings {
    fn default() -> Self {
        Self {
            server_url: DEFAULT_COMFYUI_URL.into(),
            api_key: String::new(),
            headers: BTreeMap::new(),
            allow_private: false,
            request_timeout_secs: DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS,
            poll_timeout_secs: DEFAULT_COMFYUI_POLL_TIMEOUT_SECS,
            video_poll_timeout_secs: DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS,
            audio_poll_timeout_secs: DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS,
            poll_interval_ms: DEFAULT_COMFYUI_POLL_INTERVAL_MS,
            output_dir: String::new(),
            video_output_dir: String::new(),
            audio_output_dir: String::new(),
            ref_unet_name: String::new(),
            image_preset: String::new(),
            video_model_prefixes: Vec::new(),
        }
    }
}

impl ComfyUiSettings {
    /// Returns the trimmed server URL, falling back to [`DEFAULT_COMFYUI_URL`]
    /// when blank.
    pub fn resolved_server_url(&self) -> &str {
        let trimmed = self.server_url.trim();
        if trimmed.is_empty() {
            DEFAULT_COMFYUI_URL
        } else {
            trimmed
        }
    }

    /// Returns the trimmed `api_key` if non-empty, otherwise falls back to the
    /// `COMFYUI_PASSWORD` or `COMFYUI_API_KEY` environment variable (loaded
    /// from shell env or `.env`).
    pub fn resolve_api_key(&self) -> Option<String> {
        self.resolve_api_key_with(|k| std::env::var(k).ok())
    }

    fn resolve_api_key_with(&self, get_env: impl Fn(&str) -> Option<String>) -> Option<String> {
        [
            Some(self.api_key.clone()),
            get_env("COMFYUI_PASSWORD"),
            get_env("COMFYUI_API_KEY"),
        ]
        .into_iter()
        .flatten()
        .map(|k| k.trim().to_string())
        .find(|k| !k.is_empty())
    }

    /// Effective per-request HTTP timeout in seconds (`0` falls back to default).
    pub fn resolved_request_timeout_secs(&self) -> u64 {
        if self.request_timeout_secs == 0 {
            DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS
        } else {
            self.request_timeout_secs
        }
    }

    /// Effective generation poll timeout in seconds (`0` falls back to default).
    pub fn resolved_poll_timeout_secs(&self) -> u64 {
        if self.poll_timeout_secs == 0 {
            DEFAULT_COMFYUI_POLL_TIMEOUT_SECS
        } else {
            self.poll_timeout_secs
        }
    }

    /// Effective video generation poll timeout in seconds (`0` falls back to default).
    pub fn resolved_video_poll_timeout_secs(&self) -> u64 {
        if self.video_poll_timeout_secs == 0 {
            DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS
        } else {
            self.video_poll_timeout_secs
        }
    }

    /// Effective audio generation poll timeout in seconds (`0` falls back to default).
    pub fn resolved_audio_poll_timeout_secs(&self) -> u64 {
        if self.audio_poll_timeout_secs == 0 {
            DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS
        } else {
            self.audio_poll_timeout_secs
        }
    }

    /// Effective poll interval in milliseconds (`0` falls back to default;
    /// non-zero values are clamped to at least `50` ms).
    pub fn resolved_poll_interval_ms(&self) -> u64 {
        if self.poll_interval_ms == 0 {
            DEFAULT_COMFYUI_POLL_INTERVAL_MS
        } else {
            self.poll_interval_ms.max(MIN_COMFYUI_POLL_INTERVAL_MS)
        }
    }
}

pub const DEFAULT_KNOWLEDGE_DB_PATH: &str = "~/.local/share/archon/knowledge.db";

/// Per-tool working knowledge configuration declared under
/// `[knowledge.tools.<tool_name>]`.
///
/// Tool working knowledge is opt-in per tool: only tools declared in
/// `KnowledgeSettings::tools` with `enabled = true` participate in load/use
/// briefs, error/argument lookups, and recovery/use lesson nudges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolKnowledgeConfig {
    /// Whether working knowledge is enabled for this tool. Defaults to `true`
    /// when a `[knowledge.tools.<tool>]` table is present so declaring a table
    /// opts the tool in, and setting `enabled = false` (e.g. in a workspace
    /// override) disables it cleanly.
    pub enabled: bool,
    /// Knowledge collections bound to this tool. When empty, defaults to
    /// `[<tool_name>]`.
    pub collections: Vec<String>,
    /// Target collection suggested when recording new lessons for this tool.
    /// Defaults to the first resolved collection when omitted or blank.
    pub write_collection: Option<String>,
    /// Surface a compact working-knowledge brief in `load_tools` output when
    /// this deferred tool is newly activated for a session. Default: `true`.
    pub brief_on_load: bool,
    /// Surface a working-knowledge brief on the first model invocation
    /// of this tool in a session if it has not already been surfaced via
    /// `<tool_playbooks>` or `brief_on_load` (e.g. tools enabled mid-session).
    /// Default: `true`.
    pub brief_on_use: bool,
    /// Inline full `pinned` playbook bodies directly inside `<tool_playbooks>`
    /// and load/use briefs (degrading cleanly to a Markdown heading outline
    /// with a `knowledge(action: "get")` pointer when exceeding the model-aware
    /// byte budget) instead of listing titles only. Default: `true`.
    pub inline_pinned: bool,
    /// Run a high-precision FTS5 lookup against bound collections when this
    /// tool fails and attach strong matches to the error output. Default: `true`.
    pub lookup_on_error: bool,
    /// Run a high-precision FTS5 lookup against bound collections using
    /// distinctive tokens from the tool's arguments on non-error calls,
    /// deduplicated per source ID across the session. Default: `false`.
    pub lookup_on_use: bool,
    /// Append a one-line reminder to record a reusable lesson when this tool
    /// succeeds after failing earlier in the same session. Default: `true`.
    pub nudge_on_recovery: bool,
    /// Append a one-line general learning reminder once per session after this
    /// tool succeeds `nudge_on_use_after` times (beyond error recovery).
    /// Default: `false`.
    pub nudge_on_use: bool,
    /// Number of successful uses in a session before `nudge_on_use` fires
    /// (`1` = first successful use; `2+` = iterative/repeated use). Values of
    /// `0` are clamped to `1`. Default: `1`.
    pub nudge_on_use_after: u32,
}

impl Default for ToolKnowledgeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            collections: Vec::new(),
            write_collection: None,
            brief_on_load: true,
            brief_on_use: true,
            inline_pinned: true,
            lookup_on_error: true,
            lookup_on_use: false,
            nudge_on_recovery: true,
            nudge_on_use: false,
            nudge_on_use_after: 1,
        }
    }
}

impl ToolKnowledgeConfig {
    /// Returns the effective `nudge_on_use_after` threshold (clamped to `>= 1`).
    #[must_use]
    pub const fn effective_nudge_on_use_after(&self) -> u32 {
        if self.nudge_on_use_after == 0 {
            1
        } else {
            self.nudge_on_use_after
        }
    }
    /// Resolves this entry's ordered, deduplicated collections, falling back to
    /// `[tool_name]` when `collections` is empty or blank.
    #[must_use]
    pub fn resolved_collections(&self, tool_name: &str) -> Vec<String> {
        let mut out = Vec::new();
        for col in &self.collections {
            let trimmed = col.trim();
            if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
        if out.is_empty() {
            out.push(tool_name.trim().to_string());
        }
        out
    }

    /// Resolves this entry's target lesson collection, preferring an explicit
    /// non-blank `write_collection` and falling back to the first resolved
    /// collection.
    #[must_use]
    pub fn resolved_write_collection(&self, tool_name: &str) -> String {
        if let Some(col) = self
            .write_collection
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return col.to_string();
        }
        self.resolved_collections(tool_name)
            .into_iter()
            .next()
            .unwrap_or_else(|| tool_name.trim().to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KnowledgeSettings {
    pub db_path: String,
    pub chunk_chars: usize,
    pub chunk_overlap: usize,
    /// When `true` (default), inject a compact `<knowledge>` catalog of indexed
    /// collection names into the system prompt whenever the `knowledge` tool is
    /// available for the turn.
    pub prompt_collections: bool,
    /// Master switch for per-tool working knowledge hooks (`brief_on_load`,
    /// `brief_on_use`, `inline_pinned`, `lookup_on_error`, `lookup_on_use`,
    /// `nudge_on_recovery`, `nudge_on_use`, and catalog tool tags).
    /// Individual tools remain opt-in via `[knowledge.tools.<name>]`.
    /// Default: `true`.
    pub tool_knowledge: bool,
    /// Maximum combined byte budget for pinned playbooks inlined into
    /// `<tool_playbooks>` or a `load_tools` / first-use brief. Dynamically
    /// scaled down to at most `max_tool_output_size / 2` on smaller-context
    /// models. Default: `32768` (32 KiB).
    pub max_pinned_brief_bytes: usize,
    /// Opt-in per-tool working knowledge bindings keyed by tool name
    /// (e.g. `[knowledge.tools.image_gen]`).
    pub tools: BTreeMap<String, ToolKnowledgeConfig>,
}

impl Default for KnowledgeSettings {
    fn default() -> Self {
        Self {
            db_path: DEFAULT_KNOWLEDGE_DB_PATH.into(),
            chunk_chars: 1500,
            chunk_overlap: 200,
            prompt_collections: true,
            tool_knowledge: true,
            max_pinned_brief_bytes: crate::tools::knowledge::DEFAULT_MAX_PINNED_BRIEF_BYTES,
            tools: BTreeMap::new(),
        }
    }
}

impl KnowledgeSettings {
    /// Resolves the configured SQLite database path (falling back to
    /// [`DEFAULT_KNOWLEDGE_DB_PATH`] when blank) with tilde and environment
    /// variable expansion.
    pub fn resolved_db_path(&self) -> PathBuf {
        let raw = self.db_path.trim();
        let effective = if raw.is_empty() {
            DEFAULT_KNOWLEDGE_DB_PATH
        } else {
            raw
        };
        expand_tilde(effective)
    }

    /// Returns the configured [`ToolKnowledgeConfig`] entry for `tool_name`
    /// regardless of the master `tool_knowledge` switch or `entry.enabled`
    /// flag, or `None` if unconfigured or a meta/knowledge tool.
    #[must_use]
    pub fn configured_tool_entry(&self, tool_name: &str) -> Option<&ToolKnowledgeConfig> {
        let trimmed = tool_name.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case(
                <crate::tools::knowledge::Tool as crate::tools::ToolMeta>::NAME,
            )
            || trimmed.eq_ignore_ascii_case(crate::tools::LOAD_TOOLS_NAME)
        {
            return None;
        }
        self.tools.get(trimmed).or_else(|| {
            self.tools
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(trimmed))
                .map(|(_, v)| v)
        })
    }

    /// Returns the active per-tool working knowledge configuration for
    /// `tool_name`, or `None` if tool knowledge is globally disabled, the tool
    /// is not opted in / explicitly disabled, or the tool is a meta/knowledge
    /// tool (`knowledge`, `load_tools`) that must not self-bind.
    #[must_use]
    pub fn tool_config(&self, tool_name: &str) -> Option<&ToolKnowledgeConfig> {
        if !self.tool_knowledge {
            return None;
        }
        let cfg = self.configured_tool_entry(tool_name)?;
        cfg.enabled.then_some(cfg)
    }

    /// Resolves the ordered, deduplicated list of knowledge collections bound
    /// to `tool_name`. Returns an empty `Vec` if working knowledge is inactive
    /// for `tool_name`; falls back to `[tool_name]` when `collections` is empty
    /// or contains only blank entries.
    #[must_use]
    pub fn resolved_tool_collections(&self, tool_name: &str) -> Vec<String> {
        let Some(cfg) = self.tool_config(tool_name) else {
            return Vec::new();
        };
        cfg.resolved_collections(tool_name)
    }

    /// Resolves the target collection suggested when recording new lessons for
    /// `tool_name`, preferring an explicit non-blank `write_collection` and
    /// falling back to the first resolved collection.
    #[must_use]
    pub fn resolved_tool_write_collection(&self, tool_name: &str) -> Option<String> {
        let cfg = self.tool_config(tool_name)?;
        Some(cfg.resolved_write_collection(tool_name))
    }

    /// Returns the sorted list of canonical active tool names whose bound
    /// collections include `collection`.
    #[must_use]
    pub fn tools_bound_to_collection(&self, collection: &str) -> Vec<String> {
        if !self.tool_knowledge {
            return Vec::new();
        }
        let target = collection.trim();
        if target.is_empty() {
            return Vec::new();
        }
        let mut bound = Vec::new();
        for &tool_name in crate::tools::ALL_TOOL_NAMES {
            if self
                .resolved_tool_collections(tool_name)
                .iter()
                .any(|c| c == target)
            {
                bound.push(tool_name.to_string());
            }
        }
        bound.sort();
        bound
    }
}

/// Settings for the opt-in `process_runner` tool.
///
/// `process_runner` is disabled by default (not in `AppSettings::default().enabled_tools`).
/// When explicitly enabled, these settings constrain which executables may be run
/// and bound execution/readiness timeouts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcessRunnerSettings {
    /// Optional allowlist of permitted executables. Bare names (e.g. `"cargo"`,
    /// `"python3"`) match against the executable's filename; entries containing
    /// a path separator (e.g. `"./target/debug/app"`) match against the command
    /// path. `"*"` matches any command. Empty means any command not matched by
    /// `denied_commands` is allowed (still subject to user approval).
    pub allowed_commands: Vec<String>,
    /// Optional denylist of blocked executables (e.g. `["sh", "bash", "fish", "zsh"]`).
    /// Takes precedence over `allowed_commands`. Bare names match against the
    /// executable's filename (and canonicalized target filename when a path is given).
    pub denied_commands: Vec<String>,
    /// Default timeout in seconds for foreground `run` calls when `timeout_secs`
    /// is omitted. Default is `60`.
    pub default_timeout_secs: u64,
    /// Hard upper bound in seconds for foreground `run` timeouts and `spawn`
    /// port-readiness waits. Default is `300`.
    pub max_timeout_secs: u64,
}

impl Default for ProcessRunnerSettings {
    fn default() -> Self {
        Self {
            allowed_commands: Vec::new(),
            denied_commands: Vec::new(),
            default_timeout_secs: 60,
            max_timeout_secs: 300,
        }
    }
}

/// Settings for the loopback IPC listener that accepts injected text (e.g.
/// from a voice-to-text bridge or `archon send`). Opt-in: disabled by default.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IpcSettings {
    /// When `true`, the TUI binds a loopback TCP listener and accepts injected
    /// text from local clients. Default is `false`.
    pub enabled: bool,
    /// Loopback host to bind/connect on. Default is `127.0.0.1`.
    pub host: String,
    /// Port for the IPC listener. Default is `47810`.
    pub port: u16,
}

impl Default for IpcSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            host: crate::ipc::DEFAULT_HOST.to_string(),
            port: crate::ipc::DEFAULT_PORT,
        }
    }
}

/// Settings for the `subagent` tool: an isolated agent loop that runs in a
/// fresh context window with a restricted (read-only by default) toolset and
/// returns only its final summary to the parent conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SubAgentSettings {
    /// When `false`, the `subagent` tool is disabled. Default is `true`.
    pub enabled: bool,
    /// Optional default model for subagent runs (e.g. a faster/cheaper model
    /// for research sweeps). When `None` or empty, inherits the active session
    /// model (or configured startup model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Maximum number of model turns per subagent run before a final report
    /// is forced without further tool calls. Default is `8`.
    pub max_turns: u32,
    /// Tool allowlist ceiling for subagents (read-only by default). Supports
    /// bare tool names, `tool:action` rules (e.g. `"knowledge:query"`,
    /// `"git:status"`), and `@group` entries. Per-call `tools` arguments can
    /// only narrow this ceiling, never widen it. `subagent`, `ask_user`, and
    /// `"*"` are always excluded.
    pub allowed_tools: Vec<String>,
}

impl Default for SubAgentSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            model: None,
            max_turns: 8,
            allowed_tools: [
                "search",
                "read_file",
                "repo_map",
                "fetch_url",
                "knowledge:query",
                "knowledge:list",
                "git:status",
                "git:diff",
                "git:log",
                "git:show",
                "git:blame",
                "git:branch",
            ]
            .map(String::from)
            .into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub default_model: String,
    pub max_msg_lines: usize,
    pub history_dir: String,
    pub skills_dir: String,
    /// Optional default compaction-guide skill name used by `/compact` when no
    /// explicit `@name` is given (e.g. `compact_skill = "compact"`).
    pub compact_skill: Option<String>,
    /// When `true`, automatically compact conversation history before sending a
    /// model turn whose estimated pre-flight context usage meets or exceeds
    /// `auto_compact_threshold * num_ctx`. Default is `true`.
    pub auto_compact: bool,
    /// Fraction of `num_ctx` at which pre-flight auto-compaction triggers
    /// (clamped to `0.10..=0.98`). Default is `0.75`.
    pub auto_compact_threshold: f64,
    /// Minimum number of model turns between automatic compactions to avoid
    /// thrashing. Default is `5`.
    pub auto_compact_cooldown_turns: u32,
    /// When `true` (default), the most recent tool results are preserved
    /// verbatim during auto-compaction instead of being summarized away.
    /// This keeps large imported context (file contents, search results,
    /// command output) intact so the model can still reference exact data.
    pub compact_preserve_tool_results: bool,
    /// How many of the most recent `tool`-role messages to preserve verbatim
    /// during auto-compaction. Older tool results are summarized into the
    /// checkpoint instead. Default is `3`.
    pub compact_recent_tool_keep: usize,
    /// When `true` (default), a structured state-anchor block is generated
    /// after compaction capturing the active task, key files, decisions made,
    /// and pending work. This gives the model its "working memory" back
    /// after the conversation history is compressed.
    pub compact_state_anchor: bool,
    /// When `true` (default), a snapshot of the full conversation is saved as
    /// a separate session before compaction replaces the context. This allows
    /// reviewing the pre-compaction history later via `/sessions`.
    pub auto_compact_snapshot: bool,
    #[serde(alias = "include_hidden")]
    pub allow_hidden: bool,
    /// When `true` (default), anchor file scans at the nearest `.git` ancestor
    /// and honor `.gitignore` rules during workspace traversal.
    pub git_root: bool,
    /// Additional glob patterns excluded from file reads, edits, searches, and
    /// `repo_map` scans (prefix with `!` to allow a specific hidden/excluded path,
    /// e.g. `!.gitignore`).
    pub exclude: Vec<String>,
    /// Maximum file size in bytes read by `search`, `repo_map`, `dotfiles`, and
    /// `github_repo`. Default is `1_048_576` (1 MiB).
    pub max_size: u64,
    /// Maximum number of files visited during directory scans (`search`,
    /// `repo_map`, `dotfiles`, `github_repo`). Default is `10_000`.
    pub max_files: usize,
    pub enabled_tools: Vec<String>,
    /// Tools whose full JSON schemas are eagerly included on every turn.
    /// Other tools in `enabled_tools` are exposed via `<deferred_tools>` and
    /// activated on demand with `load_tools`. Supports `@group` entries and `"*"`.
    pub core_tools: Vec<String>,
    /// Maximum number of active tool schemas (core + dynamically loaded) per
    /// session before oldest dynamically loaded tools are evicted FIFO. Set to
    /// `0` to disable eviction. Default is `16`.
    pub max_loaded_tools: usize,
    pub auto_approve: Vec<String>,
    /// When `true`, every tool call is auto-approved without a prompt (the
    /// interactive `ask_user` tool still prompts). This is the persistent
    /// equivalent of the CLI `-y`/`--auto-approve` flag and applies to both the
    /// TUI and headless/CLI modes. Default is `false`.
    pub auto_approve_all: bool,
    /// When `true`, the `curl` and `fetch_url` tools may access private,
    /// loopback, and otherwise reserved IP addresses (e.g. `127.0.0.1`,
    /// `10.x.x.x`, `192.168.x.x`). Default is `false` (SSRF protection on).
    pub http_allow_private: bool,
    /// Extra directories (absolute, or relative to CWD) that `read_file` and
    /// `search` are additionally allowed to read, beyond the workspace root.
    /// Entries that do not resolve to an existing directory are ignored, but
    /// listed in rejection messages (e.g. `~/.cargo/registry/src` does not
    /// exist until the first dependency fetch). Default is empty.
    ///
    /// Example: `read_roots = ["~/.cargo/registry/src"]`
    pub read_roots: Vec<String>,

    /// Fine-grained CIDR ranges to allow (e.g. `["192.168.1.0/24", "10.0.0.0/8"]`).
    /// When non-empty, only IPs within these ranges are permitted;
    /// `http_allow_private` is ignored.
    pub http_allowed_cidrs: Vec<String>,
    /// When `true`, automatically continue into the next model turn when a
    /// response finishes with no tool calls while active session plan tasks remain.
    /// Default is `true`.
    #[serde(alias = "task_autoloop")]
    pub plan_autoloop: bool,
    /// Maximum number of consecutive auto-plan-loop turns before the loop stops.
    /// Default is `25`.
    #[serde(alias = "task_autoloop_max_turns")]
    pub plan_autoloop_max_turns: usize,
    /// Default cap on loop cycles for a workflow step with a failing gate
    /// (overridable per-workflow via `max_iterations`). Default is `5`.
    pub workflow_max_iterations: usize,
    /// When `true`, the system-prompt plan injection shows ALL queued tasks
    /// instead of only the current one. Default is `false` (current task only).
    #[serde(default)]
    pub plan_show_all: bool,
    /// When `true` (default), the `<memory>` block includes a "Current date" line.
    /// Set to `false` to omit the date from the system prompt.
    pub memory_include_date: bool,
    /// Optional default model for the `image_analyze` tool (must be
    /// vision-capable, e.g. `"gemini-2.0-flash"` or a local Ollama VLM).
    /// When `None` or empty, falls back to the active session model, then
    /// `default_model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_model: Option<String>,
    /// Settings for the `subagent` tool (isolated agent loop).
    #[serde(default)]
    pub subagents: SubAgentSettings,
}

/// Settings for inline TUI video contact-sheet (frame grid) previews.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoPreviewSettings {
    /// Enable inline video frame-grid previews in the TUI. Default is `true`.
    pub enabled: bool,
    /// Number of columns in the contact-sheet grid (clamped to `1..=6`). Default is `3`.
    pub cols: u8,
    /// Number of rows in the contact-sheet grid (clamped to `1..=6`, and capped so
    /// `cols * rows <= 16`). Default is `2`.
    pub rows: u8,
    /// Maximum video file size in MiB eligible for preview generation (clamped to
    /// `1..=4096`). Default is `512`.
    pub max_file_mb: u64,
    /// Maximum width in pixels of each individual tile frame (clamped to
    /// `64..=1024`). Default is `360`.
    pub tile_max_width: u32,
    /// Maximum seconds allowed for probing/extracting frames from a single video
    /// (clamped to `1..=60`). Default is `10`.
    pub timeout_secs: u64,
}

impl Default for VideoPreviewSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            cols: 3,
            rows: 2,
            max_file_mb: 512,
            tile_max_width: 360,
            timeout_secs: 10,
        }
    }
}

impl VideoPreviewSettings {
    /// Hard cap on total frames extracted per contact sheet so thumbnails stay
    /// legible inside the terminal viewport and extraction remains fast.
    pub const MAX_GRID_FRAMES: u32 = 16;

    /// Clamped `(cols, rows)` guaranteed to satisfy `1 <= cols <= 6`,
    /// `1 <= rows <= 6`, and `cols * rows <= MAX_GRID_FRAMES`.
    pub fn effective_grid(&self) -> (u32, u32) {
        let cols = u32::from(self.cols).clamp(1, 6);
        let max_rows = (Self::MAX_GRID_FRAMES / cols).clamp(1, 6);
        let rows = u32::from(self.rows).clamp(1, max_rows);
        (cols, rows)
    }

    pub fn effective_max_file_bytes(&self) -> u64 {
        self.max_file_mb.clamp(1, 4096).saturating_mul(1024 * 1024)
    }

    pub fn effective_tile_max_width(&self) -> u32 {
        self.tile_max_width.clamp(64, 1024)
    }

    pub fn effective_timeout_secs(&self) -> u64 {
        self.timeout_secs.clamp(1, 60)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiSettings {
    pub chat_padding_left: u16,
    pub chat_padding_right: u16,
    pub fork_icon_hover_only: bool,
    pub video_preview: VideoPreviewSettings,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EndpointSettings {
    pub api_key: String,
    pub base_url: String,
    pub chat_timeout: u64,
    pub status_timeout: u64,
}

impl EndpointSettings {
    pub fn resolve_api_key(&self) -> Option<String> {
        [
            Some(self.api_key.clone()),
            std::env::var("GEMINI_API_KEY").ok(),
            std::env::var("GOOGLE_API_KEY").ok(),
        ]
        .into_iter()
        .flatten()
        .map(|k| k.trim().to_string())
        .find(|k| !k.is_empty())
    }
}

/// Controls a thinking-capable model's reasoning output via Ollama's top-level
/// `think` field on `/api/chat`. `true`/`false` toggle thinking on/off; a string
/// selects a model-defined level (e.g. `"low"`, `"medium"`, `"high"`). Omit the
/// field to use the model's default. Ignored by non-Ollama providers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ThinkValue {
    /// `true` = request thinking, `false` = request no thinking.
    Bool(bool),
    /// A model-defined level, e.g. `"low"`, `"medium"`, `"high"`.
    Level(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPreset {
    pub name: String,
    pub context: u32,
    pub max_tool_output_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// The actual model ID sent to the provider API. Defaults to `name` if unset.
    /// Useful for aliasing, e.g. `name = "qwen3.8:27b-local", api_model = "qwen3.8:27b"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_batch: Option<u32>,
    /// Ollama-only: controls the model's thinking output (top-level `think` field).
    /// `true`/`false` for on/off, or a level string (e.g. `"high"`). Omitted = model
    /// default. Ignored by non-Ollama providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<ThinkValue>,
    /// Cost per 1M input tokens in USD (e.g. `0.30` for a cheap API model).
    /// `None` = local/free model (e.g. Ollama) — no cost is tracked or displayed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_million_input: Option<f64>,
    /// Cost per 1M output tokens in USD (e.g. `2.50`). Must be paired with
    /// [`Self::cost_per_million_input`] for a cost to be computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_million_output: Option<f64>,
    /// Explicit provider override. When set, takes precedence over the
    /// string-prefix heuristic in `Provider::from_model` (e.g. a role alias
    /// like `"fast"` can target Gemini instead of defaulting to Ollama).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<crate::provider::Provider>,
}

impl ModelPreset {
    /// Computes the estimated USD cost of consuming `input_tokens` and
    /// `output_tokens` under this preset's pricing. Returns `None` when either
    /// price is unset (local/free model) so callers can omit the cost display.
    pub fn cost_usd(&self, input_tokens: u64, output_tokens: u64) -> Option<f64> {
        let (per_in, per_out) = (self.cost_per_million_input?, self.cost_per_million_output?);
        Some(
            (input_tokens as f64 / 1_000_000.0) * per_in
                + (output_tokens as f64 / 1_000_000.0) * per_out,
        )
    }
}

impl AppSettings {
    /// Returns `auto_compact_threshold` clamped to `[0.10, 0.98]`, falling back
    /// to `0.75` if non-finite.
    pub fn effective_auto_compact_threshold(&self) -> f64 {
        if self.auto_compact_threshold.is_finite() {
            self.auto_compact_threshold.clamp(0.10, 0.98)
        } else {
            0.75
        }
    }
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            default_model: "qwen3.8:27b".into(),
            max_msg_lines: 25,
            history_dir: "~/.local/share/archon/sessions".into(),
            skills_dir: "~/.config/archon/skills".into(),
            compact_skill: None,
            auto_compact: true,
            auto_compact_threshold: 0.75,
            auto_compact_cooldown_turns: 5,
            compact_preserve_tool_results: true,
            compact_recent_tool_keep: 3,
            compact_state_anchor: true,
            auto_compact_snapshot: true,
            allow_hidden: false,
            git_root: true,
            exclude: [
                "target/**",
                "node_modules/**",
                "Cargo.lock",
                ".luarocks/**",
                "lua_modules/**",
                "!.gitignore",
            ]
            .map(String::from)
            .into(),
            max_size: 1_048_576,
            max_files: 10_000,
            enabled_tools: crate::tools::ALL_TOOL_NAMES
                .iter()
                .filter(|&&t| !crate::tools::OPT_IN_TOOLS.contains(&t))
                .map(|&s| String::from(s))
                .collect(),
            core_tools: [
                "ask_user",
                "read_file",
                "edit_file",
                "create_file",
                "search",
                "repo_map",
                "plan",
                "knowledge",
            ]
            .map(String::from)
            .into(),
            max_loaded_tools: 16,
            auto_approve: [
                "load_tools",
                "read_file",
                "search",
                "repo_map",
                "github_repo:list",
                "github_repo:read",
                "github_repo:search",
                "knowledge:query",
                "knowledge:list",
                "knowledge:add",
                "fs:list",
                "git:status",
                "git:diff",
                "git:log",
                "git:show",
                "git:blame",
                "git:branch",
                "cargo:check",
                "cargo:clippy",
                "cargo:test",
                "cargo:fmt_check",
                "cargo:metadata",
                "cargo:build",
                "comfyui:history",
                "comfyui:queue",
                "comfyui:models",
                "comfyui:system_stats",
                "lua:lint",
                "lua:fmt_check",
                "lua:test",
                "lua:rocks_list",
                "system:*",
                "process_monitor:list",
                "process_monitor:output",
                "process_monitor:poll",
                "dotfiles:list",
                "dotfiles:read",
                "dotfiles:search",
                "dotfiles:validate",
                "dotfiles:status",
                "dotfiles:diff",
                "memory:list",
                "memory:read",
                "notify",
                "session:list",
                "session:search",
                "session:read",
                "session:stats",
                "skill:list",
                "skill:read",
                "skill:check",
                "sqlite:tables",
                "sqlite:schema",
                "sqlite:query",
                "plan:*",
                "todo:*",
                "review_verdict",
                "subagent",
            ]
            .map(String::from)
            .into(),
            auto_approve_all: false,
            http_allow_private: false,
            read_roots: Vec::new(),
            http_allowed_cidrs: Vec::new(),
            plan_autoloop: true,
            plan_autoloop_max_turns: 25,
            workflow_max_iterations: 5,
            plan_show_all: false,
            memory_include_date: true,
            vision_model: None,
            subagents: SubAgentSettings::default(),
        }
    }
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            chat_padding_left: 2,
            chat_padding_right: 2,
            fork_icon_hover_only: true,
            video_preview: VideoPreviewSettings::default(),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            app: AppSettings::default(),
            ui: UiSettings::default(),
            dotfiles: DotfilesSettings::default(),
            global_memory: Memory::default(),
            workspace_memory: Memory::empty(),
            browser: BrowserSettings::default(),
            comfyui: ComfyUiSettings::default(),
            knowledge: KnowledgeSettings::default(),
            knowledge_collections: Vec::new(),
            tool_playbooks: BTreeMap::new(),
            active_tool_playbook_budget: None,
            process_runner: ProcessRunnerSettings::default(),
            ipc: IpcSettings::default(),
            ollama: EndpointSettings {
                api_key: String::new(),
                base_url: "http://localhost:11434".into(),
                chat_timeout: 180,
                status_timeout: 2,
            },
            gemini: EndpointSettings {
                api_key: String::new(),
                base_url: "https://generativelanguage.googleapis.com/v1beta".into(),
                chat_timeout: 600,
                status_timeout: 5,
            },
            tool_groups: BTreeMap::new(),
            models: vec![
                ModelPreset {
                    name: "qwen3.8:27b".into(),
                    context: 32768,
                    max_tool_output_size: 131_072,
                    base_url: None,
                    api_model: None,
                    num_predict: None,
                    temperature: None,
                    repeat_penalty: None,
                    num_batch: None,
                    think: None,
                    cost_per_million_input: None,
                    cost_per_million_output: None,
                    provider: None,
                },
                ModelPreset {
                    name: "gemini-4-hydrogen".into(),
                    context: 1_048_576,
                    max_tool_output_size: 524_288,
                    base_url: None,
                    api_model: None,
                    num_predict: None,
                    temperature: None,
                    repeat_penalty: None,
                    num_batch: None,
                    think: None,
                    cost_per_million_input: None,
                    cost_per_million_output: None,
                    provider: None,
                },
            ],
            skills: Vec::new(),
            workspace: None,
            workspace_name: None,
            profile_name: None,
            cli_model_override: false,
            default_model_from_workspace: false,
            cli_allowed_tools: None,
            has_workspace_config: false,
        }
    }
}

const DEFAULT_WORKSPACES_TOML: &str = concat!(
    "# Archon per-project workspace configuration\n",
    "# Declare project-specific overrides to ~/.config/archon/config.toml here.\n",
    "# Directories without a matching entry use the global config.toml defaults.\n",
    "#\n",
    "# Example:\n",
    "# [my-project]\n",
    "# workspace = \"~/Projects/my-project\"\n",
    "#\n",
    "# [my-project.app]\n",
    "# allow_hidden = false\n",
    "# enabled_tools = [\"read_file\", \"edit_file\", \"create_file\", \"search\", \"repo_map\", \"plan\"]\n",
    "# exclude = [\"target/**\", \"Cargo.lock\", \"!.gitignore\"]\n",
);

pub fn workspaces_config_path() -> PathBuf {
    archon_config_root().join("workspaces.toml")
}

/// Directory holding named profile config files (`~/.config/archon/profiles/`).
pub fn profiles_dir() -> PathBuf {
    archon_config_root().join("profiles")
}

/// Validates a profile name: non-empty ASCII identifier (`letters`, `digits`,
/// `-`, `_`), preventing path traversal and mismatched filenames.
pub fn validate_profile_name(name: &str) -> Result<()> {
    let t = name.trim();
    if t.is_empty() {
        bail!("Profile name cannot be empty.");
    }
    if !t
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        bail!(
            "Invalid profile name '{name}': use a simple identifier (letters, digits, '-', '_')."
        );
    }
    Ok(())
}

/// Returns the config file path for a named profile under
/// `~/.config/archon/profiles/` (e.g. `--profile work` -> `profiles/work.toml`).
pub fn profile_config_path(name: &str) -> Result<PathBuf> {
    validate_profile_name(name)?;
    Ok(profiles_dir().join(format!("{}.toml", name.trim())))
}

/// Lists available profile names (valid `.toml` files in `dir`), sorted.
/// Ignores directories, non-`.toml` files, and filenames that are not valid
/// profile identifiers. Returns an empty list when the directory does not
/// exist or cannot be read.
pub fn list_profiles_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .filter_map(|e| {
            let s = e.file_name().to_string_lossy().into_owned();
            s.strip_suffix(".toml")
                .filter(|stem| *stem == stem.trim() && validate_profile_name(stem).is_ok())
                .map(str::to_string)
        })
        .collect();
    names.sort();
    names
}

/// Lists available profile names from the default profiles directory, sorted.
pub fn list_profiles() -> Vec<String> {
    list_profiles_in(&profiles_dir())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfiguredWorkspace {
    pub name: Option<String>,
    pub path: PathBuf,
}

fn strip_matching_quotes(s: &str) -> &str {
    s.strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .or_else(|| {
            s.strip_prefix('\'')
                .and_then(|inner| inner.strip_suffix('\''))
        })
        .unwrap_or(s)
}

/// Lists all workspaces declared in the given `workspaces.toml` file,
/// sorted with named entries first (case-insensitively by name) followed by
/// path-keyed entries. Returns an empty list if the file does not exist.
pub fn list_configured_workspaces_from(workspaces_path: &Path) -> Result<Vec<ConfiguredWorkspace>> {
    let raw = match fs::read_to_string(workspaces_path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(e).with_context(|| format!("Failed to read {}", workspaces_path.display()));
        }
    };
    let entries = parse_workspaces_toml(&raw)?;
    let mut workspaces: Vec<ConfiguredWorkspace> = entries
        .into_iter()
        .map(|e| ConfiguredWorkspace {
            name: e.name,
            path: e.path,
        })
        .collect();
    workspaces.sort_by(|a, b| {
        a.name
            .is_none()
            .cmp(&b.name.is_none())
            .then_with(|| {
                a.name
                    .as_deref()
                    .map(str::to_ascii_lowercase)
                    .cmp(&b.name.as_deref().map(str::to_ascii_lowercase))
            })
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(workspaces)
}

/// Lists all workspaces declared in `~/.config/archon/workspaces.toml`.
pub fn list_configured_workspaces() -> Result<Vec<ConfiguredWorkspace>> {
    list_configured_workspaces_from(&workspaces_config_path())
}

/// Resolves a workspace target (named entry in `workspaces_path` or a
/// filesystem path with tilde expansion / relative resolution against
/// `current_workspace`) into a canonicalized existing directory.
pub fn resolve_workspace_target_from(
    workspaces_path: &Path,
    target: &str,
    current_workspace: &Path,
) -> Result<PathBuf> {
    let trimmed = strip_matching_quotes(target.trim()).trim();
    if trimmed.is_empty() {
        bail!("Workspace target cannot be empty.");
    }

    let mut parse_err: Option<anyhow::Error> = None;
    match list_configured_workspaces_from(workspaces_path) {
        Ok(entries) => {
            let matched = entries
                .iter()
                .find(|e| e.name.as_deref() == Some(trimmed))
                .or_else(|| {
                    entries.iter().find(|e| {
                        e.name
                            .as_deref()
                            .is_some_and(|n| n.eq_ignore_ascii_case(trimmed))
                    })
                });
            if let Some(entry) = matched {
                let canon = dunce::canonicalize(&entry.path).with_context(|| {
                    format!(
                        "Configured workspace '{trimmed}' does not exist: '{}'",
                        entry.path.display()
                    )
                })?;
                if !canon.is_dir() {
                    bail!(
                        "Configured workspace '{trimmed}' is not a directory: '{}'",
                        canon.display()
                    );
                }
                return Ok(canon);
            }
        }
        Err(e) => {
            parse_err = Some(e);
        }
    }

    let expanded = expand_tilde(trimmed);
    let candidate = if expanded.is_absolute() {
        expanded
    } else {
        current_workspace.join(expanded)
    };

    let canon = dunce::canonicalize(&candidate).with_context(|| {
        if let Some(err) = parse_err {
            format!(
                "Workspace directory does not exist: '{trimmed}' (also failed to read {}: {err})",
                workspaces_path.display()
            )
        } else {
            format!("Workspace directory does not exist: '{trimmed}'")
        }
    })?;
    if !canon.is_dir() {
        bail!("Workspace path is not a directory: '{}'", canon.display());
    }
    Ok(canon)
}

/// Resolves a workspace name or path against `~/.config/archon/workspaces.toml`
/// and `current_workspace`.
pub fn resolve_workspace_target(target: &str, current_workspace: &Path) -> Result<PathBuf> {
    resolve_workspace_target_from(&workspaces_config_path(), target, current_workspace)
}

#[derive(Debug, Clone)]
struct WorkspaceEntry {
    name: Option<String>,
    path: PathBuf,
    table: toml::Table,
}

fn looks_like_path(s: &str) -> bool {
    let t = s.trim();
    t.starts_with('/')
        || t.starts_with('~')
        || t.starts_with("./")
        || t.starts_with("../")
        || t == "."
}

fn canonicalize_workspace_path(raw: &str) -> PathBuf {
    let expanded = expand_tilde(raw.trim());
    dunce::canonicalize(&expanded).unwrap_or(expanded)
}

fn build_workspace_entry(key_name: Option<&str>, mut tbl: toml::Table) -> Result<WorkspaceEntry> {
    let explicit_name = tbl
        .remove("name")
        .and_then(|v| v.as_str().map(|s| s.trim().to_string()))
        .filter(|s| !s.is_empty());

    let raw_ws = tbl
        .get("workspace")
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            tbl.remove("path")
                .and_then(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            key_name
                .filter(|k| looks_like_path(k))
                .map(|k| k.trim().to_string())
        })
        .with_context(|| match key_name {
            Some(k) => {
                format!(
                    "Workspace entry '[{k}]' in workspaces.toml is missing `workspace = \"...\"`"
                )
            }
            None => "A `[[workspaces]]` entry in workspaces.toml is missing `workspace = \"...\"`"
                .to_string(),
        })?;

    tbl.insert("workspace".to_string(), toml::Value::String(raw_ws.clone()));

    let name = explicit_name.or_else(|| {
        key_name
            .map(str::trim)
            .filter(|k| !k.is_empty() && !looks_like_path(k))
            .map(String::from)
    });

    Ok(WorkspaceEntry {
        name,
        path: canonicalize_workspace_path(&raw_ws),
        table: tbl,
    })
}

fn parse_workspaces_toml(raw: &str) -> Result<Vec<WorkspaceEntry>> {
    let root: toml::Table = toml::from_str(raw).context("Failed to parse workspaces.toml")?;
    let mut entries = Vec::new();

    for (key, val) in root {
        if key == "workspaces" {
            match val {
                toml::Value::Array(arr) => {
                    for item in arr {
                        let toml::Value::Table(tbl) = item else {
                            bail!("Each `[[workspaces]]` item in workspaces.toml must be a table");
                        };
                        entries.push(build_workspace_entry(None, tbl)?);
                    }
                }
                toml::Value::Table(tbl) => {
                    if tbl.get("workspace").and_then(toml::Value::as_str).is_some()
                        || tbl.get("path").and_then(toml::Value::as_str).is_some()
                    {
                        entries.push(build_workspace_entry(Some(&key), tbl)?);
                    } else {
                        for (sub_key, sub_val) in tbl {
                            let toml::Value::Table(sub_tbl) = sub_val else {
                                bail!(
                                    "Entry 'workspaces.{sub_key}' in workspaces.toml must be a table"
                                );
                            };
                            entries.push(build_workspace_entry(Some(&sub_key), sub_tbl)?);
                        }
                    }
                }
                _ => {
                    bail!(
                        "`workspaces` in workspaces.toml must be an array of tables (`[[workspaces]]`) or a table of project configs"
                    );
                }
            }
        } else {
            let toml::Value::Table(tbl) = val else {
                bail!("Top-level entry '{key}' in workspaces.toml must be a table (e.g. [{key}])");
            };
            entries.push(build_workspace_entry(Some(&key), tbl)?);
        }
    }

    Ok(entries)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceEnsureOutcome {
    Configured,
    Declined,
    NoInteractiveTerminal,
}

fn format_toml_key(key: &str) -> String {
    if !key.is_empty()
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        key.to_string()
    } else {
        toml::Value::String(key.to_string()).to_string()
    }
}

fn next_workspace_entry_key(canon: &Path, raw_toml: &str, entries: &[WorkspaceEntry]) -> String {
    let root_keys: BTreeSet<String> = toml::from_str::<toml::Table>(raw_toml)
        .map_or_default(|t| t.into_iter().map(|(k, _)| k).collect());

    let is_available = |candidate: &str| {
        !candidate.is_empty()
            && candidate != "workspaces"
            && !looks_like_path(candidate)
            && !root_keys.contains(candidate)
            && !entries.iter().any(|e| e.name.as_deref() == Some(candidate))
    };

    let base = canon
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("workspace");
    let parent = canon
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut candidates = Vec::new();
    candidates.push(base.to_string());
    if let Some(p) = parent {
        candidates.push(format!("{p}-{base}"));
    }
    for idx in 2..1000 {
        candidates.push(format!("{base}-{idx}"));
    }

    for candidate in candidates {
        if is_available(&candidate) {
            return candidate;
        }
    }

    format!(
        "workspace-{}",
        canon.to_string_lossy().bytes().fold(0u64, |acc, b| acc
            .wrapping_mul(31)
            .wrapping_add(u64::from(b)))
    )
}

fn ensure_workspaces_file_exists(workspaces_path: &Path) -> Result<()> {
    if !workspaces_path.exists() {
        if let Some(parent) = workspaces_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory {}", parent.display()))?;
        }
        fs::write(workspaces_path, DEFAULT_WORKSPACES_TOML).with_context(|| {
            format!(
                "Failed to write default workspaces config to {}",
                workspaces_path.display()
            )
        })?;
    }
    Ok(())
}

/// Generates a unique key, formats the TOML entry, appends it to the file, and writes it.
/// Returns the generated key name.
fn append_workspace_entry(
    workspaces_path: &Path,
    canon: &Path,
    raw: &str,
    entries: &[WorkspaceEntry],
) -> Result<String> {
    use std::fmt::Write as _;
    let key = next_workspace_entry_key(canon, raw, entries);
    let header_key = format_toml_key(&key);
    let ws_value = toml::Value::String(canon.to_string_lossy().into_owned()).to_string();

    let mut updated = raw.to_string();
    if !updated.is_empty() {
        if !updated.ends_with('\n') {
            updated.push_str("\n\n");
        } else if !updated.ends_with("\n\n") {
            updated.push('\n');
        }
    }
    let _ = writeln!(updated, "[{header_key}]");
    let _ = writeln!(updated, "workspace = {ws_value}");

    fs::write(workspaces_path, updated).with_context(|| {
        format!(
            "Failed to write workspace entry to {}",
            workspaces_path.display()
        )
    })?;

    Ok(key)
}

pub fn ensure_workspace_config_with_io<R: BufRead, W: Write>(
    workspaces_path: &Path,
    workspace: &Path,
    reader: Option<&mut R>,
    writer: &mut W,
) -> Result<WorkspaceEnsureOutcome> {
    let canon = dunce::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    ensure_workspaces_file_exists(workspaces_path)?;

    let raw = fs::read_to_string(workspaces_path)
        .with_context(|| format!("Failed to read {}", workspaces_path.display()))?;
    let entries = parse_workspaces_toml(&raw).with_context(|| {
        format!(
            "Cannot verify workspace configuration in {} due to a parse error",
            workspaces_path.display()
        )
    })?;

    if entries.iter().any(|e| e.path == canon) {
        return Ok(WorkspaceEnsureOutcome::Configured);
    }

    let Some(reader) = reader else {
        writeln!(
            writer,
            "No Archon workspace configuration found for '{}' in {}.",
            canon.display(),
            workspaces_path.display()
        )?;
        writeln!(
            writer,
            "No interactive terminal is available to confirm adding a workspace entry."
        )?;
        return Ok(WorkspaceEnsureOutcome::NoInteractiveTerminal);
    };

    writeln!(
        writer,
        "No Archon workspace configuration found for '{}'.",
        canon.display()
    )?;
    writeln!(writer, "Config file: {}", workspaces_path.display())?;
    write!(
        writer,
        "Would you like to add a default workspace entry here? [y/N]: "
    )?;
    writer.flush()?;

    let mut input = String::new();
    reader.read_line(&mut input)?;
    let answer = input.trim().to_ascii_lowercase();
    if answer != "y" && answer != "yes" {
        return Ok(WorkspaceEnsureOutcome::Declined);
    }

    let key = append_workspace_entry(workspaces_path, &canon, &raw, &entries)?;

    writeln!(
        writer,
        "Added workspace '{}' to {}.",
        key,
        workspaces_path.display()
    )?;

    Ok(WorkspaceEnsureOutcome::Configured)
}

pub fn ensure_workspace_config(
    workspaces_path: &Path,
    workspace: &Path,
) -> Result<WorkspaceEnsureOutcome> {
    let mut stderr = io::stderr();
    if io::stdin().is_terminal() {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        ensure_workspace_config_with_io(workspaces_path, workspace, Some(&mut lock), &mut stderr)
    } else if let Ok(tty) = fs::File::open("/dev/tty") {
        let mut reader = io::BufReader::new(tty);
        ensure_workspace_config_with_io(workspaces_path, workspace, Some(&mut reader), &mut stderr)
    } else {
        ensure_workspace_config_with_io::<io::BufReader<fs::File>, _>(
            workspaces_path,
            workspace,
            None,
            &mut stderr,
        )
    }
}

/// Checks whether `workspace` is already registered in `workspaces_path`.
/// If not, appends a default entry and returns the generated key name.
/// Returns `Ok(None)` if the workspace was already configured.
pub fn register_workspace_if_missing(
    workspaces_path: &Path,
    workspace: &Path,
) -> Result<Option<String>> {
    let canon = dunce::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    ensure_workspaces_file_exists(workspaces_path)?;

    let raw = fs::read_to_string(workspaces_path)
        .with_context(|| format!("Failed to read {}", workspaces_path.display()))?;
    let entries = parse_workspaces_toml(&raw).with_context(|| {
        format!(
            "Cannot verify workspace configuration in {} due to a parse error",
            workspaces_path.display()
        )
    })?;

    if entries.iter().any(|e| e.path == canon) {
        return Ok(None);
    }

    let key = append_workspace_entry(workspaces_path, &canon, &raw, &entries)?;

    Ok(Some(key))
}

/// Returns true if `tool_name` is present in `list`, honoring `"*"` and `@group` entries.
pub fn tool_list_contains(
    list: &[String],
    tool_name: &str,
    custom_groups: &BTreeMap<String, Vec<String>>,
) -> bool {
    list.iter().map(|s| s.trim()).any(|t| {
        if t == "*" || t == tool_name {
            return true;
        }
        if let Some(group_key) = t.strip_prefix('@') {
            return crate::tools::resolve_tool_group(group_key, custom_groups)
                .is_some_and(|members| members.iter().any(|m| m == tool_name));
        }
        false
    })
}

impl Config {
    pub fn set_cli_model_override(&mut self) {
        self.cli_model_override = true;
    }

    /// Validates `--allowed-tools` entries against built-in tools and both
    /// built-in and custom `[tool_groups]`.
    pub fn validate_allowed_tools(&self, allowed: &[String]) -> Result<()> {
        if let Err(unknown) = crate::tools::expand_tool_spec_checked(allowed, &self.tool_groups) {
            bail!(
                "Unknown tool/group(s) in --allowed-tools: {}. {}",
                unknown.join(", "),
                crate::tools::format_valid_tools_and_groups(&self.tool_groups)
            );
        }
        Ok(())
    }

    /// Returns `@group` entries in `enabled_tools` or `core_tools` that do not
    /// resolve against the current `[tool_groups]` definitions.
    ///
    /// An empty result means all group references are valid (or no groups are used).
    pub fn unresolved_group_refs(&self) -> Vec<String> {
        let mut unknown = Vec::new();
        for list in [&self.app.enabled_tools, &self.app.core_tools] {
            if let Err(entries) = crate::tools::expand_tool_spec_checked(list, &self.tool_groups) {
                for e in entries {
                    if e.starts_with('@') && !unknown.iter().any(|u| u == &e) {
                        unknown.push(e);
                    }
                }
            }
        }
        unknown
    }

    /// Returns tool keys under `[knowledge.tools.*]` that do not match any
    /// registered built-in tool (or attempt to self-bind `knowledge` / `load_tools`).
    #[must_use]
    pub fn unresolved_knowledge_tools(&self) -> Vec<String> {
        let mut unknown = Vec::new();
        for key in self.knowledge.tools.keys() {
            let trimmed = key.trim();
            let is_meta = trimmed.eq_ignore_ascii_case(
                <crate::tools::knowledge::Tool as crate::tools::ToolMeta>::NAME,
            ) || trimmed.eq_ignore_ascii_case(crate::tools::LOAD_TOOLS_NAME);
            let is_known = crate::tools::ALL_TOOL_NAMES
                .iter()
                .any(|&name| name.eq_ignore_ascii_case(trimmed));
            if trimmed.is_empty() || is_meta || !is_known {
                unknown.push(key.clone());
            }
        }
        unknown
    }

    pub fn restrict_enabled_tools(&mut self, allowed: &[String]) {
        self.cli_allowed_tools = Some(
            allowed
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        );
        let allow_all = allowed.iter().map(|s| s.trim()).any(|t| t == "*");
        if allow_all {
            return;
        }
        let expanded_allowed = crate::tools::expand_tool_list(allowed, &self.tool_groups);
        let expanded_enabled =
            crate::tools::expand_tool_list(&self.app.enabled_tools, &self.tool_groups);
        let had_wildcard = expanded_enabled.iter().any(|t| t == "*");
        if had_wildcard {
            self.app.enabled_tools = expanded_allowed;
        } else {
            self.app.enabled_tools = expanded_enabled
                .into_iter()
                .filter(|tool| expanded_allowed.iter().any(|a| a == tool))
                .collect();
        }
    }

    pub fn scoped_memory(&self, scope: MemoryScope) -> &Memory {
        match scope {
            MemoryScope::Global => &self.global_memory,
            MemoryScope::Workspace => &self.workspace_memory,
        }
    }

    pub fn set_scoped_memory(&mut self, scope: MemoryScope, memory: Memory) {
        match scope {
            MemoryScope::Global => self.global_memory = memory,
            MemoryScope::Workspace => self.workspace_memory = memory,
        }
    }

    pub fn effective_memory(&self) -> Memory {
        let mut combined_items = Vec::new();
        if self.global_memory.enabled {
            combined_items.extend(self.global_memory.items.iter().cloned());
        }
        if self.workspace_memory.enabled {
            combined_items.extend(self.workspace_memory.items.iter().cloned());
        }
        let enabled = self.global_memory.enabled
            || (self.workspace_memory.enabled && self.workspace_memory.count() > 0);
        Memory::new(combined_items, enabled)
    }

    pub fn workspace_key(&self) -> String {
        self.workspace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(expand_tilde)
            .or_else(|| std::env::current_dir().ok())
            .map_or_default(|p| {
                dunce::canonicalize(&p)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .into_owned()
            })
    }

    pub fn reload_knowledge_collections(&mut self) {
        let ws_key = self.workspace_key();
        if self.knowledge.prompt_collections {
            self.knowledge_collections =
                crate::tools::knowledge::load_collection_catalog(&self.knowledge, &ws_key);
        } else {
            self.knowledge_collections.clear();
        }
        self.tool_playbooks =
            crate::tools::knowledge::load_tool_playbooks_snapshot(&self.knowledge, &ws_key);
    }

    pub fn find_model(&self, model: &str) -> Option<&ModelPreset> {
        self.models.iter().find(|m| m.name == model)
    }

    pub fn ollama_base_url(&self, model: &str) -> &str {
        self.find_model(model)
            .and_then(|m| m.base_url.as_deref())
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .unwrap_or(&self.ollama.base_url)
    }

    /// Returns the effective model ID to send to the provider API.
    /// Uses `api_model` from the preset if set, otherwise falls back to `model`.
    pub fn effective_api_model(&self, model: &str) -> String {
        self.find_model(model)
            .and_then(|m| m.api_model.as_deref())
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .unwrap_or(model)
            .to_string()
    }

    pub fn startup_model(&self) -> String {
        let def = self.app.default_model.trim();
        if !def.is_empty() {
            return def.to_string();
        }
        self.models
            .first()
            .map_or_else(|| "qwen3.8:27b".into(), |m| m.name.clone())
    }

    pub fn context_for_model(&self, model: &str) -> u32 {
        self.find_model(model)
            .map_or_else(|| Provider::from_model(model).fallback_ctx(), |m| m.context)
            .max(512)
    }

    pub fn max_tool_output_for_model(&self, model: &str) -> usize {
        self.find_model(model)
            .map_or_else(
                || Provider::from_model(model).fallback_max_tool_output(),
                |m| m.max_tool_output_size,
            )
            .max(1024)
    }

    /// Resolves the [`Provider`] for `model`, preferring an explicit
    /// `provider` field on the matching preset over the string-prefix
    /// heuristic in `Provider::from_model`. This lets role aliases (e.g.
    /// `"fast"`) target any provider regardless of their name.
    pub fn provider_for(&self, model: &str) -> Provider {
        self.find_model(model)
            .and_then(|p| p.provider)
            .unwrap_or_else(|| Provider::from_model(model))
    }

    pub fn load(
        base_path: impl AsRef<Path>,
        workspaces_path: impl AsRef<Path>,
        workspace_dir: impl AsRef<Path>,
    ) -> (Self, Option<String>) {
        Self::load_with_profile(base_path, workspaces_path, workspace_dir, None)
    }

    /// Like [`Self::load`], but when `profile_path` is `Some`, that profile config
    /// file is layered on top of the base `config.toml` and under any per-workspace
    /// overrides. This lets a named profile override only the settings it cares
    /// about while reusing the shared base defaults.
    ///
    /// Merge semantics follow Figment (consistent with `workspaces.toml`): tables
    /// (e.g. `[app]`, `[ollama]`, `[tool_groups]`) merge key-by-key, whereas arrays
    /// (e.g. `[[models]]`, `app.enabled_tools`, `app.exclude`)
    /// replace the base array completely. If the profile file is missing, is a
    /// directory, or fails to parse, its overrides are ignored without discarding
    /// the base `config.toml` or `workspaces.toml`, `profile_name` remains `None`,
    /// and a warning is returned.
    pub fn load_with_profile(
        base_path: impl AsRef<Path>,
        workspaces_path: impl AsRef<Path>,
        workspace_dir: impl AsRef<Path>,
        profile_path: Option<&Path>,
    ) -> (Self, Option<String>) {
        let base_path = base_path.as_ref();
        if !base_path.exists() {
            if let Some(parent) = base_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(toml_str) = toml::to_string_pretty(&Self::default()) {
                let _ = fs::write(base_path, toml_str);
            }
        }

        let workspaces_path = workspaces_path.as_ref();
        if !workspaces_path.exists() {
            if let Some(parent) = workspaces_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(workspaces_path, DEFAULT_WORKSPACES_TOML);
        }

        let mem_path = global_memory_path();
        if !mem_path.exists() {
            let _ = save_memory_file(&mem_path, &Memory::default());
        }

        let canon_ws = dunce::canonicalize(workspace_dir.as_ref())
            .unwrap_or_else(|_| workspace_dir.as_ref().to_path_buf());
        let canon_ws_str = canon_ws.to_string_lossy().into_owned();

        let mut ws_parse_err: Option<String> = None;
        let matched_ws = match fs::read_to_string(workspaces_path) {
            Ok(raw) => match parse_workspaces_toml(&raw) {
                Ok(entries) => entries.into_iter().find(|e| e.path == canon_ws),
                Err(e) => {
                    ws_parse_err = Some(format!(
                        "workspaces.toml error (ignoring workspace overrides): {e}"
                    ));
                    None
                }
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => {
                ws_parse_err = Some(format!("Failed to read workspaces.toml: {e}"));
                None
            }
        };

        let (ws_name, ws_table, ws_toml_str) = match matched_ws {
            Some(entry) => {
                let serialized = match toml::to_string(&entry.table) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        ws_parse_err = Some(format!(
                            "Failed to serialize workspace entry for '{}': {e}",
                            canon_ws.display()
                        ));
                        None
                    }
                };
                (entry.name, Some(entry.table), serialized)
            }
            None => (None, None, None),
        };

        let mut profile_err: Option<String> = None;
        let mut active_profile_name: Option<String> = None;
        let mut base_figment =
            Figment::from(Serialized::defaults(Self::default())).merge(Toml::file(base_path));
        let base_comfyui_url = base_figment
            .extract::<Self>()
            .ok()
            .map(|c| c.comfyui.resolved_server_url().to_string());
        let mut profile_comfyui_meta: Option<ComfyUiLayerMeta> = None;
        let mut after_profile_comfyui_url = base_comfyui_url.clone();
        if let Some(profile) = profile_path {
            if profile.is_file() {
                let candidate = base_figment.clone().merge(Toml::file(profile));
                match candidate.extract::<Self>() {
                    Ok(prof_cfg) => {
                        after_profile_comfyui_url =
                            Some(prof_cfg.comfyui.resolved_server_url().to_string());
                        profile_comfyui_meta = fs::read_to_string(profile)
                            .ok()
                            .and_then(|raw| toml::from_str::<toml::Table>(&raw).ok())
                            .and_then(|tbl| ComfyUiLayerMeta::from_root_table(&tbl));
                        base_figment = candidate;
                        active_profile_name = profile
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                    }
                    Err(e) => {
                        // Only isolate the error to the profile if the base config
                        // itself extracts cleanly; otherwise let the final extract
                        // report the base config error.
                        if base_figment.clone().extract::<Self>().is_ok() {
                            profile_err = Some(format!(
                                "Profile '{}' error (ignoring profile overrides): {e}",
                                profile.display()
                            ));
                        }
                    }
                }
            } else if profile.is_dir() {
                profile_err = Some(format!(
                    "Profile path '{}' is a directory, not a file (ignoring profile overrides)",
                    profile.display()
                ));
            } else {
                profile_err = Some(format!(
                    "Profile file '{}' not found (ignoring profile overrides)",
                    profile.display()
                ));
            }
        }

        let ws_comfyui_meta = ws_table
            .as_ref()
            .and_then(ComfyUiLayerMeta::from_root_table);
        let mut merged_figment = base_figment;
        if let Some(ref s) = ws_toml_str {
            merged_figment = merged_figment.merge(Toml::string(s));
        }

        let (mut cfg, figment_err) = match merged_figment
            .merge(Env::prefixed("ARCHON_"))
            .extract::<Self>()
        {
            Ok(mut cfg) => {
                // Prevent cross-origin credential inheritance when a profile or
                // workspace overrides `comfyui.server_url` without explicitly
                // specifying replacement credentials for the new origin.
                let profile_changed_origin = matches!(
                    (&base_comfyui_url, &after_profile_comfyui_url, &profile_comfyui_meta),
                    (Some(base_url), Some(prof_url), Some(meta))
                        if meta.has_server_url && !comfyui_urls_same_origin(base_url, prof_url)
                );
                if profile_changed_origin && let Some(ref prof_meta) = profile_comfyui_meta {
                    let ws_has_api_key = ws_comfyui_meta.as_ref().is_some_and(|m| m.has_api_key);
                    if !prof_meta.has_api_key && !ws_has_api_key {
                        cfg.comfyui.api_key.clear();
                    }
                    cfg.comfyui.headers.retain(|k, _| {
                        prof_meta.header_keys.contains(k)
                            || ws_comfyui_meta
                                .as_ref()
                                .is_some_and(|m| m.header_keys.contains(k))
                    });
                }
                let ws_changed_origin = matches!(
                    (&after_profile_comfyui_url, &ws_comfyui_meta),
                    (Some(prev_url), Some(meta))
                        if meta.has_server_url
                            && !comfyui_urls_same_origin(prev_url, cfg.comfyui.resolved_server_url())
                );
                if ws_changed_origin && let Some(ref ws_meta) = ws_comfyui_meta {
                    if !ws_meta.has_api_key {
                        cfg.comfyui.api_key.clear();
                    }
                    cfg.comfyui
                        .headers
                        .retain(|k, _| ws_meta.header_keys.contains(k));
                }

                cfg.workspace_name = ws_name;
                cfg.profile_name = active_profile_name;
                if cfg.workspace.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    cfg.workspace = Some(canon_ws_str);
                } else if let Some(ref ws) = cfg.workspace {
                    let expanded = expand_tilde(ws);
                    cfg.workspace = Some(
                        dunce::canonicalize(&expanded)
                            .unwrap_or(expanded)
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
                (cfg, None)
            }
            Err(e) => (
                Self {
                    workspace: Some(canon_ws_str),
                    workspace_name: ws_name,
                    ..Self::default()
                },
                Some(format!("Config error (using defaults): {e}")),
            ),
        };

        let err_parts: Vec<String> = [figment_err, ws_parse_err, profile_err]
            .into_iter()
            .flatten()
            .collect();
        let err = (!err_parts.is_empty()).then(|| err_parts.join("; "));

        let ws_key = cfg.workspace_key();
        let (global_memory, workspace_memory) = load_memories(&cfg.app.history_dir, &ws_key);
        cfg.global_memory = global_memory;
        cfg.workspace_memory = workspace_memory;
        if cfg.knowledge.prompt_collections {
            cfg.knowledge_collections =
                crate::tools::knowledge::load_collection_catalog(&cfg.knowledge, &ws_key);
        }
        cfg.tool_playbooks =
            crate::tools::knowledge::load_tool_playbooks_snapshot(&cfg.knowledge, &ws_key);
        cfg.has_workspace_config = ws_table.is_some();
        cfg.default_model_from_workspace = ws_table
            .as_ref()
            .and_then(|t| t.get("app"))
            .and_then(|a| a.get("default_model"))
            .is_some();
        cfg.skills =
            crate::skills::discover_skills_with_groups(&cfg.app.skills_dir, &cfg.tool_groups);
        (cfg, err)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn browser_settings_cdp_user_data_dir_default() {
        let settings = BrowserSettings::default();
        assert_eq!(settings.cdp_port, 9222);
        assert_eq!(settings.cdp_user_data_dir, "~/.config/chrome-cdp");
        assert!(settings.persistent);

        // Missing keys fall back to defaults via #[serde(default)].
        let toml_str = "cdp_port = 9223\n";
        let deserialized: BrowserSettings = toml::from_str(toml_str).unwrap();
        assert_eq!(deserialized.cdp_port, 9223);
        assert_eq!(deserialized.cdp_user_data_dir, "~/.config/chrome-cdp");
        assert!(deserialized.persistent);
    }

    #[test]
    fn knowledge_settings_prompt_collections_defaults_true() {
        let settings = KnowledgeSettings::default();
        assert!(settings.prompt_collections);
        assert!(settings.tool_knowledge);
        assert_eq!(settings.max_pinned_brief_bytes, 32_768);
        assert!(settings.tools.is_empty());

        let from_partial: KnowledgeSettings =
            toml::from_str("chunk_chars = 1000\nmax_pinned_brief_bytes = 16384\n").unwrap();
        assert!(from_partial.prompt_collections);
        assert!(from_partial.tool_knowledge);
        assert_eq!(from_partial.chunk_chars, 1000);
        assert_eq!(from_partial.max_pinned_brief_bytes, 16_384);

        let disabled: KnowledgeSettings = toml::from_str("prompt_collections = false\n").unwrap();
        assert!(!disabled.prompt_collections);
    }

    #[test]
    fn knowledge_tool_bindings_defaults_resolution_and_guards() {
        let raw = r#"
[tools.image_gen]
collections = ["image_gen", "  ", "image_gen"]

[tools.cargo]
collections = ["rust-ecosystem", "cargo"]
write_collection = "cargo"
brief_on_load = false
brief_on_use = false
inline_pinned = false
lookup_on_use = true
nudge_on_use = true
nudge_on_use_after = 3

[tools.browser]
nudge_on_use = true
nudge_on_use_after = 0

[tools.disabled_tool]
enabled = false
collections = ["browser"]

[tools.knowledge]
collections = ["meta"]

[tools.load_tools]
collections = ["meta"]
"#;
        let settings: KnowledgeSettings = toml::from_str(raw).unwrap();

        // Unconfigured tools are opt-in (inactive).
        assert!(settings.tool_config("read_file").is_none());
        assert!(settings.resolved_tool_collections("read_file").is_empty());
        assert!(
            settings
                .resolved_tool_write_collection("read_file")
                .is_none()
        );

        // Self-binding meta/knowledge tools are rejected even if configured.
        assert!(settings.tool_config("knowledge").is_none());
        assert!(settings.tool_config("load_tools").is_none());

        // Disabled tool returns None.
        assert!(settings.tool_config("disabled_tool").is_none());

        // Explicit collections are trimmed & deduplicated; write_collection falls back to first.
        let ig = settings.tool_config("image_gen").unwrap();
        assert!(
            ig.enabled
                && ig.brief_on_load
                && ig.brief_on_use
                && ig.inline_pinned
                && ig.lookup_on_error
                && !ig.lookup_on_use
                && ig.nudge_on_recovery
                && !ig.nudge_on_use
        );
        assert_eq!(ig.nudge_on_use_after, 1);
        assert_eq!(ig.effective_nudge_on_use_after(), 1);
        assert_eq!(
            settings.resolved_tool_collections("image_gen"),
            vec!["image_gen"]
        );
        assert_eq!(
            settings
                .resolved_tool_write_collection("image_gen")
                .as_deref(),
            Some("image_gen")
        );

        // Multi-collection binding + explicit write_collection + partial flag override.
        let cargo = settings.tool_config("cargo").unwrap();
        assert!(!cargo.brief_on_load);
        assert!(!cargo.brief_on_use);
        assert!(!cargo.inline_pinned);
        assert!(cargo.lookup_on_error);
        assert!(cargo.lookup_on_use);
        assert!(cargo.nudge_on_recovery);
        assert!(cargo.nudge_on_use);
        assert_eq!(cargo.nudge_on_use_after, 3);
        assert_eq!(cargo.effective_nudge_on_use_after(), 3);
        assert_eq!(
            settings.resolved_tool_collections("cargo"),
            vec!["rust-ecosystem", "cargo"]
        );
        assert_eq!(
            settings.resolved_tool_write_collection("cargo").as_deref(),
            Some("cargo")
        );

        // Empty collections defaults to [tool_name]; nudge_on_use_after=0 clamps to 1.
        let browser = settings.tool_config("browser").unwrap();
        assert!(browser.nudge_on_use);
        assert_eq!(browser.effective_nudge_on_use_after(), 1);
        assert_eq!(
            settings.resolved_tool_collections("browser"),
            vec!["browser"]
        );
        assert_eq!(
            settings
                .resolved_tool_write_collection("browser")
                .as_deref(),
            Some("browser")
        );

        // Reverse lookup: collection -> bound tools (sorted, excludes disabled/meta).
        assert_eq!(
            settings.tools_bound_to_collection("browser"),
            vec!["browser"]
        );
        assert_eq!(
            settings.tools_bound_to_collection("rust-ecosystem"),
            vec!["cargo"]
        );
        assert!(settings.tools_bound_to_collection("meta").is_empty());

        // Master switch disables all tool bindings without deleting config entries.
        let mut master_off = settings;
        master_off.tool_knowledge = false;
        assert!(master_off.tool_config("image_gen").is_none());
        assert!(master_off.resolved_tool_collections("cargo").is_empty());
        assert!(master_off.tools_bound_to_collection("browser").is_empty());
    }

    #[test]
    fn knowledge_tool_bindings_merge_with_workspace_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        let ws_dir = tmp.path().join("myproj");
        std::fs::create_dir_all(&ws_dir).unwrap();
        let base_path = tmp.path().join("config.toml");
        let ws_path = tmp.path().join("workspaces.toml");

        std::fs::write(
            &base_path,
            r#"
[knowledge.tools.cargo]
collections = ["rust-ecosystem", "cargo"]
write_collection = "cargo"

[knowledge.tools.browser]
collections = ["browser"]
"#,
        )
        .unwrap();

        let ws_str = ws_dir.to_string_lossy().replace('\\', "\\\\");
        std::fs::write(
            &ws_path,
            format!(
                r#"
[workspaces.myproj]
workspace = "{ws_str}"

[workspaces.myproj.knowledge.tools.browser]
enabled = false

[workspaces.myproj.knowledge.tools.sqlite]
collections = ["db-notes"]
"#
            ),
        )
        .unwrap();

        let (cfg, err) = Config::load(&base_path, &ws_path, &ws_dir);
        assert!(err.is_none(), "unexpected config error: {err:?}");
        assert!(cfg.knowledge.tool_config("cargo").is_some());
        assert!(cfg.knowledge.tool_config("browser").is_none());
        assert_eq!(
            cfg.knowledge.resolved_tool_collections("sqlite"),
            vec!["db-notes"]
        );

        // Mixed-case TOML key resolves to canonical lowercase tool name in
        // `tools_bound_to_collection`, and a lowercase `enabled = false` entry
        // overrides a mixed-case base entry cleanly.
        let mixed: KnowledgeSettings = toml::from_str(
            r#"
[tools.Image_Gen]
collections = ["image_gen"]

[tools.Cargo]
collections = ["coder"]

[tools.cargo]
enabled = false
collections = ["coder"]
"#,
        )
        .unwrap();
        assert_eq!(
            mixed.tools_bound_to_collection("image_gen"),
            vec!["image_gen"]
        );
        assert!(mixed.tools_bound_to_collection("coder").is_empty());

        // `unresolved_knowledge_tools` flags unknown/typoed keys and self-binding meta tools.
        let mut cfg = Config::default();
        cfg.knowledge
            .tools
            .insert("cargo".into(), ToolKnowledgeConfig::default());
        cfg.knowledge
            .tools
            .insert("Image_Gen".into(), ToolKnowledgeConfig::default());
        cfg.knowledge
            .tools
            .insert("brwoser".into(), ToolKnowledgeConfig::default());
        cfg.knowledge
            .tools
            .insert("knowledge".into(), ToolKnowledgeConfig::default());
        cfg.knowledge
            .tools
            .insert("load_tools".into(), ToolKnowledgeConfig::default());
        assert_eq!(
            cfg.unresolved_knowledge_tools(),
            vec!["brwoser", "knowledge", "load_tools"]
        );
    }

    #[test]
    fn browser_settings_cdp_user_data_dir_overridable() {
        let toml_str = "cdp_user_data_dir = \"/tmp/my-chrome-profile\"\npersistent = false\n";
        let settings: BrowserSettings = toml::from_str(toml_str).unwrap();
        assert_eq!(settings.cdp_user_data_dir, "/tmp/my-chrome-profile");
        assert!(!settings.persistent);
    }

    #[test]
    fn comfyui_settings_defaults_partial_toml_and_helpers() {
        let def = ComfyUiSettings::default();
        assert_eq!(def.server_url, DEFAULT_COMFYUI_URL);
        assert!(def.api_key.is_empty());
        assert!(def.headers.is_empty());
        assert!(!def.allow_private);
        assert_eq!(
            def.request_timeout_secs,
            DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS
        );
        assert_eq!(def.poll_timeout_secs, DEFAULT_COMFYUI_POLL_TIMEOUT_SECS);
        assert_eq!(
            def.video_poll_timeout_secs,
            DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS
        );
        assert_eq!(
            def.audio_poll_timeout_secs,
            DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS
        );
        assert_eq!(def.poll_interval_ms, DEFAULT_COMFYUI_POLL_INTERVAL_MS);
        assert!(def.output_dir.is_empty());
        assert!(def.video_output_dir.is_empty());
        assert!(def.audio_output_dir.is_empty());
        assert_eq!(def.resolve_api_key_with(|_| None), None);
        assert_eq!(
            def.resolve_api_key_with(|k| (k == "COMFYUI_PASSWORD").then(|| "  from-pw  ".into())),
            Some("from-pw".into())
        );
        assert_eq!(
            def.resolve_api_key_with(|k| (k == "COMFYUI_API_KEY").then(|| "from-key".into())),
            Some("from-key".into())
        );
        assert_eq!(
            def.resolve_api_key_with(|k| match k {
                "COMFYUI_PASSWORD" => Some("pw-wins".into()),
                "COMFYUI_API_KEY" => Some("key-loses".into()),
                _ => None,
            }),
            Some("pw-wins".into())
        );

        // Partial [comfyui] table fills remaining fields from defaults.
        let partial: Config = toml::from_str(
            r#"
[comfyui]
server_url = "https://comfy.example.com/app/"
allow_private = true
poll_interval_ms = 10
output_dir = "~/Pictures/comfy"

[comfyui.headers]
CF-Access-Client-Id = "abc"
"#,
        )
        .unwrap();
        assert_eq!(
            partial.comfyui.resolved_server_url(),
            "https://comfy.example.com/app/"
        );
        assert!(partial.comfyui.allow_private);
        assert_eq!(partial.comfyui.request_timeout_secs, 30);
        assert_eq!(partial.comfyui.poll_timeout_secs, 180);
        assert_eq!(
            partial.comfyui.video_poll_timeout_secs,
            DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS
        );
        assert_eq!(
            partial.comfyui.audio_poll_timeout_secs,
            DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS
        );
        // Non-zero poll_interval_ms is clamped to at least 50 ms.
        assert_eq!(partial.comfyui.resolved_poll_interval_ms(), 50);
        assert_eq!(partial.comfyui.output_dir, "~/Pictures/comfy");
        assert!(partial.comfyui.video_output_dir.is_empty());
        assert!(partial.comfyui.audio_output_dir.is_empty());
        assert_eq!(
            partial.comfyui.headers.get("CF-Access-Client-Id"),
            Some(&"abc".to_string())
        );

        // Blank/zero values fall back to compiled-in defaults.
        let blank = ComfyUiSettings {
            server_url: "   ".into(),
            api_key: "  \t ".into(),
            headers: BTreeMap::new(),
            allow_private: false,
            request_timeout_secs: 0,
            poll_timeout_secs: 0,
            video_poll_timeout_secs: 0,
            audio_poll_timeout_secs: 0,
            poll_interval_ms: 0,
            output_dir: String::new(),
            video_output_dir: String::new(),
            audio_output_dir: String::new(),
            ref_unet_name: String::new(),
            image_preset: String::new(),
            video_model_prefixes: Vec::new(),
        };
        assert_eq!(
            blank.resolved_video_poll_timeout_secs(),
            DEFAULT_COMFYUI_VIDEO_POLL_TIMEOUT_SECS
        );
        assert_eq!(
            blank.resolved_audio_poll_timeout_secs(),
            DEFAULT_COMFYUI_AUDIO_POLL_TIMEOUT_SECS
        );
        assert_eq!(blank.resolved_server_url(), DEFAULT_COMFYUI_URL);
        assert_eq!(blank.resolve_api_key_with(|_| None), None);
        let with_explicit_key = ComfyUiSettings {
            api_key: "  config-key  ".into(),
            ..blank.clone()
        };
        assert_eq!(
            with_explicit_key.resolve_api_key_with(|_| Some("env-key".into())),
            Some("config-key".into())
        );
        assert_eq!(
            blank.resolved_request_timeout_secs(),
            DEFAULT_COMFYUI_REQUEST_TIMEOUT_SECS
        );
        assert_eq!(
            blank.resolved_poll_timeout_secs(),
            DEFAULT_COMFYUI_POLL_TIMEOUT_SECS
        );
        assert_eq!(
            blank.resolved_poll_interval_ms(),
            DEFAULT_COMFYUI_POLL_INTERVAL_MS
        );

        // Non-empty `headers` must serialize cleanly to TOML (ValueAfterTable guard).
        let round_trip_str = toml::to_string_pretty(&partial).unwrap();
        let round_tripped: Config = toml::from_str(&round_trip_str).unwrap();
        assert_eq!(
            round_tripped.comfyui.headers.get("CF-Access-Client-Id"),
            Some(&"abc".to_string())
        );
        assert!(round_tripped.comfyui.allow_private);
        assert_eq!(round_tripped.comfyui.output_dir, "~/Pictures/comfy");

        // Debug impl redacts api_key and header values.
        let mut secret_cfg = partial.comfyui;
        secret_cfg.api_key = "top-secret-api-key".into();
        let dbg = format!("{secret_cfg:?}");
        assert!(!dbg.contains("top-secret-api-key"), "api_key leaked: {dbg}");
        assert!(!dbg.contains("\"abc\""), "header value leaked: {dbg}");
        assert!(
            dbg.contains("[REDACTED]"),
            "expected redaction marker: {dbg}"
        );
    }

    #[test]
    fn subagent_settings_partial_toml_uses_defaults() {
        let defaults = SubAgentSettings::default();
        assert!(defaults.enabled);
        assert!(defaults.model.is_none());
        assert_eq!(defaults.max_turns, 8);
        assert_eq!(
            defaults.allowed_tools,
            vec![
                "search",
                "read_file",
                "repo_map",
                "fetch_url",
                "knowledge:query",
                "knowledge:list",
                "git:status",
                "git:diff",
                "git:log",
                "git:show",
                "git:blame",
                "git:branch",
            ]
        );

        // Partial [app.subagents] table must deserialize cleanly via #[serde(default)].
        let partial = "[app.subagents]\nmax_turns = 12\nmodel = \"qwen3.8:27b\"\n";
        let cfg: Config = toml::from_str(partial).unwrap();
        assert!(cfg.app.subagents.enabled);
        assert_eq!(cfg.app.subagents.max_turns, 12);
        assert_eq!(cfg.app.subagents.model.as_deref(), Some("qwen3.8:27b"));
        assert_eq!(cfg.app.subagents.allowed_tools, defaults.allowed_tools);

        // Action-scoped allowlist rules round-trip cleanly.
        let scoped = "allowed_tools = [\"search\", \"knowledge:query\", \"git:status\"]\n";
        let deserialized: SubAgentSettings = toml::from_str(scoped).unwrap();
        assert!(deserialized.enabled);
        assert_eq!(deserialized.max_turns, 8);
        assert_eq!(
            deserialized.allowed_tools,
            vec!["search", "knowledge:query", "git:status"]
        );
    }

    #[test]
    fn process_runner_settings_defaults_and_opt_in_enabled_tools() {
        let cfg = Config::default();
        assert!(cfg.process_runner.allowed_commands.is_empty());
        assert!(cfg.process_runner.denied_commands.is_empty());
        assert_eq!(cfg.process_runner.default_timeout_secs, 60);
        assert_eq!(cfg.process_runner.max_timeout_secs, 300);
        assert!(
            !cfg.app.enabled_tools.iter().any(|t| t == "process_runner"),
            "process_runner must be opt-in (excluded from default enabled_tools)"
        );
        assert!(
            !cfg.app
                .auto_approve
                .iter()
                .any(|r| r.starts_with("process_runner")),
            "process_runner must never be auto-approved by default"
        );

        let partial = r#"
[process_runner]
allowed_commands = ["cargo", "python3"]
denied_commands = ["bash", "fish"]
default_timeout_secs = 30
"#;
        let parsed: Config = toml::from_str(partial).unwrap();
        assert_eq!(
            parsed.process_runner.allowed_commands,
            vec!["cargo", "python3"]
        );
        assert_eq!(parsed.process_runner.denied_commands, vec!["bash", "fish"]);
        assert_eq!(parsed.process_runner.default_timeout_secs, 30);
        assert_eq!(parsed.process_runner.max_timeout_secs, 300);
    }

    #[test]
    fn dotenv_locations_hint_lists_cwd_and_config_root() {
        let locs = dotenv_search_locations();
        // The global config-root .env is always the last (lowest-precedence) entry.
        assert_eq!(locs.last(), Some(&archon_config_root().join(".env")));
        // The working directory's .env is listed first when resolvable.
        if let Ok(cwd) = std::env::current_dir() {
            assert_eq!(locs.first(), Some(&cwd.join(".env")));
        }

        let hint = dotenv_locations_hint();
        assert!(hint.contains(".env"), "hint should mention .env: {hint}");
        assert!(
            hint.contains(&format_tilde_path(&archon_config_root().join(".env"))),
            "hint should include the config-root .env path: {hint}"
        );
    }

    #[test]
    fn model_preset_think_deserializes_bool_level_and_none() {
        let p: ModelPreset = toml::from_str(
            "name = \"qwen3.8:27b\"\ncontext = 32768\nmax_tool_output_size = 16384\nthink = true\n",
        )
        .unwrap();
        assert_eq!(p.think, Some(ThinkValue::Bool(true)));

        let p: ModelPreset = toml::from_str(
            "name = \"qwen3.8:27b\"\ncontext = 32768\nmax_tool_output_size = 16384\nthink = \"high\"\n",
        )
        .unwrap();
        assert_eq!(p.think, Some(ThinkValue::Level("high".into())));

        // Omitted -> None (model default).
        let p: ModelPreset = toml::from_str(
            "name = \"qwen3.8:27b\"\ncontext = 32768\nmax_tool_output_size = 16384\n",
        )
        .unwrap();
        assert_eq!(p.think, None);
    }

    #[test]
    fn model_preset_cost_usd_computes_and_gates_on_missing_price() {
        // Both prices set: cost = in*per_in + out*per_out (per 1M).
        let p: ModelPreset = toml::from_str(
            "name = \"gemini-flash\"\ncontext = 1048576\nmax_tool_output_size = 524288\n\
             cost_per_million_input = 0.30\ncost_per_million_output = 2.50\n",
        )
        .unwrap();
        assert_eq!(p.cost_per_million_input, Some(0.30));
        assert_eq!(p.cost_per_million_output, Some(2.50));

        // 1M input + 1M output = 0.30 + 2.50 = 2.80.
        let cost = p.cost_usd(1_000_000, 1_000_000).unwrap();
        assert!((cost - 2.80).abs() < 1e-9, "expected 2.80, got {cost}");

        // 100K input + 50K output = 0.03 + 0.125 = 0.155.
        let cost = p.cost_usd(100_000, 50_000).unwrap();
        assert!((cost - 0.155).abs() < 1e-9, "expected 0.155, got {cost}");

        // Zero tokens -> zero cost (still Some, since prices are set).
        assert_eq!(p.cost_usd(0, 0), Some(0.0));

        // Only input price set -> None (both required).
        let p_in_only: ModelPreset = toml::from_str(
            "name = \"x\"\ncontext = 4096\nmax_tool_output_size = 1024\ncost_per_million_input = 0.30\n",
        )
        .unwrap();
        assert_eq!(p_in_only.cost_usd(1_000_000, 1_000_000), None);

        // No prices (local model) -> None.
        let p_local: ModelPreset = toml::from_str(
            "name = \"qwen3.8:27b\"\ncontext = 32768\nmax_tool_output_size = 16384\n",
        )
        .unwrap();
        assert_eq!(p_local.cost_usd(1_000_000, 1_000_000), None);
    }

    #[test]
    fn auto_compact_settings_defaults_and_clamping() {
        let mut settings = AppSettings::default();
        assert!(settings.auto_compact);
        assert!((settings.auto_compact_threshold - 0.75).abs() < 1e-9);
        assert_eq!(settings.auto_compact_cooldown_turns, 5);
        assert!((settings.effective_auto_compact_threshold() - 0.75).abs() < 1e-9);

        settings.auto_compact_threshold = 0.01;
        assert!((settings.effective_auto_compact_threshold() - 0.10).abs() < 1e-9);

        settings.auto_compact_threshold = 1.5;
        assert!((settings.effective_auto_compact_threshold() - 0.98).abs() < 1e-9);

        settings.auto_compact_threshold = f64::NAN;
        assert!((settings.effective_auto_compact_threshold() - 0.75).abs() < 1e-9);

        let partial: AppSettings = toml::from_str("auto_compact = true\n").unwrap();
        assert!(partial.auto_compact);
        assert!((partial.auto_compact_threshold - 0.75).abs() < 1e-9);
        assert_eq!(partial.auto_compact_cooldown_turns, 5);
    }

    #[test]
    fn unresolved_group_refs_detects_missing_groups() {
        let mut cfg = Config::default();
        // No [tool_groups] defined — any @group reference is unresolvable.
        cfg.app.enabled_tools = vec!["@code".into(), "read_file".into()];
        cfg.app.core_tools = vec!["@rust".into()];

        let unresolved = cfg.unresolved_group_refs();
        assert_eq!(unresolved, vec!["@code".to_string(), "@rust".to_string()]);

        // Defining the groups makes them resolve cleanly.
        cfg.tool_groups
            .insert("code".into(), vec!["read_file".into()]);
        cfg.tool_groups.insert("rust".into(), vec!["cargo".into()]);
        assert!(cfg.unresolved_group_refs().is_empty());
    }

    #[test]
    fn unresolved_group_refs_ignores_wildcard_and_plain_tools() {
        let mut cfg = Config::default();
        cfg.app.enabled_tools = vec!["*".into(), "read_file".into(), "search".into()];
        cfg.app.core_tools = vec!["edit_file".into()];
        assert!(cfg.unresolved_group_refs().is_empty());
    }

    #[test]
    fn parse_workspaces_toml_supports_named_array_nested_and_path_keyed_entries() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let dir_c = tempfile::tempdir().unwrap();
        let dir_d = tempfile::tempdir().unwrap();

        let a = dunce::canonicalize(dir_a.path()).unwrap();
        let b = dunce::canonicalize(dir_b.path()).unwrap();
        let c = dunce::canonicalize(dir_c.path()).unwrap();
        let d = dunce::canonicalize(dir_d.path()).unwrap();

        // 1. Top-level named project table + path-keyed table.
        let toml_named = format!(
            r#"
            [proj-a]
            workspace = "{}"
            [proj-a.app]
            allow_hidden = true

            ["{}"]
            [ "{}" .ui ]
            chat_padding_left = 6
            "#,
            a.display(),
            d.display(),
            d.display(),
        );
        let entries = parse_workspaces_toml(&toml_named).unwrap();
        assert_eq!(entries.len(), 2);
        let ea = entries.iter().find(|e| e.path == a).unwrap();
        assert_eq!(ea.name.as_deref(), Some("proj-a"));
        assert_eq!(ea.table["app"]["allow_hidden"], toml::Value::Boolean(true));
        let ed = entries.iter().find(|e| e.path == d).unwrap();
        assert_eq!(ed.name, None);
        assert_eq!(ed.table["ui"]["chat_padding_left"], toml::Value::Integer(6));

        // 2. `[[workspaces]]` array of tables.
        let toml_array = format!(
            r#"
            [[workspaces]]
            name = "custom-b"
            workspace = "{}"

            [[workspaces]]
            workspace = "{}"
            "#,
            b.display(),
            c.display(),
        );
        let entries_arr = parse_workspaces_toml(&toml_array).unwrap();
        assert_eq!(entries_arr.len(), 2);
        assert_eq!(entries_arr[0].name.as_deref(), Some("custom-b"));
        assert_eq!(entries_arr[0].path, b);
        assert!(!entries_arr[0].table.contains_key("name"));
        assert_eq!(entries_arr[1].name, None);
        assert_eq!(entries_arr[1].path, c);

        // 3. `[workspaces.<name>]` nested tables.
        let toml_nested = format!(
            r#"
            [workspaces.proj-b]
            workspace = "{}"
            "#,
            b.display(),
        );
        let entries_nested = parse_workspaces_toml(&toml_nested).unwrap();
        assert_eq!(entries_nested.len(), 1);
        assert_eq!(entries_nested[0].name.as_deref(), Some("proj-b"));
        assert_eq!(entries_nested[0].path, b);
    }

    #[test]
    fn parse_workspaces_toml_rejects_missing_workspace_path() {
        let err =
            parse_workspaces_toml("[broken]\n[broken.app]\nallow_hidden = true\n").unwrap_err();
        assert!(err.to_string().contains("missing `workspace"), "{err}");
    }

    #[test]
    fn list_and_resolve_configured_workspaces() {
        let root = tempfile::tempdir().unwrap();
        let ws_a = root.path().join("alpha");
        let ws_b = root.path().join("beta");
        let sub_b = ws_b.join("sub");
        let file_in_a = ws_a.join("file.txt");
        fs::create_dir_all(&ws_a).unwrap();
        fs::create_dir_all(&sub_b).unwrap();
        fs::write(&file_in_a, "hi").unwrap();

        let canon_a = dunce::canonicalize(&ws_a).unwrap();
        let canon_b = dunce::canonicalize(&ws_b).unwrap();
        let canon_sub_b = dunce::canonicalize(&sub_b).unwrap();

        let ws_toml_path = root.path().join("workspaces.toml");
        // Missing file lists empty.
        assert!(
            list_configured_workspaces_from(&ws_toml_path)
                .unwrap()
                .is_empty()
        );

        fs::write(
            &ws_toml_path,
            format!(
                r#"
                [insight]
                workspace = "{}"

                [fractals]
                workspace = "{}"
                "#,
                canon_a.display(),
                canon_b.display(),
            ),
        )
        .unwrap();

        let list = list_configured_workspaces_from(&ws_toml_path).unwrap();
        assert_eq!(list.len(), 2);
        // Sorted alphabetically by name.
        assert_eq!(list[0].name.as_deref(), Some("fractals"));
        assert_eq!(list[0].path, canon_b);
        assert_eq!(list[1].name.as_deref(), Some("insight"));
        assert_eq!(list[1].path, canon_a);

        // Named match (exact & case-insensitive & quoted).
        assert_eq!(
            resolve_workspace_target_from(&ws_toml_path, "insight", &canon_b).unwrap(),
            canon_a
        );
        assert_eq!(
            resolve_workspace_target_from(&ws_toml_path, "FRACTALS", &canon_a).unwrap(),
            canon_b
        );
        assert_eq!(
            resolve_workspace_target_from(&ws_toml_path, "\"insight\"", &canon_b).unwrap(),
            canon_a
        );

        // Relative path resolution against current workspace.
        assert_eq!(
            resolve_workspace_target_from(&ws_toml_path, "sub", &canon_b).unwrap(),
            canon_sub_b
        );
        assert_eq!(
            resolve_workspace_target_from(&ws_toml_path, "..", &canon_sub_b).unwrap(),
            canon_b
        );

        // Absolute path fallback.
        assert_eq!(
            resolve_workspace_target_from(&ws_toml_path, &canon_sub_b.to_string_lossy(), &canon_a)
                .unwrap(),
            canon_sub_b
        );

        // Rejects non-existent path, file path, and empty target.
        assert!(resolve_workspace_target_from(&ws_toml_path, "   ", &canon_a).is_err());
        assert!(resolve_workspace_target_from(&ws_toml_path, "missing", &canon_a).is_err());
        let file_err = resolve_workspace_target_from(&ws_toml_path, "file.txt", &canon_a)
            .unwrap_err()
            .to_string();
        assert!(file_err.contains("not a directory"), "{file_err}");
    }

    #[test]
    fn register_workspace_if_missing_appends_and_returns_key() {
        let tmp = tempfile::tempdir().unwrap();
        let ws_toml = tmp.path().join("workspaces.toml");
        let new_dir = tmp.path().join("my-project");
        fs::create_dir_all(&new_dir).unwrap();

        // Seed with one existing entry.
        let existing = tmp.path().join("existing");
        fs::create_dir_all(&existing).unwrap();
        let canon_existing = dunce::canonicalize(&existing).unwrap();
        fs::write(
            &ws_toml,
            format!(
                "[existing]\nworkspace = \"{}\"\n",
                canon_existing.to_string_lossy()
            ),
        )
        .unwrap();

        let key = register_workspace_if_missing(&ws_toml, &new_dir)
            .unwrap()
            .expect("should be newly registered");
        assert!(!key.is_empty());

        // Verify the entry was appended.
        let raw = fs::read_to_string(&ws_toml).unwrap();
        assert!(
            raw.contains(&format!("[{key}]")),
            "missing key section: {raw}"
        );
        assert!(
            raw.contains(new_dir.to_string_lossy().as_ref()),
            "missing path: {raw}"
        );
    }

    #[test]
    fn register_workspace_if_missing_returns_none_when_already_registered() {
        let tmp = tempfile::tempdir().unwrap();
        let ws_toml = tmp.path().join("workspaces.toml");
        let dir = tmp.path().join("proj");
        fs::create_dir_all(&dir).unwrap();
        let canon = dunce::canonicalize(&dir).unwrap();

        fs::write(
            &ws_toml,
            format!("[proj]\nworkspace = \"{}\"\n", canon.to_string_lossy()),
        )
        .unwrap();

        let result = register_workspace_if_missing(&ws_toml, &dir).unwrap();
        assert!(result.is_none(), "should not re-register: {result:?}");
    }

    #[test]
    fn register_workspace_if_missing_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        let ws_toml = tmp.path().join("workspaces.toml");
        let dir = tmp.path().join("proj");
        fs::create_dir_all(&dir).unwrap();

        // First call registers.
        let key1 = register_workspace_if_missing(&ws_toml, &dir).unwrap();
        assert!(key1.is_some());

        // Second call is a no-op.
        let key2 = register_workspace_if_missing(&ws_toml, &dir).unwrap();
        assert!(key2.is_none());

        // Only one entry for this path in the file.
        let raw = fs::read_to_string(&ws_toml).unwrap();
        let canon = dunce::canonicalize(&dir).unwrap();
        let count = raw.matches(canon.to_string_lossy().as_ref()).count();
        assert_eq!(count, 1, "expected exactly one entry, got {count}: {raw}");
    }

    // ── provider_for tests ────────────────────────────────────────────────

    #[test]
    fn provider_for_explicit_gemini_wins_over_heuristic() {
        let mut cfg = Config::default();
        // A name that would normally resolve to Ollama via the prefix heuristic.
        cfg.models.push(ModelPreset {
            name: "fast".into(),
            context: 32_768,
            max_tool_output_size: 16_384,
            base_url: None,
            api_model: Some("gemini-2.0-flash".into()),
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: Some(Provider::Gemini),
        });
        assert_eq!(cfg.provider_for("fast"), Provider::Gemini);
    }

    #[test]
    fn provider_for_explicit_ollama_wins_over_heuristic() {
        let mut cfg = Config::default();
        // A name that starts with "gemini-" would normally resolve to Gemini.
        cfg.models.push(ModelPreset {
            name: "gemini-local".into(),
            context: 32_768,
            max_tool_output_size: 16_384,
            base_url: None,
            api_model: None,
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: Some(Provider::Ollama),
        });
        assert_eq!(cfg.provider_for("gemini-local"), Provider::Ollama);
    }

    #[test]
    fn provider_for_none_falls_back_to_heuristic() {
        let mut cfg = Config::default();
        cfg.models.push(ModelPreset {
            name: "qwen3.8:27b".into(),
            context: 32_768,
            max_tool_output_size: 16_384,
            base_url: None,
            api_model: None,
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        });
        // "qwen3.8:27b" doesn't start with "gemini-" → Ollama.
        assert_eq!(cfg.provider_for("qwen3.8:27b"), Provider::Ollama);
    }

    #[test]
    fn provider_for_unknown_model_falls_back_to_heuristic() {
        let cfg = Config::default();
        // "gemini-4-helium" starts with "gemini-" → Gemini.
        assert_eq!(cfg.provider_for("gemini-4-helium"), Provider::Gemini);
        // "some-random-model" doesn't match any prefix → Ollama.
        assert_eq!(cfg.provider_for("some-random-model"), Provider::Ollama);
    }

    #[test]
    fn model_preset_toml_deser_with_provider() {
        let toml_str = r#"
            name = "fast"
            context = 32768
            max_tool_output_size = 16384
            provider = "gemini"
        "#;
        let preset: ModelPreset = toml::from_str(toml_str).unwrap();
        assert_eq!(preset.provider, Some(Provider::Gemini));
    }

    #[test]
    fn model_preset_toml_deser_without_provider() {
        let toml_str = r#"
            name = "qwen3.8:27b"
            context = 32768
            max_tool_output_size = 16384
        "#;
        let preset: ModelPreset = toml::from_str(toml_str).unwrap();
        assert_eq!(preset.provider, None);
    }

    #[test]
    fn model_preset_serde_round_trip_with_provider() {
        let preset = ModelPreset {
            name: "fast".into(),
            context: 32_768,
            max_tool_output_size: 16_384,
            base_url: None,
            api_model: Some("gemini-2.0-flash".into()),
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: Some(Provider::Gemini),
        };
        let toml_str = toml::to_string(&preset).unwrap();
        assert!(toml_str.contains(r#"provider = "gemini""#));
        let deserialized: ModelPreset = toml::from_str(&toml_str).unwrap();
        assert_eq!(deserialized.provider, Some(Provider::Gemini));
    }

    #[test]
    fn model_preset_serde_round_trip_without_provider() {
        let preset = ModelPreset {
            name: "qwen3.8:27b".into(),
            context: 32_768,
            max_tool_output_size: 16_384,
            base_url: None,
            api_model: None,
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        };
        let toml_str = toml::to_string(&preset).unwrap();
        // skip_serializing_if should omit the field entirely.
        assert!(!toml_str.contains("provider"));
        let deserialized: ModelPreset = toml::from_str(&toml_str).unwrap();
        assert_eq!(deserialized.provider, None);
    }

    #[test]
    fn vision_model_serde_round_trip_and_skip_none() {
        let default_app = AppSettings::default();
        assert_eq!(default_app.vision_model, None);
        let default_toml = toml::to_string(&default_app).unwrap();
        assert!(!default_toml.contains("vision_model"));

        let configured = AppSettings {
            vision_model: Some("gemini-2.0-flash".into()),
            ..AppSettings::default()
        };
        let configured_toml = toml::to_string(&configured).unwrap();
        assert!(configured_toml.contains(r#"vision_model = "gemini-2.0-flash""#));
        let round_tripped: AppSettings = toml::from_str(&configured_toml).unwrap();
        assert_eq!(
            round_tripped.vision_model.as_deref(),
            Some("gemini-2.0-flash")
        );
    }

    #[test]
    fn video_preview_settings_defaults_clamping_and_partial_toml() {
        let def = VideoPreviewSettings::default();
        assert!(def.enabled);
        assert_eq!(def.effective_grid(), (3, 2));
        assert_eq!(def.effective_max_file_bytes(), 512 * 1024 * 1024);
        assert_eq!(def.effective_tile_max_width(), 360);
        assert_eq!(def.effective_timeout_secs(), 10);

        // Extreme values clamp cleanly and never exceed MAX_GRID_FRAMES.
        let extreme_low = VideoPreviewSettings {
            enabled: false,
            cols: 0,
            rows: 0,
            max_file_mb: 0,
            tile_max_width: 10,
            timeout_secs: 0,
        };
        assert_eq!(extreme_low.effective_grid(), (1, 1));
        assert_eq!(extreme_low.effective_max_file_bytes(), 1024 * 1024);
        assert_eq!(extreme_low.effective_tile_max_width(), 64);
        assert_eq!(extreme_low.effective_timeout_secs(), 1);

        let extreme_high = VideoPreviewSettings {
            enabled: true,
            cols: 99,
            rows: 99,
            max_file_mb: 99_999,
            tile_max_width: 99_999,
            timeout_secs: 999,
        };
        let (cols, rows) = extreme_high.effective_grid();
        assert_eq!(cols, 6);
        assert_eq!(rows, 2); // 16 / 6 = 2
        assert!(cols * rows <= VideoPreviewSettings::MAX_GRID_FRAMES);
        assert_eq!(extreme_high.effective_max_file_bytes(), 4096 * 1024 * 1024);
        assert_eq!(extreme_high.effective_tile_max_width(), 1024);
        assert_eq!(extreme_high.effective_timeout_secs(), 60);

        // 4x4 stays 4x4 (16 frames).
        let four_by_four = VideoPreviewSettings {
            cols: 4,
            rows: 4,
            ..Default::default()
        };
        assert_eq!(four_by_four.effective_grid(), (4, 4));

        // Partial TOML under [ui.video_preview] preserves other defaults.
        let parsed: UiSettings = toml::from_str(
            r#"
            [video_preview]
            cols = 4
            "#,
        )
        .unwrap();
        assert!(parsed.video_preview.enabled);
        assert_eq!(parsed.video_preview.effective_grid(), (4, 2));
        assert_eq!(parsed.video_preview.tile_max_width, 360);
    }
}
