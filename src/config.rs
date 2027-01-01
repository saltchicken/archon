mod memory;

pub use memory::{
    Memory, archon_config_root, clean_memory_item, global_memory_path, load_memory,
    load_memory_file, save_memory, save_memory_file,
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
    pub memory: Memory,
    pub browser: BrowserSettings,
    pub comfyui: ComfyUiSettings,
    pub tts: TtsSettings,
    pub voice: VoiceSettings,
    pub face: FaceSettings,
    pub birefnet: BiRefNetSettings,
    pub segment: SegmentSettings,
    pub knowledge: KnowledgeSettings,
    #[serde(skip)]
    pub knowledge_collections: Vec<crate::tools::knowledge::KnowledgeCollectionEntry>,
    /// Session-snapshotted pinned tool playbooks keyed by tool name for
    /// KV-cache-stable `<tool_playbooks>` system-prompt injection.
    #[serde(skip)]
    pub tool_playbooks: BTreeMap<String, Vec<crate::tools::knowledge::PinnedPlaybookDoc>>,
    /// Session-snapshotted general working knowledge for Archon itself for
    /// KV-cache-stable `<archon_knowledge>` system-prompt injection.
    #[serde(skip)]
    pub archon_knowledge: Option<crate::tools::knowledge::ArchonKnowledgeSnapshot>,
    /// Active model-aware byte budget cap for `<tool_playbooks>` and
    /// `<archon_knowledge>` prompt rendering (`None` falls back to
    /// `knowledge.max_pinned_brief_bytes`).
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
    /// Active profile name (stem of the loaded profile file), if any.
    #[serde(skip)]
    pub profile_name: Option<String>,
    /// True when the model was forced via `--model` (CLI override).
    #[serde(skip)]
    pub cli_model_override: bool,
    /// Tools allowed via `--allowed-tools` (CLI), if any.
    #[serde(skip)]
    pub cli_allowed_tools: Option<Vec<String>>,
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

pub const DEFAULT_COMFYUI_IMAGE_MODEL_PREFIXES: &[&str] =
    &["krea2/", "qwen_image/", "moss_image/", "seedvr2/"];
pub const DEFAULT_COMFYUI_VIDEO_MODEL_PREFIXES: &[&str] = &["minimax_h3/"];
pub const DEFAULT_COMFYUI_AUDIO_MODEL_PREFIXES: &[&str] = &["yue2/"];

/// Per-modality model path prefix filters under `[comfyui.model_prefixes]`.
///
/// Omitting a modality (`None`) falls back to Archon's built-in preset prefixes
/// (`krea2/`, `qwen_image/`, `moss_image/`, `seedvr2/` for image; `minimax_h3/`
/// for video; `yue2/` for audio). Passing an explicit empty list (`[]`) disables prefix
/// filtering for that modality.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ComfyModelPrefixes {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<Vec<String>>,
}

impl ComfyModelPrefixes {
    pub fn is_empty(&self) -> bool {
        self.image.is_none() && self.video.is_none() && self.audio.is_none()
    }

    fn normalize(configured: Option<&[String]>, defaults: &[&str]) -> Vec<String> {
        match configured {
            Some(list) => list
                .iter()
                .map(|s| s.trim().replace('\\', "/"))
                .filter(|s| !s.is_empty())
                .collect(),
            None => defaults.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    /// Resolved prefix list for `image` models (`image_gen list_models`,
    /// `comfyui models scope=image`).
    pub fn resolved_image(&self) -> Vec<String> {
        Self::normalize(self.image.as_deref(), DEFAULT_COMFYUI_IMAGE_MODEL_PREFIXES)
    }

    /// Resolved prefix list for `video` models (`video_gen list_models`,
    /// `video_gen ref2vid` auto-discovery, `comfyui models scope=video`).
    pub fn resolved_video(&self) -> Vec<String> {
        Self::normalize(self.video.as_deref(), DEFAULT_COMFYUI_VIDEO_MODEL_PREFIXES)
    }

    /// Resolved prefix list for `audio` models (`audio_gen list_models`,
    /// `comfyui models scope=audio`).
    pub fn resolved_audio(&self) -> Vec<String> {
        Self::normalize(self.audio.as_deref(), DEFAULT_COMFYUI_AUDIO_MODEL_PREFIXES)
    }

    /// Deduplicated union of all configured/default modality prefixes.
    pub fn all_resolved(&self) -> Vec<String> {
        let mut all = Vec::new();
        for p in self
            .resolved_image()
            .into_iter()
            .chain(self.resolved_video())
            .chain(self.resolved_audio())
        {
            if !all.iter().any(|e: &String| e.eq_ignore_ascii_case(&p)) {
                all.push(p);
            }
        }
        all
    }
}

/// Settings for connecting `comfyui`, `image_gen`, `video_gen`, and `audio_gen`
/// to a local or remote ComfyUI instance.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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
    /// Per-modality model path prefixes (`[comfyui.model_prefixes]`) used to
    /// isolate `image`, `video`, and `audio` models in `comfyui models` and
    /// `*_gen list_models` (as well as `video_gen ref2vid` UNET auto-discovery).
    /// Unset keys fall back to built-in preset prefixes; an explicit `[]`
    /// disables prefix filtering for that modality. Kept after all scalar keys
    /// so TOML serialization emits subtables last.
    #[serde(default, skip_serializing_if = "ComfyModelPrefixes::is_empty")]
    pub model_prefixes: ComfyModelPrefixes,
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
            .field("model_prefixes", &self.model_prefixes)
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
            model_prefixes: ComfyModelPrefixes::default(),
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
/// Tool working knowledge is first-class (opt-out) for all registered built-in
/// tools (except meta tools `knowledge` and `load_tools`): unconfigured tools
/// inherit [`ToolKnowledgeConfig::default()`] (defaulting to `[<tool_name>]`
/// collection), while declaring `[knowledge.tools.<tool>]` customizes its
/// bindings/flags or disables it cleanly with `enabled = false`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolKnowledgeConfig {
    /// Whether working knowledge is enabled for this tool. Defaults to `true`
    /// for all built-in tools; set `enabled = false` (e.g. in a profile
    /// override or `/knowledge -<tool>`) to opt a tool out cleanly.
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
    /// Default: `false`.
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

/// Static default configuration returned for registered built-in tools whose
/// `ToolMeta::NUDGE_ON_RECOVERY_BY_DEFAULT` is `true` and that do not have an
/// explicit `[knowledge.tools.<name>]` override.
static DEFAULT_TOOL_KNOWLEDGE_CONFIG: ToolKnowledgeConfig = ToolKnowledgeConfig {
    enabled: true,
    collections: Vec::new(),
    write_collection: None,
    brief_on_load: true,
    brief_on_use: false,
    inline_pinned: true,
    lookup_on_error: true,
    lookup_on_use: false,
    nudge_on_recovery: true,
    nudge_on_use: false,
    nudge_on_use_after: 1,
};

/// Static default configuration returned for routine/plumbing built-in tools
/// whose `ToolMeta::NUDGE_ON_RECOVERY_BY_DEFAULT` is `false` and that do not
/// have an explicit `[knowledge.tools.<name>]` override.
static DEFAULT_QUIET_TOOL_KNOWLEDGE_CONFIG: ToolKnowledgeConfig = ToolKnowledgeConfig {
    enabled: true,
    collections: Vec::new(),
    write_collection: None,
    brief_on_load: true,
    brief_on_use: false,
    inline_pinned: true,
    lookup_on_error: true,
    lookup_on_use: false,
    nudge_on_recovery: false,
    nudge_on_use: false,
    nudge_on_use_after: 1,
};

impl Default for ToolKnowledgeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            collections: Vec::new(),
            write_collection: None,
            brief_on_load: true,
            brief_on_use: false,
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

/// Default collection name for Archon's own general working knowledge.
pub const ARCHON_KNOWLEDGE_COLLECTION: &str = "archon";

/// General working knowledge configuration for Archon itself, declared under
/// `[knowledge.archon]`.
///
/// Mirrors [`ToolKnowledgeConfig`] for Archon as an always-loaded "virtual core
/// tool": pinned playbooks and an optional index of non-pinned source titles
/// are snapshotted at startup/session boundaries and injected into the system
/// prompt (`<archon_knowledge>`), and bound collections can participate in
/// cross-tool error fallback lookups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchonKnowledgeConfig {
    /// Whether Archon's general working knowledge is enabled. Default: `true`.
    pub enabled: bool,
    /// Knowledge collections bound to Archon itself. When empty, defaults to
    /// `["archon"]`.
    pub collections: Vec<String>,
    /// Target collection suggested when recording new general Archon lessons.
    /// Defaults to the first resolved collection when omitted or blank.
    pub write_collection: Option<String>,
    /// Inline full `pinned` playbook bodies directly inside `<archon_knowledge>`
    /// (degrading cleanly to a Markdown heading outline with a
    /// `knowledge(action: "get")` pointer when exceeding the model-aware byte
    /// budget). Default: `true`.
    pub inline_pinned: bool,
    /// Include a compact index of non-pinned source titles inside
    /// `<archon_knowledge>` so Archon knows what general lessons/notes exist
    /// without calling `knowledge(action: "list")`. Default: `true`.
    pub include_title_index: bool,
    /// Maximum number of non-pinned source titles listed in `<archon_knowledge>`.
    /// Clamped to at least `1` when rendering. Default: `30`.
    pub max_brief_sources: usize,
    /// Include Archon's general knowledge collections as fallback collections
    /// when any tool fails and error-hint lookup runs. Default: `true`.
    pub lookup_on_error: bool,
}

impl Default for ArchonKnowledgeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            collections: Vec::new(),
            write_collection: None,
            inline_pinned: true,
            include_title_index: true,
            max_brief_sources: crate::tools::knowledge::DEFAULT_MAX_ARCHON_BRIEF_SOURCES,
            lookup_on_error: true,
        }
    }
}

impl ArchonKnowledgeConfig {
    /// Resolves Archon's ordered, deduplicated general knowledge collections,
    /// falling back to `["archon"]` when `collections` is empty or blank.
    #[must_use]
    pub fn resolved_collections(&self) -> Vec<String> {
        let mut out = Vec::new();
        for col in &self.collections {
            let trimmed = col.trim();
            if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
        if out.is_empty() {
            out.push(ARCHON_KNOWLEDGE_COLLECTION.to_string());
        }
        out
    }

    /// Resolves Archon's target collection for general lessons, preferring an
    /// explicit non-blank `write_collection` and falling back to the first
    /// resolved collection.
    #[must_use]
    pub fn resolved_write_collection(&self) -> String {
        if let Some(col) = self
            .write_collection
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return col.to_string();
        }
        self.resolved_collections()
            .into_iter()
            .next()
            .unwrap_or_else(|| ARCHON_KNOWLEDGE_COLLECTION.to_string())
    }
}

/// Default ZONOS3 TTS server base URL when `[tts].server_url` is blank.
pub const DEFAULT_TTS_URL: &str = "http://127.0.0.1:1919";
/// Default voice / speaker ID or label sent as `speaker_embedding_id`.
pub const DEFAULT_TTS_VOICE: &str = "glow";
/// Default HTTP connect timeout in seconds for ZONOS3 requests.
pub const DEFAULT_TTS_CONNECT_TIMEOUT_SECS: u64 = 10;
/// Default HTTP request timeout in seconds for metadata calls (`/v2/speakers`,
/// `POST /v2/speakers`) and per-chunk streaming reads on `/v2/generate`.
pub const DEFAULT_TTS_REQUEST_TIMEOUT_SECS: u64 = 30;

/// Settings for connecting the `tts` tool to a local or remote ZONOS3 server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TtsSettings {
    /// Base URL of the ZONOS3 server (e.g. `"http://127.0.0.1:1919"` or
    /// `"http://10.0.0.15:1919"`). Blank falls back to [`DEFAULT_TTS_URL`].
    /// A per-call `server_url` argument takes precedence over this value.
    pub server_url: String,
    /// When `true`, allows `tts` to connect to private, loopback, and reserved
    /// IP addresses (e.g. `127.0.0.1`, `192.168.x.x`, Tailscale `100.64.0.0/10`)
    /// for the configured TTS origin without enabling `app.http_allow_private`
    /// globally. Default is `false` (matching `[comfyui]`).
    pub allow_private: bool,
    /// Default voice / speaker ID or label sent as `speaker_embedding_id` when
    /// no speaker source is passed per call. Defaults to `"glow"`.
    pub default_voice: String,
    /// Optional `X-TTS-Session-ID` header value for session-cached cloned voices.
    /// When blank, falls back to the active Archon session ID.
    pub session_id: String,
    /// Seconds of audio to buffer before starting playback (`>= 0.0`).
    /// Default is `0.0` (start immediately).
    pub prebuffer_secs: f64,
    /// Default pace steering applied when a `tts` call does not pass `pace`
    /// (`-3..3`, negative = slower, positive = faster). `0.0` leaves pace
    /// untouched (server default).
    pub default_pace: f64,
    /// HTTP connect timeout in seconds. `0` falls back to
    /// [`DEFAULT_TTS_CONNECT_TIMEOUT_SECS`]. Default is `10`.
    pub connect_timeout_secs: u64,
    /// HTTP timeout in seconds for metadata endpoints and streaming chunk reads.
    /// `0` falls back to [`DEFAULT_TTS_REQUEST_TIMEOUT_SECS`]. Default is `30`.
    pub request_timeout_secs: u64,
}

impl Default for TtsSettings {
    fn default() -> Self {
        Self {
            server_url: DEFAULT_TTS_URL.into(),
            allow_private: false,
            default_voice: DEFAULT_TTS_VOICE.into(),
            session_id: String::new(),
            prebuffer_secs: 0.0,
            default_pace: 0.0,
            connect_timeout_secs: DEFAULT_TTS_CONNECT_TIMEOUT_SECS,
            request_timeout_secs: DEFAULT_TTS_REQUEST_TIMEOUT_SECS,
        }
    }
}

impl TtsSettings {
    /// Returns the trimmed server URL, falling back to [`DEFAULT_TTS_URL`]
    /// when blank.
    pub fn resolved_server_url(&self) -> &str {
        let trimmed = self.server_url.trim();
        if trimmed.is_empty() {
            DEFAULT_TTS_URL
        } else {
            trimmed
        }
    }

    /// Effective connect timeout in seconds (`0` falls back to default).
    pub fn resolved_connect_timeout_secs(&self) -> u64 {
        if self.connect_timeout_secs == 0 {
            DEFAULT_TTS_CONNECT_TIMEOUT_SECS
        } else {
            self.connect_timeout_secs
        }
    }

    /// Effective request / stream-read timeout in seconds (`0` falls back to default).
    pub fn resolved_request_timeout_secs(&self) -> u64 {
        if self.request_timeout_secs == 0 {
            DEFAULT_TTS_REQUEST_TIMEOUT_SECS
        } else {
            self.request_timeout_secs
        }
    }
}

/// Default `speaches` (OpenAI-compatible Whisper) server base URL when
/// `[voice].server_url` is blank.
pub const DEFAULT_VOICE_URL: &str = "http://127.0.0.1:8000";
/// Default Whisper model ID sent to `speaches` on `/v1/audio/transcriptions`.
pub const DEFAULT_VOICE_MODEL: &str = "Systran/faster-whisper-large-v3-turbo";
/// Default BCP-47 language code for voice transcription (`"auto"` omits the field).
pub const DEFAULT_VOICE_LANGUAGE: &str = "en";
/// Default Earshot VAD speech probability threshold (`0.0..1.0`).
pub const DEFAULT_VOICE_VAD_THRESHOLD: f32 = 0.5;
/// Default silence hangover in milliseconds before ending an utterance.
pub const DEFAULT_VOICE_SILENCE_MS: u32 = 512;
/// Default HTTP connect timeout in seconds for `speaches` requests.
pub const DEFAULT_VOICE_CONNECT_TIMEOUT_SECS: u64 = 5;
/// Default HTTP request timeout in seconds for `speaches` transcription calls.
pub const DEFAULT_VOICE_REQUEST_TIMEOUT_SECS: u64 = 30;

/// Listening mode for voice capture sessions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoiceMode {
    /// Capture a single utterance, release the mic, and transcribe.
    #[default]
    Oneshot,
    /// Keep listening across utterances until explicitly stopped.
    Continuous,
}

/// Settings for built-in voice-to-text capture backed by a `speaches`
/// (formerly `faster-whisper-server`) OpenAI-compatible STT server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceSettings {
    /// Auto-start voice listening when the TUI launches. Default is `false`.
    pub enabled: bool,
    /// Base URL of the `speaches` server (e.g. `"http://127.0.0.1:8000"` or
    /// `"http://10.0.0.15:8000"`). Blank falls back to [`DEFAULT_VOICE_URL`].
    pub server_url: String,
    /// When `true`, allows connecting to private, loopback, and reserved IP
    /// addresses (e.g. `127.0.0.1`, `10.0.0.15`, `192.168.x.x`) for the
    /// configured `[voice].server_url` origin without enabling
    /// `app.http_allow_private` globally. Default is `true` because `speaches`
    /// is typically self-hosted on localhost or LAN.
    pub allow_private: bool,
    /// Optional Bearer API key for authenticated `speaches` or OpenAI-compatible
    /// STT endpoints. Blank sends no `Authorization` header.
    pub api_key: String,
    /// Model identifier sent in the `model` multipart field. Blank falls back
    /// to [`DEFAULT_VOICE_MODEL`].
    pub model: String,
    /// Target language (BCP-47, e.g. `"en"`, `"de"`, or `"auto"` to let Whisper
    /// auto-detect). Defaults to `"en"`.
    pub language: String,
    /// Default capture mode (`"oneshot"` or `"continuous"`).
    pub mode: VoiceMode,
    /// When `true`, auto-submit transcribed utterances when the TUI is idle
    /// instead of staging them in the prompt box for review. Default is `false`.
    pub submit: bool,
    /// Optional default skill name prepended as `@<skill>` to transcripts.
    pub skill: String,
    /// Earshot VAD probability threshold in `(0.0, 1.0)`. Defaults to `0.5`.
    pub vad_threshold: f32,
    /// Silence hangover in milliseconds before closing an utterance. Defaults
    /// to `512` ms (32 frames @ 16 ms/frame).
    pub silence_ms: u32,
    /// HTTP connect timeout in seconds (`0` falls back to default). Default is `5`.
    pub connect_timeout_secs: u64,
    /// HTTP request timeout in seconds (`0` falls back to default). Default is `30`.
    pub request_timeout_secs: u64,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            server_url: DEFAULT_VOICE_URL.into(),
            allow_private: true,
            api_key: String::new(),
            model: DEFAULT_VOICE_MODEL.into(),
            language: DEFAULT_VOICE_LANGUAGE.into(),
            mode: VoiceMode::Oneshot,
            submit: false,
            skill: String::new(),
            vad_threshold: DEFAULT_VOICE_VAD_THRESHOLD,
            silence_ms: DEFAULT_VOICE_SILENCE_MS,
            connect_timeout_secs: DEFAULT_VOICE_CONNECT_TIMEOUT_SECS,
            request_timeout_secs: DEFAULT_VOICE_REQUEST_TIMEOUT_SECS,
        }
    }
}

impl VoiceSettings {
    /// Returns the trimmed server URL, falling back to [`DEFAULT_VOICE_URL`]
    /// when blank.
    pub fn resolved_server_url(&self) -> &str {
        let trimmed = self.server_url.trim();
        if trimmed.is_empty() {
            DEFAULT_VOICE_URL
        } else {
            trimmed
        }
    }

    /// Returns the trimmed model ID, falling back to [`DEFAULT_VOICE_MODEL`]
    /// when blank.
    pub fn resolved_model(&self) -> &str {
        let trimmed = self.model.trim();
        if trimmed.is_empty() {
            DEFAULT_VOICE_MODEL
        } else {
            trimmed
        }
    }

    /// Returns `Some(lang)` for explicit BCP-47 languages, or `None` when blank
    /// or `"auto"` (telling `speaches` to auto-detect).
    pub fn resolved_language(&self) -> Option<&str> {
        let trimmed = self.language.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Returns the optional non-empty API key (trimmed).
    pub fn resolved_api_key(&self) -> Option<&str> {
        let trimmed = self.api_key.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Returns the optional non-empty default skill name (trimmed).
    pub fn resolved_skill(&self) -> Option<&str> {
        let trimmed = self.skill.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Returns a valid VAD probability threshold in `(0.0, 1.0)`.
    pub fn resolved_vad_threshold(&self) -> f32 {
        if self.vad_threshold.is_finite() && self.vad_threshold > 0.0 && self.vad_threshold < 1.0 {
            self.vad_threshold
        } else {
            DEFAULT_VOICE_VAD_THRESHOLD
        }
    }

    /// Converts `silence_ms` into 16 ms Earshot VAD frames (minimum 1 frame).
    pub fn resolved_silence_hangover_frames(&self) -> usize {
        let ms = if self.silence_ms == 0 {
            DEFAULT_VOICE_SILENCE_MS
        } else {
            self.silence_ms
        };
        (ms as usize).div_ceil(16).max(1)
    }

    /// Effective connect timeout in seconds (`0` falls back to default).
    pub fn resolved_connect_timeout_secs(&self) -> u64 {
        if self.connect_timeout_secs == 0 {
            DEFAULT_VOICE_CONNECT_TIMEOUT_SECS
        } else {
            self.connect_timeout_secs
        }
    }

    /// Effective request timeout in seconds (`0` falls back to default).
    pub fn resolved_request_timeout_secs(&self) -> u64 {
        if self.request_timeout_secs == 0 {
            DEFAULT_VOICE_REQUEST_TIMEOUT_SECS
        } else {
            self.request_timeout_secs
        }
    }
}

/// Default directory for local face-detection / recognition ONNX models.
pub const DEFAULT_FACE_MODEL_DIR: &str = "~/.local/share/archon/models/face";
/// Default SCRFD ONNX detector filename inside `face.model_dir` (from InsightFace `buffalo_l`).
pub const DEFAULT_FACE_DETECTOR_MODEL: &str = "det_10g.onnx";
/// Default ArcFace ONNX recognition filename inside `face.model_dir` (from InsightFace `buffalo_l`).
pub const DEFAULT_FACE_RECOGNIZER_MODEL: &str = "w600k_r50.onnx";
pub const DEFAULT_FACE_MIN_CONFIDENCE: f32 = 0.5;
pub const DEFAULT_FACE_NMS_IOU: f32 = 0.4;
pub const DEFAULT_FACE_INPUT_SIZE: u32 = 640;
pub const DEFAULT_FACE_SIMILARITY_THRESHOLD: f32 = 0.40;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FaceSettings {
    /// Directory storing ONNX models for the `face` tool (tilde expanded).
    pub model_dir: String,
    /// SCRFD ONNX detector filename (relative to `model_dir`) or absolute/tilde path.
    /// Defaults to `"det_10g.onnx"` (from InsightFace `buffalo_l`).
    pub detector_model: String,
    /// ArcFace ONNX recognizer filename (relative to `model_dir`) or absolute/tilde path.
    /// Defaults to `"w600k_r50.onnx"` (from InsightFace `buffalo_l`; `"w600k_mbf.onnx"` is also supported).
    pub recognizer_model: String,
    /// Default confidence threshold in `(0.0, 1.0]` for filtering face detections.
    pub min_confidence: f32,
    /// Default IoU threshold in `(0.0, 1.0]` for Non-Maximum Suppression.
    pub nms_iou: f32,
    /// Square detector input resolution (default `640`, snapped to a multiple of 32).
    pub input_size: u32,
    /// Default cosine similarity threshold in `(0.0, 1.0]` for identity matching (`compare`/`rank`/`cluster`).
    pub similarity_threshold: f32,
    /// Automatically download known InsightFace SCRFD/ArcFace models on first use when missing. Default is `true`.
    pub auto_download: bool,
    /// Enable SQLite caching of computed face detections & ArcFace embeddings for fast repeat scans. Default is `true`.
    pub cache_enabled: bool,
    /// Optional explicit SQLite cache path (tilde expanded). When empty, defaults to `<model_dir>/embeddings.db`.
    pub cache_db_path: String,
    /// Optional intra-op CPU thread count for ONNX Runtime (`None` = default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
}

impl Default for FaceSettings {
    fn default() -> Self {
        Self {
            model_dir: DEFAULT_FACE_MODEL_DIR.into(),
            detector_model: DEFAULT_FACE_DETECTOR_MODEL.into(),
            recognizer_model: DEFAULT_FACE_RECOGNIZER_MODEL.into(),
            min_confidence: DEFAULT_FACE_MIN_CONFIDENCE,
            nms_iou: DEFAULT_FACE_NMS_IOU,
            input_size: DEFAULT_FACE_INPUT_SIZE,
            similarity_threshold: DEFAULT_FACE_SIMILARITY_THRESHOLD,
            auto_download: true,
            cache_enabled: true,
            cache_db_path: String::new(),
            threads: None,
        }
    }
}

impl FaceSettings {
    /// Resolves `model_dir` (expanding `~`, falling back to `DEFAULT_FACE_MODEL_DIR`).
    pub fn resolved_model_dir(&self) -> PathBuf {
        let dir = self.model_dir.trim();
        if dir.is_empty() {
            expand_tilde(DEFAULT_FACE_MODEL_DIR)
        } else {
            expand_tilde(dir)
        }
    }

    /// Resolves the detector ONNX path (expanding `~`; relative filenames are
    /// joined under `model_dir`).
    pub fn resolved_detector_path(&self) -> PathBuf {
        let model = self.detector_model.trim();
        let raw = if model.is_empty() {
            DEFAULT_FACE_DETECTOR_MODEL
        } else {
            model
        };
        let expanded = expand_tilde(raw);
        if expanded.is_absolute() {
            expanded
        } else {
            self.resolved_model_dir().join(expanded)
        }
    }

    /// Resolves the ArcFace recognizer ONNX path (expanding `~`; relative
    /// filenames are joined under `model_dir`).
    pub fn resolved_recognizer_path(&self) -> PathBuf {
        let model = self.recognizer_model.trim();
        let raw = if model.is_empty() {
            DEFAULT_FACE_RECOGNIZER_MODEL
        } else {
            model
        };
        let expanded = expand_tilde(raw);
        if expanded.is_absolute() {
            expanded
        } else {
            self.resolved_model_dir().join(expanded)
        }
    }

    /// Resolves the SQLite embedding cache path (defaults to `<model_dir>/embeddings.db`).
    pub fn resolved_cache_db_path(&self) -> PathBuf {
        let custom = self.cache_db_path.trim();
        if custom.is_empty() {
            self.resolved_model_dir().join("embeddings.db")
        } else {
            expand_tilde(custom)
        }
    }

    pub fn effective_min_confidence(&self) -> f32 {
        if self.min_confidence.is_finite() {
            self.min_confidence.clamp(0.01, 0.99)
        } else {
            DEFAULT_FACE_MIN_CONFIDENCE
        }
    }

    pub fn effective_nms_iou(&self) -> f32 {
        if self.nms_iou.is_finite() {
            self.nms_iou.clamp(0.05, 0.99)
        } else {
            DEFAULT_FACE_NMS_IOU
        }
    }

    pub fn effective_similarity_threshold(&self) -> f32 {
        if self.similarity_threshold.is_finite() {
            self.similarity_threshold.clamp(0.05, 0.99)
        } else {
            DEFAULT_FACE_SIMILARITY_THRESHOLD
        }
    }

    /// Returns a positive multiple of 32 in `[128, 2048]` (required by SCRFD strides `[8, 16, 32]`).
    pub fn effective_input_size(&self) -> u32 {
        let s = if self.input_size == 0 {
            DEFAULT_FACE_INPUT_SIZE
        } else {
            self.input_size
        };
        let clamped = s.clamp(128, 2048);
        ((clamped + 16) / 32 * 32).max(128)
    }

    pub fn effective_threads(&self) -> usize {
        self.threads.unwrap_or(4).clamp(1, 64)
    }
}

/// Default directory for local BiRefNet segmentation ONNX models.
pub const DEFAULT_BIREFNET_MODEL_DIR: &str = "~/.local/share/archon/models/birefnet";
/// Default BiRefNet ONNX filename inside `birefnet.model_dir`
/// (official fp32 ONNX export of `ZhengPeng7/BiRefNet-V2-DIS5K`, ~1.25 GB).
pub const DEFAULT_BIREFNET_MODEL: &str = "birefnet-v2-dis5k.onnx";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BiRefNetSettings {
    /// Directory storing the BiRefNet ONNX model for `image_ops` background
    /// removal (tilde expanded).
    pub model_dir: String,
    /// BiRefNet ONNX filename (relative to `model_dir`) or absolute/tilde path.
    /// Defaults to `"birefnet-v2-dis5k.onnx"` (from `ZhengPeng7/BiRefNet-V2-DIS5K`).
    pub model: String,
    /// Automatically download the known BiRefNet ONNX model on first use when
    /// missing. Default is `true`.
    pub auto_download: bool,
    /// Optional intra-op CPU thread count for ONNX Runtime (`None` = default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
}

impl Default for BiRefNetSettings {
    fn default() -> Self {
        Self {
            model_dir: DEFAULT_BIREFNET_MODEL_DIR.into(),
            model: DEFAULT_BIREFNET_MODEL.into(),
            auto_download: true,
            threads: None,
        }
    }
}

impl BiRefNetSettings {
    /// Resolves `model_dir` (expanding `~`, falling back to `DEFAULT_BIREFNET_MODEL_DIR`).
    pub fn resolved_model_dir(&self) -> PathBuf {
        let dir = self.model_dir.trim();
        if dir.is_empty() {
            expand_tilde(DEFAULT_BIREFNET_MODEL_DIR)
        } else {
            expand_tilde(dir)
        }
    }

    /// Resolves the BiRefNet ONNX path (expanding `~`; relative filenames are
    /// joined under `model_dir`).
    pub fn resolved_model_path(&self) -> PathBuf {
        let model = self.model.trim();
        let raw = if model.is_empty() {
            DEFAULT_BIREFNET_MODEL
        } else {
            model
        };
        let expanded = expand_tilde(raw);
        if expanded.is_absolute() {
            expanded
        } else {
            self.resolved_model_dir().join(expanded)
        }
    }

    pub fn effective_threads(&self) -> usize {
        self.threads.unwrap_or(4).clamp(1, 64)
    }
}

/// Default directory for local SAM 2.1 segmentation ONNX models.
pub const DEFAULT_SEGMENT_MODEL_DIR: &str = "~/.local/share/archon/models/sam";
/// Default SAM 2.1 variant inside `segment.model_dir`
/// (`onnx-community/sam2.1-hiera-small-ONNX`, fp32, ~184 MB total).
pub const DEFAULT_SEGMENT_MODEL: &str = "sam2.1-hiera-small";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmentSettings {
    /// Root directory storing SAM 2.1 ONNX model variant folders (tilde expanded).
    pub model_dir: String,
    /// SAM 2.1 variant name (`"sam2.1-hiera-tiny"`, `"sam2.1-hiera-small"`,
    /// `"sam2.1-hiera-base-plus"`, or `*-int8` equivalents) or an absolute/tilde
    /// path to a custom directory containing `vision_encoder.onnx` and
    /// `prompt_encoder_mask_decoder.onnx`.
    pub model: String,
    /// Automatically download known SAM 2.1 ONNX models on first use when
    /// missing. Default is `true`.
    pub auto_download: bool,
    /// Optional intra-op CPU thread count for ONNX Runtime (`None` = default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
}

impl Default for SegmentSettings {
    fn default() -> Self {
        Self {
            model_dir: DEFAULT_SEGMENT_MODEL_DIR.into(),
            model: DEFAULT_SEGMENT_MODEL.into(),
            auto_download: true,
            threads: None,
        }
    }
}

impl SegmentSettings {
    /// Resolves `model_dir` (expanding `~`, falling back to `DEFAULT_SEGMENT_MODEL_DIR`).
    pub fn resolved_model_dir(&self) -> PathBuf {
        let dir = self.model_dir.trim();
        if dir.is_empty() {
            expand_tilde(DEFAULT_SEGMENT_MODEL_DIR)
        } else {
            expand_tilde(dir)
        }
    }

    /// Returns the trimmed model variant name (falling back to `DEFAULT_SEGMENT_MODEL`).
    pub fn effective_model_name(&self) -> &str {
        let m = self.model.trim();
        if m.is_empty() {
            DEFAULT_SEGMENT_MODEL
        } else {
            m
        }
    }

    /// Resolves the directory containing the variant's ONNX files (expanding `~`;
    /// relative variant names are joined under `model_dir`).
    pub fn resolved_variant_dir(&self) -> PathBuf {
        let raw = self.effective_model_name();
        let expanded = expand_tilde(raw);
        if expanded.is_absolute() {
            expanded
        } else {
            self.resolved_model_dir().join(expanded)
        }
    }

    pub fn effective_threads(&self) -> usize {
        self.threads.unwrap_or(4).clamp(1, 64)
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
    /// When `true`, all registered built-in tools participate with default
    /// settings unless explicitly disabled or overridden under
    /// `[knowledge.tools.<name>]`. Default: `true`.
    pub tool_knowledge: bool,
    /// Maximum combined byte budget for pinned playbooks inlined into
    /// `<tool_playbooks>` or a `load_tools` / first-use brief. Dynamically
    /// scaled down to at most `max_tool_output_size / 2` on smaller-context
    /// models. Default: `32768` (32 KiB).
    pub max_pinned_brief_bytes: usize,
    /// Maximum number of source titles listed in a `load_tools` / first-use
    /// working-knowledge brief. Clamped to at least `1` when rendering.
    /// Default: `50`.
    pub max_tool_brief_sources: usize,
    /// Optional per-tool working knowledge overrides keyed by tool name
    /// (e.g. `[knowledge.tools.image_gen]`). Unconfigured built-in tools
    /// automatically use [`ToolKnowledgeConfig::default()`].
    pub tools: BTreeMap<String, ToolKnowledgeConfig>,
    /// General working knowledge configuration for Archon itself
    /// (`[knowledge.archon]`).
    pub archon: ArchonKnowledgeConfig,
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
            max_tool_brief_sources: crate::tools::knowledge::DEFAULT_MAX_TOOL_BRIEF_SOURCES,
            tools: BTreeMap::new(),
            archon: ArchonKnowledgeConfig::default(),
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
    /// is explicitly disabled (`enabled = false`), unknown, or a meta/knowledge
    /// tool (`knowledge`, `load_tools`) that must not self-bind.
    ///
    /// Registered built-in tools without an explicit `[knowledge.tools.<name>]`
    /// entry inherit default opt-out working-knowledge settings (with
    /// `nudge_on_recovery` governed by
    /// `ToolMeta::NUDGE_ON_RECOVERY_BY_DEFAULT`).
    #[must_use]
    pub fn tool_config(&self, tool_name: &str) -> Option<&ToolKnowledgeConfig> {
        if !self.tool_knowledge {
            return None;
        }
        let trimmed = tool_name.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case(
                <crate::tools::knowledge::Tool as crate::tools::ToolMeta>::NAME,
            )
            || trimmed.eq_ignore_ascii_case(crate::tools::LOAD_TOOLS_NAME)
        {
            return None;
        }
        if let Some(cfg) = self.configured_tool_entry(trimmed) {
            return cfg.enabled.then_some(cfg);
        }
        if crate::tools::ALL_TOOL_NAMES
            .iter()
            .any(|&name| name.eq_ignore_ascii_case(trimmed))
        {
            return Some(
                if crate::tools::tool_nudge_on_recovery_by_default(trimmed) {
                    &DEFAULT_TOOL_KNOWLEDGE_CONFIG
                } else {
                    &DEFAULT_QUIET_TOOL_KNOWLEDGE_CONFIG
                },
            );
        }
        None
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

    /// Returns Archon's active general working-knowledge config, or `None`
    /// when working knowledge is globally disabled or `[knowledge.archon]`
    /// is disabled.
    #[must_use]
    pub fn archon_config(&self) -> Option<&ArchonKnowledgeConfig> {
        (self.tool_knowledge && self.archon.enabled).then_some(&self.archon)
    }

    /// Resolves the ordered, deduplicated general knowledge collections bound
    /// to Archon itself, or an empty `Vec` when Archon general knowledge is
    /// inactive.
    #[must_use]
    pub fn resolved_archon_collections(&self) -> Vec<String> {
        let Some(cfg) = self.archon_config() else {
            return Vec::new();
        };
        cfg.resolved_collections()
    }

    /// Resolves Archon's general knowledge collections eligible for cross-tool
    /// error-hint fallback lookups.
    #[must_use]
    pub fn resolved_archon_error_collections(&self) -> Vec<String> {
        let Some(cfg) = self.archon_config() else {
            return Vec::new();
        };
        if !cfg.lookup_on_error {
            return Vec::new();
        }
        cfg.resolved_collections()
    }

    /// Returns `true` when `collection` is bound to Archon's active general
    /// working knowledge.
    #[must_use]
    pub fn is_collection_bound_to_archon(&self, collection: &str) -> bool {
        let target = collection.trim();
        !target.is_empty()
            && self
                .resolved_archon_collections()
                .iter()
                .any(|c| c == target)
    }

    /// Returns `true` when error-hint lookup is eligible to run for `tool_name`
    /// (respecting `tool_knowledge`, meta-tool exclusions, and explicit
    /// per-tool opt-out, while allowing skill or Archon fallback collections).
    #[must_use]
    pub fn should_lookup_error_for_tool(
        &self,
        tool_name: &str,
        has_extra_collections: bool,
    ) -> bool {
        if !self.tool_knowledge {
            return false;
        }
        let trimmed = tool_name.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case(
                <crate::tools::knowledge::Tool as crate::tools::ToolMeta>::NAME,
            )
            || trimmed.eq_ignore_ascii_case(crate::tools::LOAD_TOOLS_NAME)
        {
            return false;
        }
        if let Some(entry) = self.configured_tool_entry(trimmed) {
            return entry.enabled && entry.lookup_on_error;
        }
        self.tool_config(trimmed).is_some_and(|c| c.lookup_on_error)
            || has_extra_collections
            || !self.resolved_archon_error_collections().is_empty()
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
    /// Maximum number of entries retained in the shared cross-session prompt
    /// history table in `archon.db`. Set to `0` to disable persistence.
    /// Default is `1000`.
    pub prompt_history_limit: usize,
    /// Model-initiated tools whose executed calls are appended to the active
    /// session's in-memory prompt history as repeatable `:tool ...` commands
    /// (so `Up` + `Enter` in the prompt box can re-run or tweak them).
    /// Supports concrete tool names, `@group` references, `"*"`, and
    /// left-to-right `!` negations (e.g. `["image_gen", "video_gen"]` or
    /// `["@media"]`). Entries are kept session-only and are not persisted to
    /// `archon.db` unless you manually submit them. Default is empty.
    pub tool_history_tools: Vec<String>,
    pub skills_dir: String,
    /// Optional default compaction-guide skill name used by `/compact` when no
    /// explicit `@name` is given (e.g. `compact_skill = "compact"`).
    pub compact_skill: Option<String>,
    /// When `true` (default), the floating completion popover appears above the
    /// prompt while typing matching `/`, `:`, `::`, `@`, or media (`i#`/`v#`)
    /// triggers. Set to `false` to disable the popover; the 1-line signature
    /// bar and fish-style history ghost still work.
    pub completion_popover: bool,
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
    /// When `true`, enables debug-only features (e.g. writing the latest
    /// user-initiated turn's wire payload to `<history_dir>/logs/last_payload.json`
    /// and the latest failing stream's diagnostics + payload to
    /// `<history_dir>/logs/last_error_payload.json`).
    /// Also enabled automatically when `RUST_LOG=debug`. Default is `false`.
    pub debug: bool,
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
    /// Tools available to the model. Supports concrete tool names, `@group`
    /// references, `"*"`, and left-to-right `!` negations (`!tool`, `!@group`,
    /// `!*`). A negation-only list (e.g. `["!browser"]`) starts from the
    /// default enabled toolset (all built-in tools except opt-in tools like
    /// `process_runner`) and subtracts the negated entries.
    pub enabled_tools: Vec<String>,
    /// Tools whose full JSON schemas are eagerly included on every turn.
    /// Other tools in `enabled_tools` are exposed via `<deferred_tools>` and
    /// activated on demand with `load_tools`. Supports `@group` entries, `"*"`,
    /// and `!` negations (a negation-only list starts from `DEFAULT_CORE_TOOLS`).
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
    /// Extra directories (absolute or `~/...`) that read tools (`read_file`,
    /// `search`, `repo_map`, `fs:list`, `sqlite`, `knowledge:ingest`, media
    /// inputs, read-only `git`/`cargo`/`lua`) may read, in addition to the
    /// current working directory and `write_roots`. Entries that do not
    /// resolve to an existing directory are ignored, but listed in rejection
    /// messages (e.g. `~/.cargo/registry/src` does not exist until the first
    /// dependency fetch). Default is empty.
    ///
    /// Example: `read_roots = ["~/.cargo/registry/src"]`
    pub read_roots: Vec<String>,
    /// Extra directories (absolute or `~/...`) that write tools (`create_file`,
    /// `edit_file`, `fs`, media/download outputs, `git`, `cargo`, `lua`,
    /// `process_runner`) may modify, in addition to the current working
    /// directory. Entries in `write_roots` automatically grant read access too.
    /// Default is empty.
    ///
    /// Example: `write_roots = ["~/projects", "/tmp"]`
    #[serde(default)]
    pub write_roots: Vec<String>,
    /// Directory where explicitly saved media (via `/save`, the Context modal,
    /// right-click, or the `save_media` tool) are copied under `images/`,
    /// `videos/`, and `audio/` subdirectories. Blank (default) resolves to
    /// `$XDG_DATA_HOME/archon/output` or `~/.local/share/archon/output`.
    /// Supports `~/...` and `$VAR` expansion; relative paths are resolved
    /// against the active workspace root.
    #[serde(default)]
    pub media_save_dir: String,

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
    /// Maximum edge length in pixels when downscaling images before sending
    /// them to the main LLM on vision turns (default: `1280`; `0` sends
    /// original dimensions). Full-resolution files are always preserved on
    /// disk for tools (`image_gen`, `image_ops`, `video_gen`, `clipboard`).
    pub vision_max_dim: u32,
    /// Maximum number of recent user turns whose raw inline image bytes are
    /// hydrated into each LLM request (default: `4`; `0` = unlimited). Older
    /// image-bearing turns stay intact in chat history/SQLite, while the wire
    /// payload replaces their raw bytes with a compact `i#N` metadata stub so
    /// the model can still inspect or edit them via tools on demand.
    pub max_inline_image_turns: usize,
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

/// Built-in default `app.core_tools` list.
pub const DEFAULT_CORE_TOOLS: &[&str] = &[
    "ask_user",
    "read_file",
    "edit_file",
    "create_file",
    "search",
    "repo_map",
    "plan",
    "knowledge",
];

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            default_model: "qwen3.8:27b".into(),
            max_msg_lines: 25,
            history_dir: "~/.local/share/archon/sessions".into(),
            prompt_history_limit: 1000,
            tool_history_tools: Vec::new(),
            skills_dir: "~/.config/archon/skills".into(),
            compact_skill: None,
            completion_popover: true,
            auto_compact: true,
            auto_compact_threshold: 0.75,
            auto_compact_cooldown_turns: 5,
            compact_preserve_tool_results: true,
            compact_recent_tool_keep: 3,
            compact_state_anchor: true,
            auto_compact_snapshot: true,
            debug: false,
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
            core_tools: DEFAULT_CORE_TOOLS
                .iter()
                .map(|&s| String::from(s))
                .collect(),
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
                "image_gen:list_models",
                "video_gen:list_models",
                "video_ops:info",
                "audio_ops:info",
                "audio_gen:list_models",
                "tts:list_speakers",
                "tts:list_presets",
                "tts:stop",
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
            write_roots: Vec::new(),
            media_save_dir: String::new(),
            http_allowed_cidrs: Vec::new(),
            plan_autoloop: true,
            plan_autoloop_max_turns: 25,
            workflow_max_iterations: 5,
            plan_show_all: false,
            memory_include_date: true,
            vision_model: None,
            vision_max_dim: crate::attachments::DEFAULT_VISION_MAX_DIM,
            max_inline_image_turns: 4,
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
            memory: Memory::default(),
            browser: BrowserSettings::default(),
            comfyui: ComfyUiSettings::default(),
            tts: TtsSettings::default(),
            voice: VoiceSettings::default(),
            face: FaceSettings::default(),
            birefnet: BiRefNetSettings::default(),
            segment: SegmentSettings::default(),
            knowledge: KnowledgeSettings::default(),
            knowledge_collections: Vec::new(),
            tool_playbooks: BTreeMap::new(),
            archon_knowledge: None,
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
            profile_name: None,
            cli_model_override: false,
            cli_allowed_tools: None,
        }
    }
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

fn strip_matching_quotes(s: &str) -> &str {
    s.strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .or_else(|| {
            s.strip_prefix('\'')
                .and_then(|inner| inner.strip_suffix('\''))
        })
        .unwrap_or(s)
}

/// Resolves a `/cd` directory target (with tilde expansion or relative
/// resolution against `current_dir`) into a canonicalized existing directory.
pub fn resolve_cd_target(target: &str, current_dir: &Path) -> Result<PathBuf> {
    let trimmed = strip_matching_quotes(target.trim()).trim();
    if trimmed.is_empty() {
        bail!("Target directory cannot be empty.");
    }
    let expanded = expand_tilde(trimmed);
    let candidate = if expanded.is_absolute() {
        expanded
    } else {
        current_dir.join(expanded)
    };
    let canon = dunce::canonicalize(&candidate)
        .with_context(|| format!("Directory does not exist: '{trimmed}'"))?;
    if !canon.is_dir() {
        bail!("Path is not a directory: '{}'", canon.display());
    }
    Ok(canon)
}

fn tool_spec_matches_single(
    spec: &str,
    tool_name: &str,
    custom_groups: &BTreeMap<String, Vec<String>>,
) -> bool {
    if spec == "*" || spec.eq_ignore_ascii_case(tool_name) {
        return true;
    }
    if let Some(group_key) = spec.strip_prefix('@') {
        return crate::tools::resolve_tool_group(group_key, custom_groups)
            .is_some_and(|members| members.iter().any(|m| m.eq_ignore_ascii_case(tool_name)));
    }
    false
}

/// Evaluates whether `tool_name` is selected by `list`, honoring `"*"`,
/// `@group` entries, and left-to-right `!` negations (`!tool`, `!@group`, `!*`).
///
/// When `list` contains only valid `!` negations (no positive entries),
/// evaluation starts from `default_if_negation_only` instead of `false`.
pub fn tool_list_contains_with_default(
    list: &[String],
    tool_name: &str,
    custom_groups: &BTreeMap<String, Vec<String>>,
    default_if_negation_only: bool,
) -> bool {
    let mut has_positive = false;
    let mut has_negation = false;
    for raw in list {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('!') {
            if !rest.trim().is_empty() {
                has_negation = true;
            }
        } else {
            has_positive = true;
        }
    }

    let mut matched = if !has_positive && has_negation {
        default_if_negation_only
    } else {
        false
    };

    for raw in list {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('!') {
            let target = rest.trim();
            if !target.is_empty() && tool_spec_matches_single(target, tool_name, custom_groups) {
                matched = false;
            }
        } else if tool_spec_matches_single(trimmed, tool_name, custom_groups) {
            matched = true;
        }
    }

    matched
}

/// Returns true if `tool_name` is selected by `list`, honoring `"*"`, `@group`
/// entries, and left-to-right `!` negations (`!tool`, `!@group`, `!*`).
pub fn tool_list_contains(
    list: &[String],
    tool_name: &str,
    custom_groups: &BTreeMap<String, Vec<String>>,
) -> bool {
    tool_list_contains_with_default(list, tool_name, custom_groups, false)
}

/// Validates a tool specification list that may contain `!` negations,
/// returning `Err(unknown_entries)` for bare `"!"`, unknown tool names, or
/// unresolved `@group` references.
fn validate_tool_spec_list_with_negations(
    specs: &[String],
    custom_groups: &BTreeMap<String, Vec<String>>,
) -> Result<Vec<String>, Vec<String>> {
    let mut targets = Vec::new();
    let mut unknown = Vec::new();
    for raw in specs {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('!') {
            let target = rest.trim();
            if target.is_empty() {
                if !unknown.iter().any(|u| u == "!") {
                    unknown.push("!".to_string());
                }
            } else {
                targets.push(target.to_string());
            }
        } else {
            targets.push(trimmed.to_string());
        }
    }

    match crate::tools::expand_tool_spec_checked(&targets, custom_groups) {
        Ok(expanded) if unknown.is_empty() => Ok(expanded),
        Ok(_) => Err(unknown),
        Err(bad) => {
            for entry in bad {
                if !unknown.iter().any(|u| u == &entry) {
                    unknown.push(entry);
                }
            }
            Err(unknown)
        }
    }
}

impl Config {
    pub fn set_cli_model_override(&mut self) {
        self.cli_model_override = true;
    }

    /// Validates `--allowed-tools` entries (including `!` negations) against
    /// built-in tools and custom `[tool_groups]`.
    pub fn validate_allowed_tools(&self, allowed: &[String]) -> Result<()> {
        if let Err(unknown) = validate_tool_spec_list_with_negations(allowed, &self.tool_groups) {
            bail!(
                "Unknown tool/group(s) in --allowed-tools: {}. {}",
                unknown.join(", "),
                crate::tools::format_valid_tools_and_groups(&self.tool_groups)
            );
        }
        Ok(())
    }

    /// Returns `@group` entries in `enabled_tools`, `core_tools`, or
    /// `tool_history_tools` (including negated `!@group` entries) that do not
    /// resolve against the current `[tool_groups]` definitions.
    ///
    /// An empty result means all group references are valid (or no groups are used).
    pub fn unresolved_group_refs(&self) -> Vec<String> {
        let mut unknown = Vec::new();
        for list in [
            &self.app.enabled_tools,
            &self.app.core_tools,
            &self.app.tool_history_tools,
        ] {
            if let Err(entries) = validate_tool_spec_list_with_negations(list, &self.tool_groups) {
                for e in entries {
                    if e.starts_with('@') && !unknown.iter().any(|u| u == &e) {
                        unknown.push(e);
                    }
                }
            }
        }
        unknown
    }

    /// Returns unrecognized non-`@group` tool entries in `enabled_tools`,
    /// `core_tools`, or `tool_history_tools` (e.g. typos like `!browsre` or a bare `!`).
    #[must_use]
    pub fn unresolved_tool_names(&self) -> Vec<String> {
        let mut unknown = Vec::new();
        for list in [
            &self.app.enabled_tools,
            &self.app.core_tools,
            &self.app.tool_history_tools,
        ] {
            if let Err(entries) = validate_tool_spec_list_with_negations(list, &self.tool_groups) {
                for e in entries {
                    if !e.starts_with('@') && !unknown.iter().any(|u| u == &e) {
                        unknown.push(e);
                    }
                }
            }
        }
        unknown
    }

    /// Returns `true` when executed model calls to `tool_name` should be added
    /// to the active session's in-memory prompt history as repeatable `:tool`
    /// commands (configured via `app.tool_history_tools`).
    #[must_use]
    pub fn records_tool_in_history(&self, tool_name: &str) -> bool {
        if self.app.tool_history_tools.is_empty() {
            return false;
        }
        tool_list_contains(&self.app.tool_history_tools, tool_name, &self.tool_groups)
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
        self.app.enabled_tools = crate::tools::ALL_TOOL_NAMES
            .iter()
            .copied()
            .filter(|&tool| {
                crate::tools::is_tool_enabled(tool, self)
                    && tool_list_contains_with_default(allowed, tool, &self.tool_groups, true)
            })
            .map(String::from)
            .collect();
    }

    pub fn effective_memory(&self) -> Memory {
        self.memory.clone()
    }

    #[cfg(test)]
    pub fn reload_knowledge_collections(&mut self) {
        if self.knowledge.prompt_collections {
            self.knowledge_collections =
                crate::tools::knowledge::load_collection_catalog(&self.knowledge);
        } else {
            self.knowledge_collections.clear();
        }
        self.tool_playbooks =
            crate::tools::knowledge::load_tool_playbooks_snapshot(&self.knowledge);
        self.archon_knowledge =
            crate::tools::knowledge::load_archon_knowledge_snapshot(&self.knowledge);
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

    pub fn load(base_path: impl AsRef<Path>, cwd: impl AsRef<Path>) -> (Self, Option<String>) {
        Self::load_with_profile(base_path, cwd, None)
    }

    /// Like [`Self::load`], but when `profile_path` is `Some`, that profile config
    /// file is layered between the base `config.toml` and `ARCHON_*` env vars:
    /// `defaults -> config.toml -> profile -> ARCHON_* env`.
    ///
    /// If `profile_path` fails to parse or does not exist, it is ignored
    /// and a warning is returned.
    pub fn load_with_profile(
        base_path: impl AsRef<Path>,
        cwd: impl AsRef<Path>,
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

        let mem_path = global_memory_path();
        if !mem_path.exists() {
            let _ = save_memory_file(&mem_path, &Memory::default());
        }

        let canon_cwd =
            dunce::canonicalize(cwd.as_ref()).unwrap_or_else(|_| cwd.as_ref().to_path_buf());
        let canon_cwd_str = canon_cwd.to_string_lossy().into_owned();

        let mut profile_err: Option<String> = None;
        let mut active_profile_name: Option<String> = None;
        let mut base_figment =
            Figment::from(Serialized::defaults(Self::default())).merge(Toml::file(base_path));
        let base_extracted = base_figment.extract::<Self>();
        let base_ok = base_extracted.is_ok();
        let base_comfyui_url = base_extracted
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
                        if base_ok {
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

        let (mut cfg, figment_err) = match base_figment
            .merge(Env::prefixed("ARCHON_"))
            .extract::<Self>()
        {
            Ok(mut cfg) => {
                // Prevent cross-origin credential inheritance when a profile
                // overrides `comfyui.server_url` without explicitly specifying
                // replacement credentials for the new origin.
                let profile_changed_origin = matches!(
                    (&base_comfyui_url, &after_profile_comfyui_url, &profile_comfyui_meta),
                    (Some(base_url), Some(prof_url), Some(meta))
                        if meta.has_server_url && !comfyui_urls_same_origin(base_url, prof_url)
                );
                if profile_changed_origin && let Some(ref prof_meta) = profile_comfyui_meta {
                    if !prof_meta.has_api_key {
                        cfg.comfyui.api_key.clear();
                    }
                    cfg.comfyui
                        .headers
                        .retain(|k, _| prof_meta.header_keys.contains(k));
                }

                cfg.profile_name = active_profile_name;
                if cfg.workspace.as_deref().is_none_or(|s| s.trim().is_empty()) {
                    cfg.workspace = Some(canon_cwd_str);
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
                    workspace: Some(canon_cwd_str),
                    ..Self::default()
                },
                Some(if !base_ok {
                    format!("Config error in '{}': {e}", base_path.display())
                } else {
                    format!("Config error: {e}")
                }),
            ),
        };

        let err_parts: Vec<String> = [figment_err, profile_err].into_iter().flatten().collect();
        let err = (!err_parts.is_empty()).then(|| err_parts.join("; "));

        cfg.memory = load_memory();
        if cfg.knowledge.prompt_collections {
            cfg.knowledge_collections =
                crate::tools::knowledge::load_collection_catalog(&cfg.knowledge);
        }
        cfg.tool_playbooks = crate::tools::knowledge::load_tool_playbooks_snapshot(&cfg.knowledge);
        cfg.archon_knowledge =
            crate::tools::knowledge::load_archon_knowledge_snapshot(&cfg.knowledge);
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
        assert_eq!(settings.max_tool_brief_sources, 50);
        assert!(settings.tools.is_empty());

        let from_partial: KnowledgeSettings = toml::from_str(
            "chunk_chars = 1000\nmax_pinned_brief_bytes = 16384\nmax_tool_brief_sources = 12\n",
        )
        .unwrap();
        assert!(from_partial.prompt_collections);
        assert!(from_partial.tool_knowledge);
        assert_eq!(from_partial.chunk_chars, 1000);
        assert_eq!(from_partial.max_pinned_brief_bytes, 16_384);
        assert_eq!(from_partial.max_tool_brief_sources, 12);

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

        // Unconfigured registered built-in tools inherit default opt-out config;
        // routine plumbing tools (`read_file`) default `nudge_on_recovery` to
        // `false`, while domain/external tools (`git`) default it to `true`.
        let rf = settings.tool_config("read_file").unwrap();
        assert_eq!(
            rf,
            &ToolKnowledgeConfig {
                nudge_on_recovery: false,
                ..ToolKnowledgeConfig::default()
            }
        );
        assert!(settings.configured_tool_entry("read_file").is_none());
        assert_eq!(
            settings.resolved_tool_collections("read_file"),
            vec!["read_file"]
        );
        assert_eq!(
            settings
                .resolved_tool_write_collection("read_file")
                .as_deref(),
            Some("read_file")
        );
        let git = settings.tool_config("git").unwrap();
        assert_eq!(git, &ToolKnowledgeConfig::default());
        assert!(git.nudge_on_recovery);
        assert!(settings.configured_tool_entry("git").is_none());

        // Unknown / unregistered tool names return None.
        assert!(settings.tool_config("not_a_real_tool").is_none());
        assert!(
            settings
                .resolved_tool_collections("not_a_real_tool")
                .is_empty()
        );
        assert!(
            settings
                .resolved_tool_write_collection("not_a_real_tool")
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
                && !ig.brief_on_use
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
    fn knowledge_tool_bindings_merge_with_profile_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        let cwd = tmp.path().join("myproj");
        std::fs::create_dir_all(&cwd).unwrap();
        let base_path = tmp.path().join("config.toml");
        let profile_path = tmp.path().join("dev.toml");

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

        std::fs::write(
            &profile_path,
            r#"
[knowledge.tools.browser]
enabled = false

[knowledge.tools.sqlite]
collections = ["db-notes"]
"#,
        )
        .unwrap();

        let (cfg, err) = Config::load_with_profile(&base_path, &cwd, Some(&profile_path));
        assert!(err.is_none(), "unexpected config error: {err:?}");
        assert!(cfg.knowledge.tool_config("cargo").is_some());
        assert!(cfg.knowledge.tool_config("browser").is_none());
        assert_eq!(
            cfg.knowledge.resolved_tool_collections("sqlite"),
            vec!["db-notes"]
        );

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

[comfyui.model_prefixes]
image = ["krea2/", "flux/"]
video = []

[comfyui.headers]
CF-Access-Client-Id = "abc"
"#,
        )
        .unwrap();
        assert_eq!(
            partial.comfyui.model_prefixes.resolved_image(),
            vec!["krea2/", "flux/"]
        );
        assert!(partial.comfyui.model_prefixes.resolved_video().is_empty());
        assert_eq!(
            partial.comfyui.model_prefixes.resolved_audio(),
            vec!["yue2/"]
        );
        assert_eq!(
            def.model_prefixes.resolved_image(),
            vec!["krea2/", "qwen_image/", "moss_image/", "seedvr2/"]
        );
        assert_eq!(def.model_prefixes.resolved_video(), vec!["minimax_h3/"]);
        assert_eq!(def.model_prefixes.resolved_audio(), vec!["yue2/"]);

        // Unknown keys under [comfyui] fail loudly instead of being silently ignored.
        let unknown_key_err = toml::from_str::<Config>(
            r#"
[comfyui]
image_model_prefixes = ["krea2/"]
"#,
        )
        .unwrap_err();
        assert!(
            unknown_key_err.to_string().contains("image_model_prefixes"),
            "unexpected error: {unknown_key_err}"
        );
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
            model_prefixes: ComfyModelPrefixes::default(),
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
    fn unresolved_group_refs_and_tool_names_handle_negations() {
        let mut cfg = Config::default();
        cfg.tool_groups
            .insert("media".into(), vec!["image_gen".into(), "video_gen".into()]);
        cfg.app.enabled_tools = vec![
            "*".into(),
            "!@media".into(),
            "!@missing".into(),
            "!browsre".into(),
            "!".into(),
        ];
        cfg.app.core_tools = vec!["!plan".into()];

        assert_eq!(cfg.unresolved_group_refs(), vec!["@missing".to_string()]);
        assert_eq!(
            cfg.unresolved_tool_names(),
            vec!["!".to_string(), "browsre".to_string()]
        );

        cfg.app.enabled_tools = vec!["!@media".into(), "!browser".into()];
        assert!(cfg.unresolved_group_refs().is_empty());
        assert!(cfg.unresolved_tool_names().is_empty());
    }

    #[test]
    fn enabled_tools_negation_semantics() {
        let mut cfg = Config::default();
        cfg.tool_groups.insert(
            "media".into(),
            vec!["image_gen".into(), "video_gen".into(), "image_ops".into()],
        );
        cfg.tool_groups.insert(
            "code".into(),
            vec!["read_file".into(), "edit_file".into(), "search".into()],
        );

        // Negation-only: starts from default enabled set (excludes OPT_IN_TOOLS) and subtracts.
        cfg.app.enabled_tools = vec!["!browser".into(), "!@media".into()];
        assert!(crate::tools::is_tool_enabled("read_file", &cfg));
        assert!(!crate::tools::is_tool_enabled("browser", &cfg));
        assert!(!crate::tools::is_tool_enabled("image_gen", &cfg));
        assert!(!crate::tools::is_tool_enabled("video_gen", &cfg));
        assert!(!crate::tools::is_tool_enabled("image_ops", &cfg));
        assert!(
            !crate::tools::is_tool_enabled("process_runner", &cfg),
            "negation-only enabled_tools must keep opt-in tools disabled"
        );
        assert!(
            !crate::tools::is_tool_enabled("not_a_real_tool", &cfg),
            "negation-only enabled_tools must not match unknown tool names"
        );

        // Wildcard + negation: explicitly enables everything (including opt-in) minus negated entries.
        cfg.app.enabled_tools = vec!["*".into(), "!@media".into(), "image_ops".into()];
        assert!(crate::tools::is_tool_enabled("read_file", &cfg));
        assert!(crate::tools::is_tool_enabled("process_runner", &cfg));
        assert!(!crate::tools::is_tool_enabled("image_gen", &cfg));
        assert!(!crate::tools::is_tool_enabled("video_gen", &cfg));
        assert!(
            crate::tools::is_tool_enabled("image_ops", &cfg),
            "later positive entry re-enables a tool excluded by an earlier group negation"
        );

        // Positive group + negation.
        cfg.app.enabled_tools = vec!["@code".into(), "!edit_file".into()];
        assert!(crate::tools::is_tool_enabled("read_file", &cfg));
        assert!(crate::tools::is_tool_enabled("search", &cfg));
        assert!(!crate::tools::is_tool_enabled("edit_file", &cfg));
        assert!(!crate::tools::is_tool_enabled("browser", &cfg));

        // Empty list and bare `!` enable nothing.
        cfg.app.enabled_tools = vec![];
        assert!(!crate::tools::is_tool_enabled("read_file", &cfg));
        cfg.app.enabled_tools = vec!["!".into()];
        assert!(!crate::tools::is_tool_enabled("read_file", &cfg));
        cfg.app.enabled_tools = vec!["*".into(), "!*".into()];
        assert!(!crate::tools::is_tool_enabled("read_file", &cfg));
    }

    #[test]
    fn core_tools_negation_semantics() {
        let mut cfg = Config::default();

        // Negation-only core_tools starts from DEFAULT_CORE_TOOLS.
        cfg.app.core_tools = vec!["!plan".into()];
        assert!(crate::tools::is_core_tool("read_file", &cfg));
        assert!(crate::tools::is_core_tool("ask_user", &cfg));
        assert!(!crate::tools::is_core_tool("plan", &cfg));
        assert!(!crate::tools::is_core_tool("browser", &cfg));

        // Wildcard + negation on core_tools.
        cfg.app.core_tools = vec!["*".into(), "!browser".into()];
        assert!(crate::tools::is_core_tool("git", &cfg));
        assert!(!crate::tools::is_core_tool("browser", &cfg));
    }

    #[test]
    fn restrict_enabled_tools_and_validate_allowed_tools_handle_negations() {
        let mut cfg = Config::default();
        cfg.tool_groups
            .insert("media".into(), vec!["image_gen".into(), "video_gen".into()]);

        // Validation accepts !tool, !@group, !* and rejects bare ! or unknown targets.
        assert!(
            cfg.validate_allowed_tools(&["!browser".into(), "!@media".into()])
                .is_ok()
        );
        assert!(
            cfg.validate_allowed_tools(&["*".into(), "!browser".into()])
                .is_ok()
        );
        assert!(cfg.validate_allowed_tools(&["!".into()]).is_err());
        assert!(
            cfg.validate_allowed_tools(&["!nonexistent".into()])
                .is_err()
        );
        assert!(cfg.validate_allowed_tools(&["!@missing".into()]).is_err());

        // CLI restriction cannot re-enable a tool excluded by config negation.
        cfg.app.enabled_tools = vec!["*".into(), "!browser".into()];
        cfg.restrict_enabled_tools(&["read_file".into(), "browser".into()]);
        assert!(crate::tools::is_tool_enabled("read_file", &cfg));
        assert!(!crate::tools::is_tool_enabled("browser", &cfg));

        // Negation-only CLI restriction subtracts from current enabled_tools without enabling opt-in tools.
        let mut cfg2 = Config::default();
        cfg2.tool_groups
            .insert("media".into(), vec!["image_gen".into(), "video_gen".into()]);
        cfg2.restrict_enabled_tools(&["!browser".into(), "!@media".into()]);
        assert!(crate::tools::is_tool_enabled("read_file", &cfg2));
        assert!(!crate::tools::is_tool_enabled("browser", &cfg2));
        assert!(!crate::tools::is_tool_enabled("image_gen", &cfg2));
        assert!(!crate::tools::is_tool_enabled("process_runner", &cfg2));

        // `*,!git` via CLI still honors the negation (must not short-circuit on `*`).
        let mut cfg3 = Config::default();
        cfg3.app.enabled_tools = vec!["read_file".into(), "git".into(), "cargo".into()];
        cfg3.restrict_enabled_tools(&["*".into(), "!git".into()]);
        assert!(crate::tools::is_tool_enabled("read_file", &cfg3));
        assert!(crate::tools::is_tool_enabled("cargo", &cfg3));
        assert!(!crate::tools::is_tool_enabled("git", &cfg3));
    }

    #[test]
    fn resolve_cd_target_handles_relative_absolute_quoted_and_errors() {
        let root = tempfile::tempdir().unwrap();
        let dir_a = root.path().join("alpha");
        let dir_b = root.path().join("beta");
        let sub_b = dir_b.join("sub");
        let file_in_a = dir_a.join("file.txt");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&sub_b).unwrap();
        fs::write(&file_in_a, "hi").unwrap();

        let canon_a = dunce::canonicalize(&dir_a).unwrap();
        let canon_b = dunce::canonicalize(&dir_b).unwrap();
        let canon_sub_b = dunce::canonicalize(&sub_b).unwrap();

        assert_eq!(resolve_cd_target("sub", &canon_b).unwrap(), canon_sub_b);
        assert_eq!(resolve_cd_target("..", &canon_sub_b).unwrap(), canon_b);
        assert_eq!(
            resolve_cd_target(&format!("\"{}\"", canon_sub_b.display()), &canon_a).unwrap(),
            canon_sub_b
        );

        assert!(resolve_cd_target("   ", &canon_a).is_err());
        assert!(resolve_cd_target("missing", &canon_a).is_err());
        let file_err = resolve_cd_target("file.txt", &canon_a)
            .unwrap_err()
            .to_string();
        assert!(file_err.contains("not a directory"), "{file_err}");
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

    #[test]
    fn archon_knowledge_config_defaults_overrides_and_master_switch() {
        let settings = KnowledgeSettings::default();
        assert!(settings.archon.enabled);
        assert!(settings.archon.inline_pinned);
        assert!(settings.archon.include_title_index);
        assert!(settings.archon.lookup_on_error);
        assert_eq!(
            settings.archon.max_brief_sources,
            crate::tools::knowledge::DEFAULT_MAX_ARCHON_BRIEF_SOURCES
        );
        assert_eq!(settings.resolved_archon_collections(), vec!["archon"]);
        assert_eq!(settings.resolved_archon_error_collections(), vec!["archon"]);
        assert!(settings.is_collection_bound_to_archon("archon"));
        assert!(!settings.is_collection_bound_to_archon("other"));
        assert!(settings.should_lookup_error_for_tool("cargo", false));
        assert!(!settings.should_lookup_error_for_tool("knowledge", true));
        assert!(!settings.should_lookup_error_for_tool("load_tools", true));

        let parsed: KnowledgeSettings = toml::from_str(
            r#"
            [archon]
            collections = [" archon ", "ops", "archon"]
            write_collection = "ops"
            max_brief_sources = 12
            lookup_on_error = false
            "#,
        )
        .unwrap();
        assert_eq!(parsed.resolved_archon_collections(), vec!["archon", "ops"]);
        assert_eq!(parsed.archon.resolved_write_collection(), "ops");
        assert_eq!(parsed.archon.max_brief_sources, 12);
        assert!(parsed.resolved_archon_error_collections().is_empty());

        // Per-tool opt-out still suppresses error lookup even when Archon fallback is active.
        let mut opt_out = KnowledgeSettings::default();
        opt_out.tools.insert(
            "cargo".into(),
            ToolKnowledgeConfig {
                lookup_on_error: false,
                ..ToolKnowledgeConfig::default()
            },
        );
        assert!(!opt_out.should_lookup_error_for_tool("cargo", true));
        assert!(opt_out.should_lookup_error_for_tool("git", false));

        // Master switch pauses Archon general knowledge cleanly.
        let paused = KnowledgeSettings {
            tool_knowledge: false,
            ..KnowledgeSettings::default()
        };
        assert!(paused.archon_config().is_none());
        assert!(paused.resolved_archon_collections().is_empty());
        assert!(paused.resolved_archon_error_collections().is_empty());
        assert!(!paused.is_collection_bound_to_archon("archon"));
        assert!(!paused.should_lookup_error_for_tool("git", true));
    }

    #[test]
    fn tts_settings_defaults_and_toml_deserialization() {
        let def = TtsSettings::default();
        assert_eq!(def.server_url, DEFAULT_TTS_URL);
        assert!(!def.allow_private);
        assert_eq!(def.default_voice, DEFAULT_TTS_VOICE);
        assert!(def.session_id.is_empty());
        assert_eq!(def.prebuffer_secs, 0.0);
        assert_eq!(
            def.resolved_connect_timeout_secs(),
            DEFAULT_TTS_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(
            def.resolved_request_timeout_secs(),
            DEFAULT_TTS_REQUEST_TIMEOUT_SECS
        );

        let parsed: TtsSettings = toml::from_str(
            r#"
            server_url = "http://10.0.0.15:1919"
            allow_private = true
            default_voice = "AmericanFemale"
            session_id = "my-sess"
            prebuffer_secs = 0.25
            connect_timeout_secs = 0
            request_timeout_secs = 60
            "#,
        )
        .unwrap();
        assert_eq!(parsed.resolved_server_url(), "http://10.0.0.15:1919");
        assert!(parsed.allow_private);
        assert_eq!(parsed.default_voice, "AmericanFemale");
        assert_eq!(parsed.session_id, "my-sess");
        assert_eq!(parsed.prebuffer_secs, 0.25);
        assert_eq!(
            parsed.resolved_connect_timeout_secs(),
            DEFAULT_TTS_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(parsed.resolved_request_timeout_secs(), 60);

        let unknown = toml::from_str::<TtsSettings>(r#"unknown_field = 123"#);
        assert!(unknown.is_err());

        let app = AppSettings::default();
        assert!(app.auto_approve.iter().any(|s| s == "tts:list_speakers"));
        assert!(app.auto_approve.iter().any(|s| s == "tts:list_presets"));
        assert!(app.auto_approve.iter().any(|s| s == "tts:stop"));
    }

    #[test]
    fn voice_settings_defaults_and_toml_deserialization() {
        let def = VoiceSettings::default();
        assert!(!def.enabled);
        assert_eq!(def.server_url, DEFAULT_VOICE_URL);
        assert!(def.allow_private);
        assert!(def.api_key.is_empty());
        assert_eq!(def.model, DEFAULT_VOICE_MODEL);
        assert_eq!(def.language, DEFAULT_VOICE_LANGUAGE);
        assert_eq!(def.resolved_language(), Some("en"));
        assert_eq!(def.mode, VoiceMode::Oneshot);
        assert!(!def.submit);
        assert_eq!(def.resolved_skill(), None);
        assert_eq!(def.resolved_vad_threshold(), DEFAULT_VOICE_VAD_THRESHOLD);
        assert_eq!(def.resolved_silence_hangover_frames(), 32);
        assert_eq!(
            def.resolved_connect_timeout_secs(),
            DEFAULT_VOICE_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(
            def.resolved_request_timeout_secs(),
            DEFAULT_VOICE_REQUEST_TIMEOUT_SECS
        );

        let parsed: VoiceSettings = toml::from_str(
            r#"
            enabled = true
            server_url = "http://10.0.0.15:8000"
            allow_private = true
            api_key = "secret"
            model = "Systran/faster-whisper-small"
            language = "auto"
            mode = "continuous"
            submit = true
            skill = "feature"
            vad_threshold = 0.65
            silence_ms = 640
            connect_timeout_secs = 0
            request_timeout_secs = 45
            "#,
        )
        .unwrap();
        assert!(parsed.enabled);
        assert_eq!(parsed.resolved_server_url(), "http://10.0.0.15:8000");
        assert!(parsed.allow_private);
        assert_eq!(parsed.resolved_api_key(), Some("secret"));
        assert_eq!(parsed.resolved_model(), "Systran/faster-whisper-small");
        assert_eq!(parsed.resolved_language(), None);
        assert_eq!(parsed.mode, VoiceMode::Continuous);
        assert!(parsed.submit);
        assert_eq!(parsed.resolved_skill(), Some("feature"));
        assert!((parsed.resolved_vad_threshold() - 0.65).abs() < 1e-6);
        assert_eq!(parsed.resolved_silence_hangover_frames(), 40);
        assert_eq!(
            parsed.resolved_connect_timeout_secs(),
            DEFAULT_VOICE_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(parsed.resolved_request_timeout_secs(), 45);

        let unknown = toml::from_str::<VoiceSettings>(r#"unknown_field = 123"#);
        assert!(unknown.is_err());
    }

    #[test]
    fn tool_history_tools_supports_groups_wildcards_negations_and_validation() {
        let mut cfg = Config::default();
        assert!(cfg.app.tool_history_tools.is_empty());
        assert!(!cfg.records_tool_in_history("image_gen"));

        cfg.tool_groups.insert(
            "media".into(),
            vec!["image_gen".into(), "video_gen".into(), "audio_gen".into()],
        );
        cfg.app.tool_history_tools = vec!["@media".into(), "!audio_gen".into(), "tts".into()];

        assert!(cfg.records_tool_in_history("image_gen"));
        assert!(cfg.records_tool_in_history("video_gen"));
        assert!(!cfg.records_tool_in_history("audio_gen"));
        assert!(cfg.records_tool_in_history("tts"));
        assert!(!cfg.records_tool_in_history("read_file"));
        assert!(cfg.unresolved_group_refs().is_empty());
        assert!(cfg.unresolved_tool_names().is_empty());

        cfg.app.tool_history_tools = vec!["@missing_group".into(), "bogus_tool".into()];
        assert_eq!(cfg.unresolved_group_refs(), vec!["@missing_group"]);
        assert_eq!(cfg.unresolved_tool_names(), vec!["bogus_tool"]);
    }
}
