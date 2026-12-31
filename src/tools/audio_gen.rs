//! `audio_gen` — generate music and covers via a local or remote ComfyUI server
//! using **YuE2** and **SheetSage2**.
//!
//! Encapsulates YuE2 + SheetSage2 workflows:
//! - `cover`: re-arrange / cover a reference `audio` file (transcribed via
//!   `SheetSage2AudioToABC`, with the `.abc` score automatically saved locally
//!   as a sidecar) **or** generate directly from a previously transcribed
//!   `.abc` file (`abc_file=`, including session selectors `"last_abc"` /
//!   `"abc:N"`) or inline `abc=` notation (skipping SheetSage2 completely)
//! - `txt2music`: generate original music from `style` + optional `lyrics`
//!   (using `YuE2GenerateABC` CoT planning by default, or direct off-mode when
//!   `generate_abc=false`)
//! - `transcribe`: run `SheetSage2AudioToABC` on an `audio` file and save the
//!   `.abc` score locally without generating audio, for inspection/editing/reuse
//! - `list_models`: query ComfyUI's live `/object_info` for installed
//!   checkpoints, audio encoders, and `YuE2-ComfyUI` availability
//!
//! When LoRA parameters (`ar_lora`, `nar_lora`, or `loras`) or
//! `backend="yue2_comfy"` are supplied, generation routes through
//! `pytraveler/YuE2-ComfyUI` (`YuE2LoRA` + `YuE2Options` + `YuE2GenerateSong` +
//! `SaveAudioAdvanced`), which natively loads both ComfyUI-layout and m-a-p-layout
//! YuE2 LoRAs (including full `vae2llm`/`llm2vae` projection replacements).

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        ComfyTimeouts, InputImageSource, ModelScope, ModelsListRequest, PollResult, SavedMedia,
        SubmitSpec, build_client, build_stem_op_prefix, format_list_models_label,
        format_prompt_label_str, format_saved_media, has_abc_extension, list_models_for_scope,
        random_seed, record_generated_abc_path, resolve_audio_output_dir, resolve_filename_prefix,
        resolve_input_abc_file, resolve_input_audio_or_server, str_or_default,
        submit_with_bg_support_full, upload_source,
    },
};
use anyhow::{Context, Result, bail};
use reqwest::Url;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ── YuE2 & SheetSage2 defaults ───────────────────────────────────────────────

const DEFAULT_CHECKPOINT: &str = "yue2/yue2_3b_int8_convrot.safetensors";
const DEFAULT_AUDIO_ENCODER: &str = "sheetsage2_bf16.safetensors";
const DEFAULT_COVER_PREFIX: &str = "audio/YuE2_cover";
const DEFAULT_TXT2MUSIC_PREFIX: &str = "audio/YuE2";

const DEFAULT_FORMAT: &str = "flac";
const DEFAULT_MP3_QUALITY: &str = "V0";
const DEFAULT_OPUS_QUALITY: &str = "128k";
const VALID_MP3_QUALITIES: &[&str] = &["V0", "128k", "320k"];
const VALID_OPUS_QUALITIES: &[&str] = &["64k", "96k", "128k", "192k", "320k"];

const DEFAULT_MAX_DURATION: f64 = 360.0;
const MIN_DURATION: f64 = 0.04;
const MAX_DURATION: f64 = 900.0;

const DEFAULT_TEMPERATURE: f64 = 1.0;
const DEFAULT_TOP_P: f64 = 0.95;
const DEFAULT_TOP_K: u32 = 100;
const DEFAULT_REPETITION_PENALTY: f64 = 1.2;
const DEFAULT_CFG_SCALE: f64 = 1.0;
const DEFAULT_OFF_MODE_CFG_SCALE: f64 = 1.01;

// Official `YuE2GenerateABC` defaults from ComfyUI `nodes_yue2.py`.
const DEFAULT_ABC_MAX_TOKENS: u32 = 8192;
const DEFAULT_ABC_TEMPERATURE: f64 = 0.7;
const DEFAULT_ABC_TOP_P: f64 = 0.9;
const DEFAULT_ABC_TOP_K: u32 = 30;
const DEFAULT_ABC_REPETITION_PENALTY: f64 = 1.005;
const DEFAULT_ABC_PENALTY_WINDOW: u32 = 100;

const DEFAULT_STEPS: u32 = 32;
const DEFAULT_CFG: f64 = 1.0;
const DEFAULT_SAMPLER: &str = "dpm_2";
const DEFAULT_SCHEDULER: &str = "sgm_uniform";
const DEFAULT_DENOISE: f64 = 1.0;

// `pytraveler/YuE2-ComfyUI` limits from `yue2_comfy/constants.py` and `yue2_comfy/lora/node.py`.
const YUE2_COMFY_MAX_DURATION: f64 = 360.0;
const YUE2_COMFY_MIN_STEPS: u32 = 8;
const YUE2_COMFY_MAX_STEPS: u32 = 256;
const YUE2_COMFY_MAX_TOP_K: u32 = 1000;
const YUE2_COMFY_MIN_REP_PENALTY: f64 = 0.1;
const YUE2_COMFY_MAX_REP_PENALTY: f64 = 5.0;
const YUE2_COMFY_MAX_CFG_SCALE: f64 = 20.0;
const YUE2_LORA_STRENGTH_LIMIT: f64 = 10.0;
const YUE2_SEED_MAX: u64 = (1u64 << 63) - 1;

const AUDIO_OUTPUT_KEYS: &[&str] = &["audio"];
const TEXT_ONLY_OUTPUT_KEYS: &[&str] = &[];
const MAX_ABC_FILE_BYTES: u64 = 512 * 1024;
const INLINE_ABC_PREVIEW_MAX_CHARS: usize = 4096;

// ── Actions & Args ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum AudioGenAction {
    /// Generate a cover/re-arrangement with YuE2 from a reference `audio` file
    /// (transcribed via SheetSage2, with the `.abc` score saved automatically)
    /// OR directly from an existing `.abc` file (`abc_file=`) or inline `abc=`.
    Cover,
    /// Generate original music with YuE2 from `style` and optional `lyrics`
    /// (using `YuE2GenerateABC` CoT planning by default, or off-mode when
    /// `generate_abc=false`).
    #[serde(rename = "txt2music")]
    Txt2Music,
    /// Transcribe a reference `audio` file into an editable `.abc` score using
    /// SheetSage2 (`SheetSage2AudioToABC`) without generating music.
    Transcribe,
    /// List installed audio-generation models on ComfyUI (scoped to
    /// `[comfyui.model_prefixes].audio`, plus `audio_encoders`,
    /// `YuE2Options.checkpoint` labels, and detected audio nodes).
    #[serde(rename = "list_models")]
    ListModels,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioGenBackend {
    Stock,
    YuE2Comfy,
}

impl AudioGenBackend {
    fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::YuE2Comfy => "yue2_comfy",
        }
    }

    fn resolve(raw: &str, has_loras: bool) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(if has_loras {
                Self::YuE2Comfy
            } else {
                Self::Stock
            });
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "stock" | "comfy" | "core" => {
                if has_loras {
                    bail!(
                        "`backend=\"stock\"` cannot load YuE2 LoRAs because stock ComfyUI lacks YuE2 LoRA mappings. Omit `backend` or pass `backend=\"yue2_comfy\"`."
                    );
                }
                Ok(Self::Stock)
            }
            "yue2_comfy" | "yue2-comfyui" | "yue2_comfyui" => Ok(Self::YuE2Comfy),
            other => {
                bail!("Invalid `backend`: '{other}'. Expected `auto`, `stock`, or `yue2_comfy`.")
            }
        }
    }
}

/// A single YuE2 LoRA row passed to `pytraveler/YuE2-ComfyUI`'s `YuE2LoRA` node.
///
/// One file can carry an AR half, a NAR half, or both. When `ar`/`nar` are
/// omitted, `strength` (default `1.0`) applies to both halves — `YuE2LoRA`
/// automatically zeroes whichever half the file does not touch.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct YuE2LoraSpec {
    /// LoRA filename relative to ComfyUI `models/loras`
    /// (e.g. `"yue2/ar_lora_inst_v3abc.safetensors"`).
    pub name: String,
    /// Strength for the AR (score/performance) half (`-10.0..=10.0`).
    #[serde(default)]
    pub ar: Option<f64>,
    /// Strength for the NAR (acoustic) half (`-10.0..=10.0`).
    #[serde(default)]
    pub nar: Option<f64>,
    /// Shared fallback strength for both `ar` and `nar` when omitted (default `1.0`).
    #[serde(default)]
    pub strength: Option<f64>,
    /// Enable/disable this row (default `true`).
    #[serde(default)]
    pub on: Option<bool>,
}

#[derive(Clone, Debug, PartialEq)]
struct ResolvedYuE2Lora {
    name: String,
    ar: f64,
    nar: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YuE2Mode {
    Melody,
    Full,
}

impl YuE2Mode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Melody => "melody",
            Self::Full => "full",
        }
    }

    fn parse(raw: &str, default: Self) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(default);
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "melody" => Ok(Self::Melody),
            "full" => Ok(Self::Full),
            other => bail!(
                "Invalid `mode`: '{other}'. Expected `melody` (melody only, recommended for covers) or `full` (melody + chords)."
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AudioFormat {
    Flac,
    Mp3 { quality: String },
    Opus { quality: String },
}

impl AudioFormat {
    fn parse(raw_format: &str, raw_quality: &str) -> Result<Self> {
        let fmt = raw_format.trim();
        let fmt = if fmt.is_empty() { DEFAULT_FORMAT } else { fmt };
        let q = raw_quality.trim();
        match fmt.to_ascii_lowercase().as_str() {
            "flac" => {
                if !q.is_empty() {
                    bail!(
                        "`quality` ('{q}') is not applicable for lossless `flac` format (only `mp3` and `opus` accept `quality`)."
                    );
                }
                Ok(Self::Flac)
            }
            "mp3" => {
                let quality = if q.is_empty() { DEFAULT_MP3_QUALITY } else { q };
                let canonical = VALID_MP3_QUALITIES
                    .iter()
                    .find(|v| v.eq_ignore_ascii_case(quality))
                    .copied()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid `quality` '{quality}' for `mp3`. Expected one of: {}.",
                            VALID_MP3_QUALITIES.join(", ")
                        )
                    })?;
                Ok(Self::Mp3 {
                    quality: canonical.to_string(),
                })
            }
            "opus" => {
                let quality = if q.is_empty() {
                    DEFAULT_OPUS_QUALITY
                } else {
                    q
                };
                let canonical = VALID_OPUS_QUALITIES
                    .iter()
                    .find(|v| v.eq_ignore_ascii_case(quality))
                    .copied()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid `quality` '{quality}' for `opus`. Expected one of: {}.",
                            VALID_OPUS_QUALITIES.join(", ")
                        )
                    })?;
                Ok(Self::Opus {
                    quality: canonical.to_string(),
                })
            }
            other => bail!("Invalid `format`: '{other}'. Expected `flac`, `mp3`, or `opus`."),
        }
    }

    fn format_str(&self) -> &'static str {
        match self {
            Self::Flac => "flac",
            Self::Mp3 { .. } => "mp3",
            Self::Opus { .. } => "opus",
        }
    }

    fn quality_str(&self) -> Option<&str> {
        match self {
            Self::Flac => None,
            Self::Mp3 { quality } | Self::Opus { quality } => Some(quality.as_str()),
        }
    }

    fn display_summary(&self) -> String {
        match self {
            Self::Flac => "flac".to_string(),
            Self::Mp3 { quality } => format!("mp3 ({quality})"),
            Self::Opus { quality } => format!("opus ({quality})"),
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AudioGenArgs {
    /// The `audio_gen` action to run (`cover`, `txt2music`, `transcribe`, or `list_models`).
    action: AudioGenAction,
    /// Musical style description for `cover` and `txt2music` (genre, vocal
    /// character, language, tempo, instrumentation, mood, production style).
    /// Also accepted via alias `prompt`.
    #[serde(default, alias = "prompt")]
    style: String,
    /// Song lyrics with optional section tags (`[Verse]`, `[Chorus]`,
    /// `[Bridge]`, `[Outro]`). Leave empty for instrumental generation.
    #[serde(default)]
    lyrics: String,
    /// Reference audio (or video) file for `cover` (transcribed through
    /// SheetSage2) or `transcribe`: accepts a local path, a bare filename in
    /// `audio_output_dir` / `video_output_dir` / workspace, a ComfyUI server
    /// filename (e.g. `"frogs_theme.mp3"`), or a session selector
    /// (`"last_audio"`, `"audio:N"`, `"last_video"`, `"video:N"`). In `cover`,
    /// passing a `.abc` file or `"last_abc"` selector here is also accepted as
    /// shorthand for `abc_file`.
    #[serde(default)]
    audio: String,
    /// Local `.abc` (or `.txt`) score file for `cover` (skips SheetSage2 and
    /// feeds the score directly into YuE2): accepts a local path, a bare
    /// filename in `audio_output_dir` / workspace, or a session selector
    /// (`"last_abc"`, `"abc:last"`, `"abc:N"`). Mutually exclusive with `audio`
    /// and inline `abc`.
    #[serde(default)]
    abc_file: String,
    /// Inline ABC notation string for `cover` (skips SheetSage2 and feeds the
    /// score directly into YuE2). Mutually exclusive with `audio` and `abc_file`.
    #[serde(default)]
    abc: String,
    /// Symbolic planning mode: `"melody"` (melody only; default for `cover` and
    /// `transcribe`) or `"full"` (melody + chords; default for `txt2music` when
    /// `generate_abc=true`). Passed consistently to SheetSage2 / YuE2GenerateABC
    /// and YuE2GenerateMusic.
    #[serde(default)]
    mode: String,
    /// For `txt2music`: whether to generate an ABC score first via
    /// `YuE2GenerateABC` (default `true`, saves `.abc` sidecar) or run
    /// `YuE2GenerateMusic` directly in off-mode (`false`, `abc=""`,
    /// `cfg_scale=1.01`). Ignored for `cover` and `transcribe`.
    #[serde(default)]
    generate_abc: Option<bool>,
    /// Maximum generated audio duration in seconds (`0.04..=900.0`, default
    /// `360.0`). Generation may stop earlier when the song/score concludes.
    #[serde(default)]
    max_duration: Option<f64>,
    /// Random seed shared between YuE2 token generation and `KSampler`. Omit
    /// to use a fresh random seed on every run.
    #[serde(default)]
    seed: Option<u64>,
    /// Autoregressive sampling temperature for `YuE2GenerateMusic`
    /// (`0.0..=5.0`, default `1.0`).
    #[serde(default)]
    temperature: Option<f64>,
    /// Nucleus sampling `top_p` for `YuE2GenerateMusic` (`0.01..=1.0`,
    /// default `0.95`).
    #[serde(default)]
    top_p: Option<f64>,
    /// Top-k sampling limit for `YuE2GenerateMusic` (`1..=32768`, default `100`).
    #[serde(default)]
    top_k: Option<u32>,
    /// Repetition penalty for `YuE2GenerateMusic` (`0.01..=10.0`, default `1.2`).
    #[serde(default)]
    repetition_penalty: Option<f64>,
    /// Autoregressive guidance scale (`cfg_scale`) for `YuE2GenerateMusic`
    /// (`0.0..=100.0`, default `1.0` with ABC, or `1.01` in `txt2music`
    /// off-mode).
    #[serde(default)]
    cfg_scale: Option<f64>,
    /// Diffusion `KSampler` steps (default `32`).
    #[serde(default)]
    steps: Option<u32>,
    /// Diffusion `KSampler` CFG scale (default `1.0`).
    #[serde(default)]
    cfg: Option<f64>,
    /// Diffusion `KSampler` sampler name (default `"dpm_2"`).
    #[serde(default)]
    sampler_name: String,
    /// Diffusion `KSampler` scheduler (default `"sgm_uniform"`).
    #[serde(default)]
    scheduler: String,
    /// Diffusion `KSampler` denoise strength in `[0, 1]` (default `1.0`).
    #[serde(default)]
    denoise: Option<f64>,
    /// Output audio format for `SaveAudioAdvanced`: `"flac"` (default),
    /// `"mp3"`, or `"opus"`.
    #[serde(default)]
    format: String,
    /// Bitrate/quality for lossy `format`: `"V0"` (default), `"128k"`, or
    /// `"320k"` for `mp3`; `"64k"`, `"96k"`, `"128k"` (default), `"192k"`, or
    /// `"320k"` for `opus`. Omit for `flac`.
    #[serde(default)]
    quality: String,
    /// YuE2 checkpoint filename for `CheckpointLoaderSimple` (default
    /// `yue2/yue2_3b_int8_convrot.safetensors`). On `backend="yue2_comfy"`,
    /// omit to let `YuE2Options` pick `"auto"`, or pass an explicit choice from
    /// `audio_gen list_models`.
    #[serde(default)]
    checkpoint_name: String,
    /// SheetSage2 audio encoder filename for `AudioEncoderLoader` (default
    /// `sheetsage2_bf16.safetensors`).
    #[serde(default)]
    audio_encoder_name: String,
    /// Workflow backend: `"auto"` (default — uses `"stock"` normally, or
    /// `"yue2_comfy"` when any LoRA is specified), `"stock"`, or `"yue2_comfy"`
    /// (`pytraveler/YuE2-ComfyUI`: `YuE2LoRA` + `YuE2Options` +
    /// `YuE2GenerateSong`).
    #[serde(default)]
    backend: String,
    /// Optional AR (score/performance) LoRA filename in ComfyUI `models/loras`
    /// (e.g. `"yue2/ar_lora_inst_v3abc.safetensors"`). Automatically selects
    /// `backend="yue2_comfy"`.
    #[serde(default)]
    ar_lora: String,
    /// Strength for `ar_lora` (`-10.0..=10.0`, default `1.0`).
    #[serde(default)]
    ar_lora_strength: Option<f64>,
    /// Optional NAR (acoustic) LoRA filename in ComfyUI `models/loras`
    /// (e.g. `"yue2/nar_lora_joint_v4.safetensors"`). Automatically selects
    /// `backend="yue2_comfy"`.
    #[serde(default)]
    nar_lora: String,
    /// Strength for `nar_lora` (`-10.0..=10.0`, default `1.0`).
    #[serde(default)]
    nar_lora_strength: Option<f64>,
    /// Multiple YuE2 LoRA rows passed to `pytraveler/YuE2-ComfyUI`'s `YuE2LoRA`
    /// node. Mutually exclusive with `ar_lora` / `nar_lora`. Automatically
    /// selects `backend="yue2_comfy"`.
    #[serde(default)]
    loras: Vec<YuE2LoraSpec>,
    /// Filename prefix for `SaveAudioAdvanced` (defaults to
    /// `"audio/{YYYYMMDD_HHMMSS}_{slug}"` derived from the reference track or
    /// `style`).
    #[serde(default)]
    filename_prefix: String,
    /// Optional workspace-relative output path for saving the `.abc` score
    /// produced by `transcribe` (or overriding the automatic `.abc` sidecar
    /// path in `cover` / `txt2music`). When omitted, writes into
    /// `comfyui.audio_output_dir`.
    #[serde(default, alias = "abc_output")]
    output: String,
    /// ComfyUI server base URL (overrides `[comfyui] server_url` in config).
    #[serde(default)]
    server_url: String,
    /// How long (seconds) to keep polling ComfyUI before timing out (overrides
    /// `[comfyui] audio_poll_timeout_secs`, default `600`).
    #[serde(default)]
    timeout_secs: Option<u64>,
    /// Wait synchronously for completion before returning. Defaults to `false`
    /// in interactive sessions for `cover` and `txt2music` (submits to ComfyUI
    /// and polls in the background), and defaults to `true` for `transcribe`.
    /// In headless CLI, subagents, hooks, and tests, actions always run
    /// synchronously.
    #[serde(default)]
    wait: Option<bool>,
    /// For `list_models`: restrict listing to a single ComfyUI model folder
    /// (e.g. `"checkpoints"`, `"loras"`, `"audio_encoders"`).
    #[serde(default)]
    folder: String,
    /// For `list_models`: case-insensitive substring filter applied to model
    /// filenames within the `audio` scope.
    #[serde(default)]
    query: String,
    /// For `list_models`: maximum models shown per folder (default `50`, max `500`).
    #[serde(default)]
    limit: Option<usize>,
}

// ── Resolved parameters & graph building ─────────────────────────────────────

#[derive(Debug, Clone)]
enum AbcSource {
    /// Transcribe reference audio on ComfyUI via `LoadAudio` + `SheetSage2AudioToABC`.
    SheetSageAudio {
        server_filename: String,
        display_source: String,
        audio_encoder_name: String,
    },
    /// Supply an already-transcribed or hand-edited ABC score directly to
    /// `YuE2GenerateMusic` (skips SheetSage2 completely).
    ProvidedAbc {
        content: String,
        /// Original `.abc` file path if loaded from disk (`None` for inline `abc=`).
        source_path: Option<PathBuf>,
    },
    /// Generate an ABC score from `style` + `lyrics` on ComfyUI via
    /// `YuE2GenerateABC` (Chain-of-Thought planning for `txt2music`).
    GenerateAbc,
    /// Direct off-mode (`abc: ""`), skipping ABC planning.
    OffMode,
}

#[derive(Debug, Clone)]
struct ResolvedMusic {
    action_name: &'static str,
    backend: AudioGenBackend,
    checkpoint_name: String,
    explicit_checkpoint: Option<String>,
    loras: Vec<ResolvedYuE2Lora>,
    style: String,
    lyrics: String,
    abc_source: AbcSource,
    mode: YuE2Mode,
    max_duration: f64,
    explicit_max_duration: bool,
    seed: u64,
    temperature: f64,
    top_p: f64,
    top_k: u32,
    repetition_penalty: f64,
    cfg_scale: f64,
    explicit_cfg_scale: bool,
    steps: u32,
    cfg: f64,
    sampler_name: String,
    scheduler: String,
    denoise: f64,
    format: AudioFormat,
    filename_prefix: String,
    explicit_abc_output: Option<PathBuf>,
}

struct MusicOutputNodes {
    save_audio_node_id: Option<String>,
    preview_abc_node_id: Option<String>,
    preview_seconds_node_id: Option<String>,
}

struct BuiltAudioGraph {
    graph: Value,
    nodes: MusicOutputNodes,
}

fn validate_finite_range(name: &str, val: f64, min: f64, max: f64) -> Result<f64> {
    if !val.is_finite() || val < min || val > max {
        bail!("Invalid `{name}`: {val}. Expected a finite number in [{min}, {max}].");
    }
    Ok(val)
}

fn looks_like_abc_reference(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();
    lower == "last_abc"
        || lower == "abc:last"
        || lower.starts_with("abc:")
        || has_abc_extension(Path::new(trimmed))
}

fn read_abc_file(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("Cannot inspect ABC file: {}", path.display()))?;
    if meta.len() > MAX_ABC_FILE_BYTES {
        bail!(
            "ABC file {} is too large ({} bytes; max is {} bytes).",
            path.display(),
            meta.len(),
            MAX_ABC_FILE_BYTES
        );
    }
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read UTF-8 ABC file: {}", path.display()))?;
    if content.trim().is_empty() {
        bail!("ABC file {} is empty.", path.display());
    }
    Ok(content)
}

fn resolve_explicit_abc_output(raw_output: &str, ctx: &ToolContext) -> Result<Option<PathBuf>> {
    let trimmed = raw_output.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let (mut path, _) = ctx.resolve_writable_path(trimmed, true)?;
    if path.extension().is_none() {
        path.set_extension("abc");
    }
    Ok(Some(path))
}

/// Choose a non-colliding `.abc` output path in `dir` derived from `stem`
/// (e.g. `frogs_theme.abc`, then `frogs_theme_2.abc`, `frogs_theme_3.abc`, ...).
fn unique_abc_path_in_dir(dir: &Path, raw_stem: &str) -> PathBuf {
    let clean: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = clean.trim_matches('_');
    let stem = if stem.is_empty() { "sheetsage" } else { stem };
    let first = dir.join(format!("{stem}.abc"));
    if !first.exists() {
        return first;
    }
    for n in 2..=9999 {
        let cand = dir.join(format!("{stem}_{n}.abc"));
        if !cand.exists() {
            return cand;
        }
    }
    let micros = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    dir.join(format!("{stem}_{micros}.abc"))
}

fn resolve_yue2_loras(args: &AudioGenArgs) -> Result<Vec<ResolvedYuE2Lora>> {
    let ar_name = args.ar_lora.trim();
    let nar_name = args.nar_lora.trim();
    let has_named = !ar_name.is_empty() || !nar_name.is_empty();
    let has_list = !args.loras.is_empty();

    if has_named && has_list {
        bail!("Specify either `loras` or `ar_lora`/`nar_lora` for `audio_gen`, not both.");
    }

    if !has_named && !has_list {
        if args.ar_lora_strength.is_some() {
            bail!("`ar_lora_strength` requires `ar_lora` to be set.");
        }
        if args.nar_lora_strength.is_some() {
            bail!("`nar_lora_strength` requires `nar_lora` to be set.");
        }
        return Ok(Vec::new());
    }

    let mut out: Vec<ResolvedYuE2Lora> = Vec::new();
    if has_list {
        for (idx, spec) in args.loras.iter().enumerate() {
            let name = spec.name.trim();
            if name.is_empty() {
                bail!("Invalid `loras[{idx}].name`: expected a non-empty LoRA filename.");
            }
            if !spec.on.unwrap_or(true) {
                continue;
            }
            let fallback = spec.strength.unwrap_or(1.0);
            let ar = validate_finite_range(
                &format!("loras[{idx}].ar"),
                spec.ar.unwrap_or(fallback),
                -YUE2_LORA_STRENGTH_LIMIT,
                YUE2_LORA_STRENGTH_LIMIT,
            )?;
            let nar = validate_finite_range(
                &format!("loras[{idx}].nar"),
                spec.nar.unwrap_or(fallback),
                -YUE2_LORA_STRENGTH_LIMIT,
                YUE2_LORA_STRENGTH_LIMIT,
            )?;
            if ar == 0.0 && nar == 0.0 {
                continue;
            }
            out.push(ResolvedYuE2Lora {
                name: name.to_string(),
                ar,
                nar,
            });
        }
        return Ok(out);
    }

    if ar_name.is_empty() && args.ar_lora_strength.is_some() {
        bail!("`ar_lora_strength` requires `ar_lora` to be set.");
    }
    if nar_name.is_empty() && args.nar_lora_strength.is_some() {
        bail!("`nar_lora_strength` requires `nar_lora` to be set.");
    }

    if !ar_name.is_empty() {
        let ar = validate_finite_range(
            "ar_lora_strength",
            args.ar_lora_strength.unwrap_or(1.0),
            -YUE2_LORA_STRENGTH_LIMIT,
            YUE2_LORA_STRENGTH_LIMIT,
        )?;
        if ar != 0.0 {
            out.push(ResolvedYuE2Lora {
                name: ar_name.to_string(),
                ar,
                nar: 0.0,
            });
        }
    }

    if !nar_name.is_empty() {
        let nar = validate_finite_range(
            "nar_lora_strength",
            args.nar_lora_strength.unwrap_or(1.0),
            -YUE2_LORA_STRENGTH_LIMIT,
            YUE2_LORA_STRENGTH_LIMIT,
        )?;
        if nar != 0.0 {
            if let Some(existing) = out
                .iter_mut()
                .find(|entry| entry.name.eq_ignore_ascii_case(nar_name))
            {
                existing.nar = nar;
            } else {
                out.push(ResolvedYuE2Lora {
                    name: nar_name.to_string(),
                    ar: 0.0,
                    nar,
                });
            }
        }
    }

    Ok(out)
}

fn format_lora_summary(loras: &[ResolvedYuE2Lora]) -> String {
    loras
        .iter()
        .map(|l| format!("{} (ar={}, nar={})", l.name, l.ar, l.nar))
        .collect::<Vec<_>>()
        .join(", ")
}

fn encode_yue2_loras_json(loras: &[ResolvedYuE2Lora]) -> String {
    let rows: Vec<Value> = loras
        .iter()
        .map(|l| {
            json!({
                "name": l.name,
                "ar": l.ar,
                "nar": l.nar,
                "on": true,
            })
        })
        .collect();
    Value::Array(rows).to_string()
}

fn resolve_common_music_params(
    args: &AudioGenArgs,
    action_name: &'static str,
    abc_source: AbcSource,
    default_mode: YuE2Mode,
    default_prefix: &str,
    explicit_abc_output: Option<PathBuf>,
) -> Result<ResolvedMusic> {
    let style = args.style.trim();
    if style.is_empty() {
        bail!("A non-empty `style` description is required for `audio_gen {action_name}`.");
    }

    let loras = resolve_yue2_loras(args)?;
    let backend = AudioGenBackend::resolve(&args.backend, !loras.is_empty())?;
    let is_yue2_comfy = backend == AudioGenBackend::YuE2Comfy;

    let mode = YuE2Mode::parse(&args.mode, default_mode)?;
    let max_duration_limit = if is_yue2_comfy {
        YUE2_COMFY_MAX_DURATION
    } else {
        MAX_DURATION
    };
    let explicit_max_duration = args.max_duration.is_some();
    let max_duration = validate_finite_range(
        "max_duration",
        args.max_duration.unwrap_or(DEFAULT_MAX_DURATION),
        MIN_DURATION,
        max_duration_limit,
    )?;
    let temperature = validate_finite_range(
        "temperature",
        args.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        0.0,
        5.0,
    )?;
    let top_p = validate_finite_range("top_p", args.top_p.unwrap_or(DEFAULT_TOP_P), 0.01, 1.0)?;
    let top_k = args.top_k.unwrap_or(DEFAULT_TOP_K);
    let max_top_k = if is_yue2_comfy {
        YUE2_COMFY_MAX_TOP_K
    } else {
        32768
    };
    if !(1..=max_top_k).contains(&top_k) {
        bail!("Invalid `top_k`: {top_k}. Expected an integer in [1, {max_top_k}].");
    }
    let (min_rep, max_rep) = if is_yue2_comfy {
        (YUE2_COMFY_MIN_REP_PENALTY, YUE2_COMFY_MAX_REP_PENALTY)
    } else {
        (0.01, 10.0)
    };
    let repetition_penalty = validate_finite_range(
        "repetition_penalty",
        args.repetition_penalty
            .unwrap_or(DEFAULT_REPETITION_PENALTY),
        min_rep,
        max_rep,
    )?;
    let explicit_cfg_scale = args.cfg_scale.is_some();
    let default_cfg_scale = if matches!(abc_source, AbcSource::OffMode) {
        DEFAULT_OFF_MODE_CFG_SCALE
    } else {
        DEFAULT_CFG_SCALE
    };
    let max_cfg_scale = if is_yue2_comfy {
        YUE2_COMFY_MAX_CFG_SCALE
    } else {
        100.0
    };
    let cfg_scale = validate_finite_range(
        "cfg_scale",
        args.cfg_scale.unwrap_or(default_cfg_scale),
        0.0,
        max_cfg_scale,
    )?;

    let steps = args.steps.unwrap_or(DEFAULT_STEPS);
    if is_yue2_comfy {
        if !(YUE2_COMFY_MIN_STEPS..=YUE2_COMFY_MAX_STEPS).contains(&steps) {
            bail!(
                "Invalid `steps`: {steps}. Expected an integer in [{YUE2_COMFY_MIN_STEPS}, {YUE2_COMFY_MAX_STEPS}] for `backend=\"yue2_comfy\"` (`YuE2Options.ode_steps`)."
            );
        }
    } else if steps == 0 {
        bail!("Invalid `steps`: 0. Expected at least 1 step.");
    }
    let cfg = validate_finite_range("cfg", args.cfg.unwrap_or(DEFAULT_CFG), 0.0, 100.0)?;
    let denoise =
        validate_finite_range("denoise", args.denoise.unwrap_or(DEFAULT_DENOISE), 0.0, 1.0)?;
    let format = AudioFormat::parse(&args.format, &args.quality)?;
    let trimmed_ckpt = args.checkpoint_name.trim();
    let explicit_checkpoint = (!trimmed_ckpt.is_empty()).then(|| trimmed_ckpt.to_string());

    let filename_prefix = if !args.filename_prefix.trim().is_empty() {
        args.filename_prefix.trim().to_string()
    } else {
        let (subdir, fallback_tag) = match default_prefix.rsplit_once('/') {
            Some((dir, tag)) => (Some(dir), tag),
            None => (None, default_prefix),
        };
        let cover_source_name = match &abc_source {
            AbcSource::SheetSageAudio { display_source, .. }
                if !display_source.trim().is_empty() =>
            {
                Some(display_source.as_str())
            }
            AbcSource::ProvidedAbc {
                source_path: Some(p),
                ..
            } => p.to_str(),
            _ => None,
        };
        if let Some(src_name) = cover_source_name {
            build_stem_op_prefix(subdir, src_name, "cover", fallback_tag)
        } else {
            resolve_filename_prefix("", subdir, style, fallback_tag)
        }
    };

    Ok(ResolvedMusic {
        action_name,
        backend,
        checkpoint_name: str_or_default(&args.checkpoint_name, DEFAULT_CHECKPOINT),
        explicit_checkpoint,
        loras,
        style: style.to_string(),
        lyrics: args.lyrics.trim().to_string(),
        abc_source,
        mode,
        max_duration,
        explicit_max_duration,
        seed: args.seed.unwrap_or_else(random_seed),
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        cfg_scale,
        explicit_cfg_scale,
        steps,
        cfg,
        sampler_name: str_or_default(&args.sampler_name, DEFAULT_SAMPLER),
        scheduler: str_or_default(&args.scheduler, DEFAULT_SCHEDULER),
        denoise,
        format,
        filename_prefix,
        explicit_abc_output,
    })
}

/// Build a YuE2 music generation ComfyUI node graph, dispatching between the
/// stock ComfyUI graph (`CheckpointLoaderSimple` → `YuE2GenerateMusic` →
/// `KSampler`) and `pytraveler/YuE2-ComfyUI` (`YuE2LoRA` + `YuE2Options` +
/// `YuE2GenerateSong`) when LoRAs or `backend="yue2_comfy"` are requested.
fn build_yue2_music_graph(p: &ResolvedMusic) -> BuiltAudioGraph {
    match p.backend {
        AudioGenBackend::Stock => build_yue2_stock_graph(p),
        AudioGenBackend::YuE2Comfy => build_yue2_comfy_graph(p),
    }
}

/// Build a `pytraveler/YuE2-ComfyUI` graph:
/// - Optional SheetSage2 path: `LoadAudio` → `AudioEncoderLoader` →
///   `SheetSage2AudioToABC` → `PreviewAny` → `YuE2GenerateSong.score_abc`
/// - `YuE2Options` (`cot`, `max_seconds`, `cfg_scale`, `ode_steps`, sampling, `checkpoint`)
/// - Optional `YuE2LoRA` (JSON rows for AR/NAR adapters)
/// - `YuE2GenerateSong` (`[0]=AUDIO`, `[1]=score_abc`, `[2]=generation_info`)
/// - Optional `PreviewAny` on `[YuE2GenerateSong, 1]` for CoT `txt2music`
/// - `SaveAudioAdvanced`
fn build_yue2_comfy_graph(p: &ResolvedMusic) -> BuiltAudioGraph {
    let mut graph = serde_json::Map::new();
    let mut next_id = 1usize;
    let mut new_id = || {
        let id = next_id.to_string();
        next_id += 1;
        id
    };

    let (score_input, mut preview_abc_node_id) = match &p.abc_source {
        AbcSource::SheetSageAudio {
            server_filename,
            audio_encoder_name,
            ..
        } => {
            let load_audio_id = new_id();
            graph.insert(
                load_audio_id.clone(),
                json!({
                    "class_type": "LoadAudio",
                    "inputs": { "audio": server_filename }
                }),
            );
            let encoder_id = new_id();
            graph.insert(
                encoder_id.clone(),
                json!({
                    "class_type": "AudioEncoderLoader",
                    "inputs": { "audio_encoder_name": audio_encoder_name }
                }),
            );
            let sheetsage_id = new_id();
            graph.insert(
                sheetsage_id.clone(),
                json!({
                    "class_type": "SheetSage2AudioToABC",
                    "inputs": {
                        "mode": p.mode.as_str(),
                        "audio_encoder": [encoder_id, 0],
                        "audio": [load_audio_id, 0]
                    }
                }),
            );
            let preview_id = new_id();
            graph.insert(
                preview_id.clone(),
                json!({
                    "class_type": "PreviewAny",
                    "inputs": { "source": [sheetsage_id, 0] }
                }),
            );
            (Some(json!([preview_id, 0])), Some(preview_id))
        }
        AbcSource::ProvidedAbc { content, .. } => (Some(json!(content)), None),
        AbcSource::GenerateAbc | AbcSource::OffMode => (None, None),
    };

    let cot = if matches!(p.abc_source, AbcSource::OffMode) {
        "off"
    } else {
        p.mode.as_str()
    };
    let max_seconds = if p.explicit_max_duration {
        p.max_duration
    } else {
        0.0
    };
    let cfg_scale = if p.explicit_cfg_scale {
        p.cfg_scale
    } else {
        0.0
    };
    let checkpoint = p.explicit_checkpoint.as_deref().unwrap_or("auto");

    let options_id = new_id();
    graph.insert(
        options_id.clone(),
        json!({
            "class_type": "YuE2Options",
            "inputs": {
                "cot": cot,
                "max_seconds": max_seconds,
                "keep_model_loaded": false,
                "cfg_scale": cfg_scale,
                "ode_steps": p.steps,
                "temperature": p.temperature,
                "top_p": p.top_p,
                "top_k": p.top_k,
                "repetition_penalty": p.repetition_penalty,
                "checkpoint": checkpoint
            }
        }),
    );

    let lora_id = if !p.loras.is_empty() {
        let id = new_id();
        graph.insert(
            id.clone(),
            json!({
                "class_type": "YuE2LoRA",
                "inputs": {
                    "loras": encode_yue2_loras_json(&p.loras)
                }
            }),
        );
        Some(id)
    } else {
        None
    };

    let mut song_inputs = serde_json::Map::new();
    song_inputs.insert("style".to_string(), json!(p.style));
    song_inputs.insert("lyrics".to_string(), json!(p.lyrics));
    song_inputs.insert("seed".to_string(), json!(p.seed & YUE2_SEED_MAX));
    song_inputs.insert("options".to_string(), json!([options_id, 0]));
    if let Some(score) = score_input {
        song_inputs.insert("score_abc".to_string(), score);
    }
    if let Some(ref lid) = lora_id {
        song_inputs.insert("lora".to_string(), json!([lid, 0]));
    }

    let gen_song_id = new_id();
    graph.insert(
        gen_song_id.clone(),
        json!({
            "class_type": "YuE2GenerateSong",
            "inputs": song_inputs
        }),
    );

    if matches!(p.abc_source, AbcSource::GenerateAbc) {
        let preview_id = new_id();
        graph.insert(
            preview_id.clone(),
            json!({
                "class_type": "PreviewAny",
                "inputs": { "source": [gen_song_id, 1] }
            }),
        );
        preview_abc_node_id = Some(preview_id);
    }

    let mut save_inputs = serde_json::Map::new();
    save_inputs.insert("audio".to_string(), json!([gen_song_id, 0]));
    save_inputs.insert("filename_prefix".to_string(), json!(p.filename_prefix));
    save_inputs.insert("format".to_string(), json!(p.format.format_str()));
    if let Some(q) = p.format.quality_str() {
        save_inputs.insert("format.quality".to_string(), json!(q));
    }
    let save_id = new_id();
    graph.insert(
        save_id.clone(),
        json!({
            "class_type": "SaveAudioAdvanced",
            "inputs": save_inputs
        }),
    );

    BuiltAudioGraph {
        graph: Value::Object(graph),
        nodes: MusicOutputNodes {
            save_audio_node_id: Some(save_id),
            preview_abc_node_id,
            preview_seconds_node_id: None,
        },
    }
}

/// Build a stock ComfyUI YuE2 music generation node graph.
///
/// Covers all four ABC sourcing paths cleanly:
/// - `SheetSageAudio`: `LoadAudio` → `AudioEncoderLoader` → `SheetSage2AudioToABC` → `PreviewAny` → `YuE2GenerateMusic`
/// - `ProvidedAbc`: inline `abc` string passed directly into `YuE2GenerateMusic` (skips SheetSage2!)
/// - `GenerateAbc`: `YuE2GenerateABC` → `PreviewAny` → `YuE2GenerateMusic`
/// - `OffMode`: `abc: ""` passed directly into `YuE2GenerateMusic`
///
/// Followed by:
/// - `ConditioningZeroOut` (negative conditioning)
/// - `PreviewAny` on `YuE2GenerateMusic[1]` (`seconds`)
/// - `EmptyYuE2LatentAudio` (`seconds` from `YuE2GenerateMusic[1]`, `batch_size: 1`)
/// - `KSampler` (`dpm_2` / `sgm_uniform` / 32 steps by default)
/// - `VAEDecodeAudio`
/// - `SaveAudioAdvanced` (`flac`, `mp3` + `format.quality`, or `opus` + `format.quality`)
fn build_yue2_stock_graph(p: &ResolvedMusic) -> BuiltAudioGraph {
    let mut graph = serde_json::Map::new();
    let mut next_id = 1usize;
    let mut new_id = || {
        let id = next_id.to_string();
        next_id += 1;
        id
    };

    // CheckpointLoaderSimple -> [0]=MODEL, [1]=CLIP, [2]=VAE.
    let ckpt_id = new_id();
    graph.insert(
        ckpt_id.clone(),
        json!({
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": p.checkpoint_name }
        }),
    );

    // Resolve ABC input wiring + optional PreviewAny capture node.
    let (abc_input, preview_abc_node_id) = match &p.abc_source {
        AbcSource::SheetSageAudio {
            server_filename,
            audio_encoder_name,
            ..
        } => {
            let load_audio_id = new_id();
            graph.insert(
                load_audio_id.clone(),
                json!({
                    "class_type": "LoadAudio",
                    "inputs": { "audio": server_filename }
                }),
            );
            let encoder_id = new_id();
            graph.insert(
                encoder_id.clone(),
                json!({
                    "class_type": "AudioEncoderLoader",
                    "inputs": { "audio_encoder_name": audio_encoder_name }
                }),
            );
            let sheetsage_id = new_id();
            graph.insert(
                sheetsage_id.clone(),
                json!({
                    "class_type": "SheetSage2AudioToABC",
                    "inputs": {
                        "mode": p.mode.as_str(),
                        "audio_encoder": [encoder_id, 0],
                        "audio": [load_audio_id, 0]
                    }
                }),
            );
            let preview_id = new_id();
            graph.insert(
                preview_id.clone(),
                json!({
                    "class_type": "PreviewAny",
                    "inputs": { "source": [sheetsage_id, 0] }
                }),
            );
            (json!([preview_id, 0]), Some(preview_id))
        }
        AbcSource::ProvidedAbc { content, .. } => (json!(content), None),
        AbcSource::GenerateAbc => {
            let gen_abc_id = new_id();
            graph.insert(
                gen_abc_id.clone(),
                json!({
                    "class_type": "YuE2GenerateABC",
                    "inputs": {
                        "clip": [ckpt_id, 1],
                        "style": p.style,
                        "lyrics": p.lyrics,
                        "seed": p.seed,
                        "mode": p.mode.as_str(),
                        "max_abc_tokens": DEFAULT_ABC_MAX_TOKENS,
                        "temperature": DEFAULT_ABC_TEMPERATURE,
                        "top_p": DEFAULT_ABC_TOP_P,
                        "top_k": DEFAULT_ABC_TOP_K,
                        "repetition_penalty": DEFAULT_ABC_REPETITION_PENALTY,
                        "penalty_window": DEFAULT_ABC_PENALTY_WINDOW
                    }
                }),
            );
            let preview_id = new_id();
            graph.insert(
                preview_id.clone(),
                json!({
                    "class_type": "PreviewAny",
                    "inputs": { "source": [gen_abc_id, 0] }
                }),
            );
            (json!([preview_id, 0]), Some(preview_id))
        }
        AbcSource::OffMode => (json!(""), None),
    };

    // YuE2GenerateMusic -> [0]=CONDITIONING, [1]=seconds (FLOAT).
    let yue2_id = new_id();
    graph.insert(
        yue2_id.clone(),
        json!({
            "class_type": "YuE2GenerateMusic",
            "inputs": {
                "clip": [ckpt_id, 1],
                "style": p.style,
                "lyrics": p.lyrics,
                "abc": abc_input,
                "seed": p.seed,
                "mode": p.mode.as_str(),
                "max_duration": p.max_duration,
                "temperature": p.temperature,
                "top_p": p.top_p,
                "top_k": p.top_k,
                "repetition_penalty": p.repetition_penalty,
                "cfg_scale": p.cfg_scale
            }
        }),
    );

    let zero_out_id = new_id();
    graph.insert(
        zero_out_id.clone(),
        json!({
            "class_type": "ConditioningZeroOut",
            "inputs": { "conditioning": [yue2_id, 0] }
        }),
    );

    let preview_seconds_id = new_id();
    graph.insert(
        preview_seconds_id.clone(),
        json!({
            "class_type": "PreviewAny",
            "inputs": { "source": [yue2_id, 1] }
        }),
    );

    let latent_id = new_id();
    graph.insert(
        latent_id.clone(),
        json!({
            "class_type": "EmptyYuE2LatentAudio",
            "inputs": {
                "seconds": [yue2_id, 1],
                "batch_size": 1
            }
        }),
    );

    let sampler_id = new_id();
    graph.insert(
        sampler_id.clone(),
        json!({
            "class_type": "KSampler",
            "inputs": {
                "seed": p.seed,
                "steps": p.steps,
                "cfg": p.cfg,
                "sampler_name": p.sampler_name,
                "scheduler": p.scheduler,
                "denoise": p.denoise,
                "model": [ckpt_id, 0],
                "positive": [yue2_id, 0],
                "negative": [zero_out_id, 0],
                "latent_image": [latent_id, 0]
            }
        }),
    );

    let decode_id = new_id();
    graph.insert(
        decode_id.clone(),
        json!({
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": [sampler_id, 0],
                "vae": [ckpt_id, 2]
            }
        }),
    );

    let mut save_inputs = serde_json::Map::new();
    save_inputs.insert("audio".to_string(), json!([decode_id, 0]));
    save_inputs.insert("filename_prefix".to_string(), json!(p.filename_prefix));
    save_inputs.insert("format".to_string(), json!(p.format.format_str()));
    if let Some(q) = p.format.quality_str() {
        save_inputs.insert("format.quality".to_string(), json!(q));
    }
    let save_id = new_id();
    graph.insert(
        save_id.clone(),
        json!({
            "class_type": "SaveAudioAdvanced",
            "inputs": save_inputs
        }),
    );

    BuiltAudioGraph {
        graph: Value::Object(graph),
        nodes: MusicOutputNodes {
            save_audio_node_id: Some(save_id),
            preview_abc_node_id,
            preview_seconds_node_id: Some(preview_seconds_id),
        },
    }
}

/// Build a SheetSage2-only ComfyUI node graph for `transcribe`:
/// `LoadAudio` → `AudioEncoderLoader` → `SheetSage2AudioToABC` → `PreviewAny`.
fn build_transcribe_graph(
    server_filename: &str,
    audio_encoder_name: &str,
    mode: YuE2Mode,
) -> BuiltAudioGraph {
    let mut graph = serde_json::Map::new();
    let load_audio_id = "1".to_string();
    let encoder_id = "2".to_string();
    let sheetsage_id = "3".to_string();
    let preview_id = "4".to_string();

    graph.insert(
        load_audio_id.clone(),
        json!({
            "class_type": "LoadAudio",
            "inputs": { "audio": server_filename }
        }),
    );
    graph.insert(
        encoder_id.clone(),
        json!({
            "class_type": "AudioEncoderLoader",
            "inputs": { "audio_encoder_name": audio_encoder_name }
        }),
    );
    graph.insert(
        sheetsage_id.clone(),
        json!({
            "class_type": "SheetSage2AudioToABC",
            "inputs": {
                "mode": mode.as_str(),
                "audio_encoder": [encoder_id, 0],
                "audio": [load_audio_id, 0]
            }
        }),
    );
    graph.insert(
        preview_id.clone(),
        json!({
            "class_type": "PreviewAny",
            "inputs": { "source": [sheetsage_id, 0] }
        }),
    );

    BuiltAudioGraph {
        graph: Value::Object(graph),
        nodes: MusicOutputNodes {
            save_audio_node_id: None,
            preview_abc_node_id: Some(preview_id),
            preview_seconds_node_id: None,
        },
    }
}

// ── ABC metadata summary & sidecar saving ────────────────────────────────────

#[derive(Debug, Default)]
struct AbcSummary {
    meter: Option<String>,
    tempo: Option<String>,
    key: Option<String>,
    sections: Vec<String>,
    lines: usize,
}

fn summarize_abc(abc: &str) -> AbcSummary {
    let mut summary = AbcSummary::default();
    for raw_line in abc.lines() {
        let line = raw_line.trim();
        if !line.is_empty() {
            summary.lines += 1;
        }
        if summary.meter.is_none()
            && let Some(val) = line.strip_prefix("M:")
        {
            let v = val.trim();
            if !v.is_empty() {
                summary.meter = Some(v.to_string());
            }
        } else if summary.tempo.is_none()
            && let Some(val) = line.strip_prefix("Q:")
        {
            let v = val.trim();
            if !v.is_empty() {
                summary.tempo = Some(v.to_string());
            }
        } else if summary.key.is_none()
            && let Some(val) = line.strip_prefix("K:")
        {
            let v = val.trim();
            if !v.is_empty() {
                summary.key = Some(v.to_string());
            }
        } else if let Some(comment) = line.strip_prefix('%') {
            let section = comment.trim();
            if !section.is_empty() && !section.starts_with('%') && section.len() <= 32 {
                summary.sections.push(section.to_string());
            }
        }
    }
    summary
}

fn format_abc_summary_line(abc: &str) -> String {
    let s = summarize_abc(abc);
    let mut parts = Vec::new();
    if let Some(key) = s.key {
        parts.push(format!("key={key}"));
    }
    if let Some(meter) = s.meter {
        parts.push(format!("meter={meter}"));
    }
    if let Some(tempo) = s.tempo {
        parts.push(format!("tempo={tempo}"));
    }
    if !s.sections.is_empty() {
        parts.push(format!("sections=[{}]", s.sections.join(", ")));
    }
    parts.push(format!("{} lines", s.lines));
    parts.join("  ")
}

fn save_abc_text(dest: &Path, content: &str) -> Result<PathBuf> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    let normalized = if content.ends_with('\n') {
        content.to_string()
    } else {
        format!("{content}\n")
    };
    std::fs::write(dest, normalized)
        .with_context(|| format!("Failed to write ABC file {}", dest.display()))?;
    Ok(dest.to_path_buf())
}

fn extract_node_text(poll: &PollResult, node_id: Option<&str>) -> Option<String> {
    let id = node_id?;
    let parts = poll.texts.get(id)?;
    let joined = parts.join("\n");
    let trimmed = joined.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

// ── Result formatting ────────────────────────────────────────────────────────

fn describe_abc_source(src: &AbcSource, mode: YuE2Mode) -> String {
    match src {
        AbcSource::SheetSageAudio {
            display_source,
            audio_encoder_name,
            ..
        } => format!(
            "SheetSage2 ({audio_encoder_name}, mode={}) from {display_source}",
            mode.as_str()
        ),
        AbcSource::ProvidedAbc {
            source_path: Some(path),
            content,
        } => format!(
            "file {} (mode={}, {})",
            path.display(),
            mode.as_str(),
            format_abc_summary_line(content)
        ),
        AbcSource::ProvidedAbc {
            source_path: None,
            content,
        } => format!(
            "inline ABC (mode={}, {})",
            mode.as_str(),
            format_abc_summary_line(content)
        ),
        AbcSource::GenerateAbc => format!("YuE2GenerateABC CoT (mode={})", mode.as_str()),
        AbcSource::OffMode => "off (direct text-to-music, no ABC)".to_string(),
    }
}

fn format_music_queued(p: &ResolvedMusic) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "  backend: {}", p.backend.as_str());
    match p.backend {
        AudioGenBackend::Stock => {
            let _ = writeln!(out, "  checkpoint: {}", p.checkpoint_name);
        }
        AudioGenBackend::YuE2Comfy => {
            let _ = writeln!(
                out,
                "  checkpoint: {}",
                p.explicit_checkpoint.as_deref().unwrap_or("auto")
            );
        }
    }
    if !p.loras.is_empty() {
        let _ = writeln!(out, "  loras: {}", format_lora_summary(&p.loras));
    }
    let _ = writeln!(
        out,
        "  abc_source: {}",
        describe_abc_source(&p.abc_source, p.mode)
    );
    match p.backend {
        AudioGenBackend::Stock => {
            let _ = writeln!(
                out,
                "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={} seed={}",
                p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise, p.seed
            );
            let _ = writeln!(
                out,
                "  yue2: max_duration={:.1}s temp={} top_p={} top_k={} rep_penalty={} cfg_scale={}",
                p.max_duration, p.temperature, p.top_p, p.top_k, p.repetition_penalty, p.cfg_scale
            );
        }
        AudioGenBackend::YuE2Comfy => {
            let dur_label = if p.explicit_max_duration {
                format!("{:.1}s", p.max_duration)
            } else {
                "auto".to_string()
            };
            let cfg_label = if p.explicit_cfg_scale {
                format!("{}", p.cfg_scale)
            } else {
                "auto".to_string()
            };
            let _ = writeln!(
                out,
                "  yue2: ode_steps={} max_duration={} temp={} top_p={} top_k={} rep_penalty={} cfg_scale={} seed={}",
                p.steps,
                dur_label,
                p.temperature,
                p.top_p,
                p.top_k,
                p.repetition_penalty,
                cfg_label,
                p.seed & YUE2_SEED_MAX
            );
        }
    }
    let _ = writeln!(
        out,
        "  format: {}  filename_prefix: {}",
        p.format.display_summary(),
        p.filename_prefix
    );
    let _ = writeln!(out, "  style: {}", p.style);
    if !p.lyrics.is_empty() {
        let preview: String = p.lyrics.replace('\n', " / ").chars().take(100).collect();
        let truncated = p.lyrics.chars().count() > 100;
        let _ = writeln!(
            out,
            "  lyrics: {}{}",
            preview,
            if truncated { "…" } else { "" }
        );
    } else {
        let _ = writeln!(out, "  lyrics: (instrumental / none)");
    }
    out.trim_end().to_string()
}

fn format_music_result(
    base: &Url,
    p: &ResolvedMusic,
    audios: &[SavedMedia],
    duration_secs: Option<f64>,
    saved_abc: Option<(&Path, &str)>,
    abc_save_error: Option<&str>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "YuE2 {} complete:", p.action_name);
    let _ = writeln!(out, "  backend: {}", p.backend.as_str());
    match p.backend {
        AudioGenBackend::Stock => {
            let _ = writeln!(out, "  checkpoint: {}", p.checkpoint_name);
        }
        AudioGenBackend::YuE2Comfy => {
            let _ = writeln!(
                out,
                "  checkpoint: {}",
                p.explicit_checkpoint.as_deref().unwrap_or("auto")
            );
        }
    }
    if !p.loras.is_empty() {
        let _ = writeln!(out, "  loras: {}", format_lora_summary(&p.loras));
    }
    let _ = writeln!(
        out,
        "  abc_source: {}",
        describe_abc_source(&p.abc_source, p.mode)
    );
    let display_seed = match p.backend {
        AudioGenBackend::Stock => p.seed,
        AudioGenBackend::YuE2Comfy => p.seed & YUE2_SEED_MAX,
    };
    if let Some(secs) = duration_secs {
        let _ = writeln!(out, "  duration: {secs:.2}s  seed: {display_seed}");
    } else {
        let _ = writeln!(out, "  seed: {display_seed}");
    }
    match p.backend {
        AudioGenBackend::Stock => {
            let _ = writeln!(
                out,
                "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
                p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
            );
        }
        AudioGenBackend::YuE2Comfy => {
            let _ = writeln!(out, "  sampling: ode_steps={}", p.steps);
        }
    }
    let _ = writeln!(
        out,
        "  format: {}  filename_prefix: {}",
        p.format.display_summary(),
        p.filename_prefix
    );
    let _ = writeln!(out, "  style: {}", p.style);
    out.push('\n');

    format_saved_media(&mut out, base, audios, "audio", false);

    if let Some((abc_path, abc_text)) = saved_abc {
        let _ = writeln!(
            out,
            "  abc: {} (reusable via `abc_file=\"last_abc\"`; {})",
            abc_path.display(),
            format_abc_summary_line(abc_text)
        );
    } else if let Some(err) = abc_save_error {
        let _ = writeln!(out, "  abc: (failed to save sidecar `.abc`: {err})");
    }

    out.trim_end().to_string()
}

fn finalize_music_poll(
    base: &Url,
    p: &ResolvedMusic,
    poll: PollResult,
    nodes: &MusicOutputNodes,
    output_dir: &Path,
    session_id: Option<&str>,
) -> Result<String> {
    // Filter to the SaveAudioAdvanced node when present, and never treat
    // `type == "input"` loader previews as generated audio outputs.
    let non_input: Vec<SavedMedia> = poll
        .media
        .iter()
        .filter(|m| !m.typ.eq_ignore_ascii_case("input"))
        .cloned()
        .collect();
    let audios: Vec<SavedMedia> = if let Some(save_id) = nodes.save_audio_node_id.as_deref() {
        let matched: Vec<SavedMedia> = non_input
            .iter()
            .filter(|m| m.node_id == save_id)
            .cloned()
            .collect();
        if !matched.is_empty() {
            matched
        } else {
            let persisted: Vec<SavedMedia> = non_input
                .iter()
                .filter(|m| m.typ.eq_ignore_ascii_case("output"))
                .cloned()
                .collect();
            if persisted.is_empty() {
                non_input
            } else {
                persisted
            }
        }
    } else {
        non_input
    };

    let duration_secs = extract_node_text(&poll, nodes.preview_seconds_node_id.as_deref())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);

    let parent_audio_path = match &p.abc_source {
        AbcSource::SheetSageAudio { display_source, .. } => {
            let candidate = Path::new(display_source);
            candidate.is_file().then_some(candidate)
        }
        _ => None,
    };

    let format_codec = match p.format {
        AudioFormat::Flac => "flac",
        AudioFormat::Mp3 { .. } => "mp3",
        AudioFormat::Opus { .. } => "opus",
    };

    for item in &audios {
        if let Some(path) = item.local_path.as_ref() {
            let meta = crate::audio_registry::AudioMetadata {
                duration: duration_secs,
                codec: Some(format_codec.to_string()),
                ..Default::default()
            };
            let _ = crate::audio_registry::register_generated_audio(
                session_id,
                path.clone(),
                parent_audio_path,
                meta,
            );
        }
    }

    let generated_abc = extract_node_text(&poll, nodes.preview_abc_node_id.as_deref());
    let mut saved_abc_path: Option<PathBuf> = None;
    let mut abc_save_error: Option<String> = None;

    if let Some(ref abc_text) = generated_abc {
        let dest = if let Some(ref explicit) = p.explicit_abc_output {
            explicit.clone()
        } else if let Some(local_audio) = audios.iter().find_map(|m| m.local_path.as_ref()) {
            local_audio.with_extension("abc")
        } else {
            unique_abc_path_in_dir(output_dir, "YuE2")
        };
        match save_abc_text(&dest, abc_text) {
            Ok(path) => {
                record_generated_abc_path(session_id, path.clone());
                saved_abc_path = Some(path);
            }
            Err(e) => {
                abc_save_error = Some(format!("{e:#}"));
            }
        }
    } else if let AbcSource::ProvidedAbc {
        source_path: Some(ref src_path),
        ..
    } = p.abc_source
    {
        // Keep the reused .abc file accessible as `last_abc`.
        record_generated_abc_path(session_id, src_path.clone());
    }

    Ok(format_music_result(
        base,
        p,
        &audios,
        duration_secs,
        saved_abc_path.as_deref().zip(generated_abc.as_deref()),
        abc_save_error.as_deref(),
    ))
}

// ── Action runners ───────────────────────────────────────────────────────────

async fn run_cover(args: &AudioGenArgs, ctx: &ToolContext) -> Result<String> {
    let raw_audio = args.audio.trim();
    let raw_abc_file = args.abc_file.trim();
    let raw_abc = args.abc.trim();

    // Convenience: if a `.abc` file or `last_abc` selector was passed via
    // `audio=` with `abc_file` and `abc` empty, route it as `abc_file`.
    let (eff_audio, eff_abc_file) =
        if raw_abc_file.is_empty() && raw_abc.is_empty() && looks_like_abc_reference(raw_audio) {
            ("", raw_audio)
        } else {
            (raw_audio, raw_abc_file)
        };

    let provided_count = usize::from(!eff_audio.is_empty())
        + usize::from(!eff_abc_file.is_empty())
        + usize::from(!raw_abc.is_empty());
    if provided_count == 0 {
        bail!(
            "`audio_gen cover` requires a reference `audio` file, an `abc_file` path (or `last_abc`), or inline `abc` notation. Use `audio_gen txt2music` for original music without a reference."
        );
    }
    if provided_count > 1 {
        bail!(
            "Specify only one of `audio`, `abc_file`, or inline `abc` for `audio_gen cover` (do not combine them)."
        );
    }

    let explicit_abc_output = resolve_explicit_abc_output(&args.output, ctx)?;
    let timeouts = ComfyTimeouts::for_audio(args.timeout_secs, &ctx.config.comfyui);

    // Resolve local inputs BEFORE connecting to ComfyUI so invalid paths fail fast.
    let pending_audio = if !eff_audio.is_empty() {
        Some(resolve_input_audio_or_server(eff_audio, ctx)?)
    } else {
        None
    };

    let provided_abc = if !eff_abc_file.is_empty() {
        let path = resolve_input_abc_file(eff_abc_file, ctx)?;
        let content = read_abc_file(&path)?;
        Some((content, Some(path)))
    } else if !raw_abc.is_empty() {
        Some((raw_abc.to_string(), None))
    } else {
        None
    };

    // Validate all generation parameters before uploading or contacting ComfyUI.
    let placeholder_source = if let Some((content, source_path)) = provided_abc {
        AbcSource::ProvidedAbc {
            content,
            source_path,
        }
    } else {
        let display_source = match pending_audio.as_ref() {
            Some(InputImageSource::LocalUpload(p)) => p.display().to_string(),
            Some(InputImageSource::ServerFilename(s)) => s.clone(),
            None => eff_audio.to_string(),
        };
        AbcSource::SheetSageAudio {
            server_filename: String::new(),
            display_source,
            audio_encoder_name: str_or_default(&args.audio_encoder_name, DEFAULT_AUDIO_ENCODER),
        }
    };
    let mut params = resolve_common_music_params(
        args,
        "cover",
        placeholder_source,
        YuE2Mode::Melody,
        DEFAULT_COVER_PREFIX,
        explicit_abc_output,
    )?;

    let (client, base) = build_client(&args.server_url, ctx).await?;

    if let Some(audio_src) = pending_audio {
        let display_source = match &audio_src {
            InputImageSource::LocalUpload(p) => p.display().to_string(),
            InputImageSource::ServerFilename(s) => s.clone(),
        };
        let uploaded = upload_source(&client, &base, audio_src, timeouts.download_secs).await?;
        let audio_encoder_name = str_or_default(&args.audio_encoder_name, DEFAULT_AUDIO_ENCODER);
        params.abc_source = AbcSource::SheetSageAudio {
            server_filename: uploaded,
            display_source,
            audio_encoder_name,
        };
    }

    let built = build_yue2_music_graph(&params);
    let label = format_prompt_label_str("cover", &params.style);
    let queued_summary = format_music_queued(&params);
    let output_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);
    let output_dir_cb = output_dir.clone();
    let session_id = ctx.session_id.clone();

    submit_with_bg_support_full(
        client,
        base,
        built.graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "audio_gen:cover",
            label,
            queued_header: "YuE2 music cover generation",
            queued_summary,
            completion_notice: "The generated audio path will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: AUDIO_OUTPUT_KEYS,
            output_node_id: built.nodes.save_audio_node_id.clone(),
            media_noun: "audio",
            record_last_image: false,
            parent_image_id: None,
        },
        move |base, poll| {
            finalize_music_poll(
                base,
                &params,
                poll,
                &built.nodes,
                &output_dir_cb,
                session_id.as_deref(),
            )
        },
    )
    .await
}

async fn run_txt2music(args: &AudioGenArgs, ctx: &ToolContext) -> Result<String> {
    if !args.audio.trim().is_empty()
        || !args.abc_file.trim().is_empty()
        || !args.abc.trim().is_empty()
    {
        bail!(
            "`audio_gen txt2music` does not take `audio`, `abc_file`, or `abc`. Use `audio_gen cover` when supplying reference audio or an ABC score."
        );
    }

    let explicit_abc_output = resolve_explicit_abc_output(&args.output, ctx)?;
    let use_abc_cot = args.generate_abc.unwrap_or(true);
    let abc_source = if use_abc_cot {
        AbcSource::GenerateAbc
    } else {
        AbcSource::OffMode
    };
    let params = resolve_common_music_params(
        args,
        "txt2music",
        abc_source,
        YuE2Mode::Full,
        DEFAULT_TXT2MUSIC_PREFIX,
        explicit_abc_output,
    )?;

    let timeouts = ComfyTimeouts::for_audio(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    let built = build_yue2_music_graph(&params);
    let label = format_prompt_label_str("txt2music", &params.style);
    let queued_summary = format_music_queued(&params);
    let output_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);
    let output_dir_cb = output_dir.clone();
    let session_id = ctx.session_id.clone();

    submit_with_bg_support_full(
        client,
        base,
        built.graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "audio_gen:txt2music",
            label,
            queued_header: "YuE2 text-to-music generation",
            queued_summary,
            completion_notice: "The generated audio path will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: AUDIO_OUTPUT_KEYS,
            output_node_id: built.nodes.save_audio_node_id.clone(),
            media_noun: "audio",
            record_last_image: false,
            parent_image_id: None,
        },
        move |base, poll| {
            finalize_music_poll(
                base,
                &params,
                poll,
                &built.nodes,
                &output_dir_cb,
                session_id.as_deref(),
            )
        },
    )
    .await
}

async fn run_transcribe(args: &AudioGenArgs, ctx: &ToolContext) -> Result<String> {
    let raw_audio = args.audio.trim();
    if raw_audio.is_empty() {
        bail!(
            "`audio_gen transcribe` requires `audio` (a local audio/video path, ComfyUI server filename, or session selector like `last_audio` / `last_video`)."
        );
    }
    if looks_like_abc_reference(raw_audio) {
        bail!(
            "`audio_gen transcribe` expects an audio/video file to transcribe, not an `.abc` file."
        );
    }

    let mode = YuE2Mode::parse(&args.mode, YuE2Mode::Melody)?;
    let audio_encoder_name = str_or_default(&args.audio_encoder_name, DEFAULT_AUDIO_ENCODER);
    let explicit_output = resolve_explicit_abc_output(&args.output, ctx)?;
    let audio_src = resolve_input_audio_or_server(raw_audio, ctx)?;

    let (display_source, stem_source) = match &audio_src {
        InputImageSource::LocalUpload(p) => (
            p.display().to_string(),
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("sheetsage")
                .to_string(),
        ),
        InputImageSource::ServerFilename(s) => (
            s.clone(),
            Path::new(s)
                .file_stem()
                .and_then(|st| st.to_str())
                .unwrap_or("sheetsage")
                .to_string(),
        ),
    };

    let timeouts = ComfyTimeouts::for_audio(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let server_filename = upload_source(&client, &base, audio_src, timeouts.download_secs).await?;

    let built = build_transcribe_graph(&server_filename, &audio_encoder_name, mode);
    let label = format!("transcribe [{stem_source}]");
    let output_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);
    let output_dir_cb = output_dir.clone();
    let session_id = ctx.session_id.clone();
    let preview_abc_node_id = built.nodes.preview_abc_node_id.clone();

    let queued_summary = format!(
        "  audio: {display_source}\n  audio_encoder: {audio_encoder_name}\n  mode: {}",
        mode.as_str()
    );

    // Transcribe defaults to synchronous (`wait=true`) because SheetSage2 is
    // fast and callers typically inspect or feed the `.abc` right into `cover`.
    let wait = Some(args.wait.unwrap_or(true));

    submit_with_bg_support_full(
        client,
        base,
        built.graph,
        timeouts,
        wait,
        ctx,
        SubmitSpec {
            tool_name: "audio_gen:transcribe",
            label,
            queued_header: "SheetSage2 audio-to-ABC transcription",
            queued_summary,
            completion_notice: "The transcribed `.abc` path will appear in chat automatically once transcription finishes.",
            output_dir,
            output_keys: TEXT_ONLY_OUTPUT_KEYS,
            output_node_id: None,
            media_noun: "transcription",
            record_last_image: false,
            parent_image_id: None,
        },
        move |_base, poll| {
            let abc_text = extract_node_text(&poll, preview_abc_node_id.as_deref()).ok_or_else(
                || {
                    anyhow::anyhow!(
                        "SheetSage2 completed without returning any ABC text output."
                    )
                },
            )?;

            let dest = match explicit_output {
                Some(path) => path,
                None => unique_abc_path_in_dir(&output_dir_cb, &stem_source),
            };
            let saved = save_abc_text(&dest, &abc_text)?;
            record_generated_abc_path(session_id.as_deref(), saved.clone());

            let mut out = String::new();
            let _ = writeln!(out, "SheetSage2 transcription complete:");
            let _ = writeln!(out, "  audio: {display_source}");
            let _ = writeln!(out, "  audio_encoder: {audio_encoder_name}");
            let _ = writeln!(out, "  mode: {}", mode.as_str());
            let _ = writeln!(out, "  summary: {}", format_abc_summary_line(&abc_text));
            let _ = writeln!(
                out,
                "  abc: {} (reusable via `abc_file=\"last_abc\"`)",
                saved.display()
            );
            out.push('\n');
            if abc_text.chars().count() <= INLINE_ABC_PREVIEW_MAX_CHARS {
                out.push_str(&abc_text);
            } else {
                let preview: String = abc_text
                    .chars()
                    .take(INLINE_ABC_PREVIEW_MAX_CHARS)
                    .collect();
                out.push_str(&preview);
                let _ = write!(
                    out,
                    "\n… (truncated; read full score at {})",
                    saved.display()
                );
            }
            Ok(out.trim_end().to_string())
        },
    )
    .await
}

async fn run_list_models(args: &AudioGenArgs, ctx: &ToolContext) -> Result<String> {
    list_models_for_scope(
        &ModelsListRequest {
            scope: ModelScope::Audio,
            folder: &args.folder,
            query: &args.query,
            limit: args.limit,
            server_url: &args.server_url,
        },
        ctx,
    )
    .await
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "audio_gen";
    const DESCRIPTION: &'static str = "Generate music and covers via a local or remote ComfyUI server using YuE2 and SheetSage2 (configured under `[comfyui]` in config). Actions: `cover` (generate a new cover/arrangement from a reference `audio` file — transcribed via SheetSage2 with the resulting `.abc` score automatically saved alongside the output audio — OR directly from a previously transcribed `.abc` file via `abc_file=` [accepts local paths, bare filenames in `audio_output_dir`, or session selectors `last_abc` / `abc:N`] or inline `abc=`, skipping SheetSage2 completely; requires `style=`, optional `lyrics=` — leave empty for instrumental; default `mode=\"melody\"`, `format=\"flac\"`), `txt2music` (generate original music from `style=` and optional `lyrics=`; uses `YuE2GenerateABC` CoT planning with `mode=\"full\"` by default and saves the generated `.abc` sidecar, or pass `generate_abc=false` for direct off-mode), `transcribe` (run SheetSage2 on a reference `audio=` file and save the `.abc` score locally without generating audio, defaulting to synchronous execution so the `.abc` can be inspected, edited, and reused with `cover abc_file=...`), `list_models` (list installed audio models, LoRAs, `audio_encoders`, `YuE2Options.checkpoint` labels, and detected YuE2/SheetSage2 nodes from ComfyUI, strictly scoped to `[comfyui.model_prefixes].audio`; optionally filter with `folder=` and `query=`). Pass `ar_lora=`/`ar_lora_strength=` and/or `nar_lora=`/`nar_lora_strength=` (or `loras=[{name, ar?, nar?, strength?}]`) — or `backend=\"yue2_comfy\"` — to route through `pytraveler/YuE2-ComfyUI` (`YuE2LoRA` + `YuE2Options` + `YuE2GenerateSong`), which supports both ComfyUI-layout and m-a-p-layout YuE2 LoRAs including `vae2llm`/`llm2vae` replacements. In interactive sessions, `cover` and `txt2music` submit immediately and poll/download asynchronously in the background (pass `wait=true` to block until completion). Use `/jobs` to inspect or cancel Archon background tasks, or `comfyui` (`queue`, `history`, `interrupt`) to inspect/control ComfyUI directly.";
    const SUBACTIONS: &'static [&'static str] =
        &["cover", "txt2music", "transcribe", "list_models"];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<cover|txt2music|transcribe|list_models> [style=...] [lyrics=...] [audio=...] [abc_file=...|abc=...] [mode=melody|full] [generate_abc=true|false] [backend=auto|stock|yue2_comfy] [ar_lora=...] [nar_lora=...] [ar_lora_strength=1.0] [nar_lora_strength=1.0] [loras=[...]] [format=flac|mp3|opus] [quality=V0|128k|320k] [output=...] [seed=..] [steps=32] [max_duration=360]";
    const SHORT_SUMMARY: &'static str = "Generate music and covers via ComfyUI YuE2 + SheetSage2 (cover from audio or .abc, txt2music, transcribe).";
    type Args = AudioGenArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "cover" => &["style", "audio"],
            "txt2music" => &["style", "lyrics"],
            "transcribe" => &["audio", "output"],
            "list_models" => &[],
            _ => &["style"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        match action {
            "cover" | "txt2music" => {
                let style = args
                    .get("style")
                    .or_else(|| args.get("prompt"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                Some(format_prompt_label_str(action, style))
            }
            "transcribe" => {
                let audio = args
                    .get("audio")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(a) = audio {
                    let name = Path::new(a)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(a);
                    Some(format!("transcribe [{name}]"))
                } else {
                    Some("transcribe".to_string())
                }
            }
            "list_models" => Some(format_list_models_label(args)),
            _ => Some(action.to_string()),
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            AudioGenAction::Cover => run_cover(&args, ctx).await,
            AudioGenAction::Txt2Music => run_txt2music(&args, ctx).await,
            AudioGenAction::Transcribe => run_transcribe(&args, ctx).await,
            AudioGenAction::ListModels => run_list_models(&args, ctx).await,
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{ComfyUiSettings, Config};
    use crate::tools::comfyui::{
        last_generated_abc_file, last_generated_audio_file, resolve_audio_output_dir,
    };
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn test_ctx(
        root: &Path,
        audio_output_dir: Option<&Path>,
        session_id: Option<&str>,
    ) -> ToolContext {
        let mut cfg = Config::default();
        cfg.app.http_allow_private = true;
        cfg.comfyui.allow_private = true;
        cfg.comfyui.poll_interval_ms = 50;
        if let Some(dir) = audio_output_dir {
            cfg.comfyui.audio_output_dir = dir.to_string_lossy().into_owned();
        }
        ToolContext {
            root: root.to_path_buf(),
            active_skill: None,
            session_id: session_id.map(ToString::to_string),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 8192,
        }
    }

    #[test]
    fn audio_output_dir_defaults_and_custom_paths() {
        let ws = Path::new("/tmp/ws");
        let default_dir = resolve_audio_output_dir(&ComfyUiSettings::default(), ws);
        assert!(default_dir.ends_with("archon/audio"));

        let custom = ComfyUiSettings {
            audio_output_dir: "renders/audio".into(),
            ..Default::default()
        };
        assert_eq!(
            resolve_audio_output_dir(&custom, ws),
            ws.join("renders/audio")
        );
    }

    #[test]
    fn format_and_quality_validation() {
        assert_eq!(AudioFormat::parse("", "").unwrap(), AudioFormat::Flac);
        assert_eq!(AudioFormat::parse("flac", "").unwrap(), AudioFormat::Flac);
        assert!(AudioFormat::parse("flac", "320k").is_err());

        assert_eq!(
            AudioFormat::parse("mp3", "").unwrap(),
            AudioFormat::Mp3 {
                quality: "V0".into()
            }
        );
        assert_eq!(
            AudioFormat::parse("MP3", "320k").unwrap(),
            AudioFormat::Mp3 {
                quality: "320k".into()
            }
        );
        assert!(AudioFormat::parse("mp3", "96k").is_err());

        assert_eq!(
            AudioFormat::parse("opus", "").unwrap(),
            AudioFormat::Opus {
                quality: "128k".into()
            }
        );
        assert_eq!(
            AudioFormat::parse("opus", "192k").unwrap(),
            AudioFormat::Opus {
                quality: "192k".into()
            }
        );
        assert!(AudioFormat::parse("opus", "V0").is_err());
        assert!(AudioFormat::parse("wav", "").is_err());
    }

    #[test]
    fn build_cover_graph_from_audio_wires_sheetsage_and_save_audio_advanced() {
        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "style": "soulful jazz-pop, 88 BPM",
            "lyrics": "[Verse]\nHello world",
            "seed": 42,
            "format": "mp3",
            "quality": "320k"
        }))
        .unwrap();

        let params = resolve_common_music_params(
            &args,
            "cover",
            AbcSource::SheetSageAudio {
                server_filename: "frogs_theme.mp3".into(),
                display_source: "frogs_theme.mp3".into(),
                audio_encoder_name: DEFAULT_AUDIO_ENCODER.into(),
            },
            YuE2Mode::Melody,
            DEFAULT_COVER_PREFIX,
            None,
        )
        .unwrap();

        let built = build_yue2_music_graph(&params);
        let obj = built.graph.as_object().unwrap();

        let find_node = |ct: &str| {
            obj.iter()
                .find(|(_, v)| v["class_type"].as_str() == Some(ct))
                .unwrap_or_else(|| panic!("missing node {ct}"))
        };

        let (ckpt_id, ckpt) = find_node("CheckpointLoaderSimple");
        assert_eq!(ckpt["inputs"]["ckpt_name"], DEFAULT_CHECKPOINT);

        let (load_id, load) = find_node("LoadAudio");
        assert_eq!(load["inputs"]["audio"], "frogs_theme.mp3");

        let (enc_id, enc) = find_node("AudioEncoderLoader");
        assert_eq!(enc["inputs"]["audio_encoder_name"], DEFAULT_AUDIO_ENCODER);

        let (ss_id, ss) = find_node("SheetSage2AudioToABC");
        assert_eq!(ss["inputs"]["mode"], "melody");
        assert_eq!(ss["inputs"]["audio_encoder"], json!([enc_id, 0]));
        assert_eq!(ss["inputs"]["audio"], json!([load_id, 0]));

        let preview_abc_id = built.nodes.preview_abc_node_id.as_ref().unwrap();
        assert_eq!(obj[preview_abc_id]["class_type"], "PreviewAny");
        assert_eq!(obj[preview_abc_id]["inputs"]["source"], json!([ss_id, 0]));

        let (yue2_id, yue2) = find_node("YuE2GenerateMusic");
        assert_eq!(yue2["inputs"]["clip"], json!([ckpt_id, 1]));
        assert_eq!(yue2["inputs"]["abc"], json!([preview_abc_id, 0]));
        assert_eq!(yue2["inputs"]["mode"], "melody");
        assert_eq!(yue2["inputs"]["seed"], 42);
        assert_eq!(yue2["inputs"]["style"], "soulful jazz-pop, 88 BPM");
        assert_eq!(yue2["inputs"]["lyrics"], "[Verse]\nHello world");

        let (zero_id, zero) = find_node("ConditioningZeroOut");
        assert_eq!(zero["inputs"]["conditioning"], json!([yue2_id, 0]));

        let (lat_id, lat) = find_node("EmptyYuE2LatentAudio");
        assert_eq!(lat["inputs"]["seconds"], json!([yue2_id, 1]));
        assert_eq!(lat["inputs"]["batch_size"], 1);

        let (ks_id, ks) = find_node("KSampler");
        assert_eq!(ks["inputs"]["seed"], 42);
        assert_eq!(ks["inputs"]["steps"], 32);
        assert_eq!(ks["inputs"]["cfg"], 1.0);
        assert_eq!(ks["inputs"]["sampler_name"], "dpm_2");
        assert_eq!(ks["inputs"]["scheduler"], "sgm_uniform");
        assert_eq!(ks["inputs"]["model"], json!([ckpt_id, 0]));
        assert_eq!(ks["inputs"]["positive"], json!([yue2_id, 0]));
        assert_eq!(ks["inputs"]["negative"], json!([zero_id, 0]));
        assert_eq!(ks["inputs"]["latent_image"], json!([lat_id, 0]));

        let (dec_id, dec) = find_node("VAEDecodeAudio");
        assert_eq!(dec["inputs"]["samples"], json!([ks_id, 0]));
        assert_eq!(dec["inputs"]["vae"], json!([ckpt_id, 2]));

        let save_id = built.nodes.save_audio_node_id.as_ref().unwrap();
        let save = &obj[save_id];
        assert_eq!(save["class_type"], "SaveAudioAdvanced");
        assert_eq!(save["inputs"]["audio"], json!([dec_id, 0]));
        assert_eq!(save["inputs"]["format"], "mp3");
        assert_eq!(save["inputs"]["format.quality"], "320k");
        let save_prefix = save["inputs"]["filename_prefix"].as_str().unwrap();
        assert!(
            save_prefix.starts_with("audio/") && save_prefix.ends_with("_frogs_theme_cover"),
            "unexpected save prefix: {save_prefix}"
        );
    }

    #[test]
    fn build_cover_graph_from_abc_skips_sheetsage() {
        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "style": "acoustic folk guitar",
            "seed": 7
        }))
        .unwrap();

        let abc_body = "X:1\nM:4/4\nK:Dm\n% intro\nV: Ins\nD8 A8|\n";
        let params = resolve_common_music_params(
            &args,
            "cover",
            AbcSource::ProvidedAbc {
                content: abc_body.into(),
                source_path: Some(PathBuf::from("/tmp/frogs.abc")),
            },
            YuE2Mode::Melody,
            DEFAULT_COVER_PREFIX,
            None,
        )
        .unwrap();

        let built = build_yue2_music_graph(&params);
        let obj = built.graph.as_object().unwrap();

        // Must NOT instantiate LoadAudio, AudioEncoderLoader, or SheetSage2AudioToABC.
        for forbidden in ["LoadAudio", "AudioEncoderLoader", "SheetSage2AudioToABC"] {
            assert!(
                !obj.values()
                    .any(|v| v["class_type"].as_str() == Some(forbidden)),
                "unexpected node {forbidden} in ABC-direct cover graph"
            );
        }
        assert!(built.nodes.preview_abc_node_id.is_none());

        let yue2 = obj
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateMusic"))
            .unwrap();
        assert_eq!(yue2["inputs"]["abc"], abc_body);
        assert_eq!(yue2["inputs"]["lyrics"], "");

        let save = &obj[built.nodes.save_audio_node_id.as_ref().unwrap()];
        assert_eq!(save["inputs"]["format"], "flac");
        assert!(save["inputs"].get("format.quality").is_none());
    }

    #[test]
    fn build_txt2music_graph_supports_cot_and_off_mode() {
        // CoT mode (default): chains YuE2GenerateABC -> PreviewAny -> YuE2GenerateMusic.
        let args_cot: AudioGenArgs = serde_json::from_value(json!({
            "action": "txt2music",
            "style": "synthwave instrumental, 118 BPM",
            "seed": 11
        }))
        .unwrap();
        let params_cot = resolve_common_music_params(
            &args_cot,
            "txt2music",
            AbcSource::GenerateAbc,
            YuE2Mode::Full,
            DEFAULT_TXT2MUSIC_PREFIX,
            None,
        )
        .unwrap();
        let built_cot = build_yue2_music_graph(&params_cot);
        let obj_cot = built_cot.graph.as_object().unwrap();
        let gen_abc = obj_cot
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateABC"))
            .expect("expected YuE2GenerateABC node");
        assert_eq!(gen_abc["inputs"]["mode"], "full");
        assert_eq!(gen_abc["inputs"]["seed"], 11);
        assert!(built_cot.nodes.preview_abc_node_id.is_some());

        // Off-mode: skips YuE2GenerateABC, passes abc="" and default cfg_scale=1.01.
        let params_off = resolve_common_music_params(
            &args_cot,
            "txt2music",
            AbcSource::OffMode,
            YuE2Mode::Full,
            DEFAULT_TXT2MUSIC_PREFIX,
            None,
        )
        .unwrap();
        assert!((params_off.cfg_scale - DEFAULT_OFF_MODE_CFG_SCALE).abs() < 1e-9);
        let built_off = build_yue2_music_graph(&params_off);
        let obj_off = built_off.graph.as_object().unwrap();
        assert!(
            !obj_off
                .values()
                .any(|v| v["class_type"].as_str() == Some("YuE2GenerateABC"))
        );
        let yue2 = obj_off
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateMusic"))
            .unwrap();
        assert_eq!(yue2["inputs"]["abc"], "");
        assert_eq!(yue2["inputs"]["cfg_scale"], DEFAULT_OFF_MODE_CFG_SCALE);
    }

    #[test]
    fn summarize_abc_extracts_header_and_sections() {
        let abc = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=125\nK:G#m\n% intro\nV: Ins\nZ|\n% verse\nV: Vocal\nd'6|\n% chorus\nV: Vocal\ng'8|\n";
        let s = summarize_abc(abc);
        assert_eq!(s.meter.as_deref(), Some("4/4"));
        assert_eq!(s.tempo.as_deref(), Some("1/4=125"));
        assert_eq!(s.key.as_deref(), Some("G#m"));
        assert_eq!(s.sections, vec!["intro", "verse", "chorus"]);
        assert_eq!(s.lines, 15);
    }

    #[test]
    fn tool_meta_exposes_expected_subactions_and_labels() {
        assert_eq!(Tool::NAME, "audio_gen");
        assert_eq!(
            Tool::SUBACTIONS,
            &["cover", "txt2music", "transcribe", "list_models"]
        );
        assert_eq!(
            Tool::header_label(&json!({"action": "cover", "style": "lo-fi jazz"})).as_deref(),
            Some("cover [lo-fi jazz]")
        );
        assert_eq!(
            Tool::header_label(&json!({"action": "transcribe", "audio": "/tmp/frogs_theme.mp3"}))
                .as_deref(),
            Some("transcribe [frogs_theme.mp3]")
        );
    }

    /// Minimal HTTP/1.1 mock ComfyUI server supporting `/api/upload/image`,
    /// `/api/prompt`, `/api/history/{id}`, `/api/view`, and `/api/object_info`.
    async fn spawn_mock_comfyui(
        captured_prompts: Arc<Mutex<Vec<Value>>>,
        uploaded_names: Arc<Mutex<Vec<String>>>,
        transcribed_abc: String,
    ) -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let mut prompt_seq = 0usize;
            while let Ok((mut stream, _)) = listener.accept().await {
                let captured = captured_prompts.clone();
                let uploaded = uploaded_names.clone();
                let abc = transcribed_abc.clone();
                prompt_seq += 1;
                let seq = prompt_seq;

                tokio::spawn(async move {
                    // Read full HTTP request (headers + Content-Length body).
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let header_end = loop {
                        let n = match stream.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                    let content_len: usize = header_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse().ok())?
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + content_len {
                        let n = match stream.read(&mut chunk).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    let req_line = header_str.lines().next().unwrap_or("");
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");
                    let body = &buf[header_end..];

                    let (status, content_type, resp_body): (&str, &str, Vec<u8>) = if method
                        == "POST"
                        && path == "/api/upload/image"
                    {
                        let body_str = String::from_utf8_lossy(body);
                        let fname = body_str
                            .split("filename=\"")
                            .nth(1)
                            .and_then(|s| s.split('"').next())
                            .unwrap_or("uploaded.mp3")
                            .to_string();
                        uploaded.lock().unwrap().push(fname.clone());
                        (
                            "200 OK",
                            "application/json",
                            json!({ "name": fname, "subfolder": "", "type": "input" })
                                .to_string()
                                .into_bytes(),
                        )
                    } else if method == "POST" && path == "/api/prompt" {
                        let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
                        let prompt_graph = parsed["prompt"].clone();
                        let pid = format!("pid-{seq}");
                        captured.lock().unwrap().push(json!({
                            "prompt_id": pid,
                            "graph": prompt_graph,
                        }));
                        (
                            "200 OK",
                            "application/json",
                            json!({ "prompt_id": format!("pid-{seq}") })
                                .to_string()
                                .into_bytes(),
                        )
                    } else if method == "GET" && path.starts_with("/api/history/") {
                        let pid = path.trim_start_matches("/api/history/");
                        let graph_opt = captured
                            .lock()
                            .unwrap()
                            .iter()
                            .find(|e| e["prompt_id"].as_str() == Some(pid))
                            .map(|e| e["graph"].clone());

                        let mut outputs = serde_json::Map::new();
                        if let Some(graph) = graph_opt.and_then(|g| g.as_object().cloned()) {
                            for (nid, node) in &graph {
                                match node["class_type"].as_str() {
                                    Some("PreviewAny") => {
                                        // Distinguish ABC preview vs seconds preview by source node class.
                                        let src_id = node["inputs"]["source"]
                                            .as_array()
                                            .and_then(|a| a.first())
                                            .and_then(Value::as_str);
                                        let src_ct = src_id
                                            .and_then(|sid| graph.get(sid))
                                            .and_then(|n| n["class_type"].as_str());
                                        if matches!(
                                            src_ct,
                                            Some(
                                                "SheetSage2AudioToABC"
                                                    | "YuE2GenerateABC"
                                                    | "YuE2GenerateSong"
                                            )
                                        ) {
                                            outputs.insert(nid.clone(), json!({ "text": [abc] }));
                                        } else {
                                            outputs
                                                .insert(nid.clone(), json!({ "text": ["106.52"] }));
                                        }
                                    }
                                    Some("SaveAudioAdvanced") => {
                                        let fmt =
                                            node["inputs"]["format"].as_str().unwrap_or("flac");
                                        outputs.insert(
                                                nid.clone(),
                                                json!({
                                                    "audio": [{
                                                        "filename": format!("YuE2_cover_{seq:05}.{fmt}"),
                                                        "subfolder": "audio",
                                                        "type": "output"
                                                    }]
                                                }),
                                            );
                                    }
                                    _ => {}
                                }
                            }
                        }
                        let hist = json!({
                            pid: {
                                "status": { "status_str": "success", "completed": true },
                                "outputs": outputs
                            }
                        });
                        ("200 OK", "application/json", hist.to_string().into_bytes())
                    } else if method == "GET" && path.starts_with("/api/view") {
                        (
                            "200 OK",
                            "application/octet-stream",
                            b"fLaC-fake-audio".to_vec(),
                        )
                    } else if method == "GET" && path == "/api/object_info" {
                        let info = json!({
                            "CheckpointLoaderSimple": {
                                "input": {
                                    "required": {
                                        "ckpt_name": [["yue2/yue2_3b_int8_convrot.safetensors"]]
                                    }
                                }
                            },
                            "AudioEncoderLoader": {
                                "input": {
                                    "required": {
                                        "audio_encoder_name": [["sheetsage2_bf16.safetensors"]]
                                    }
                                }
                            },
                            "YuE2GenerateMusic": {},
                            "SheetSage2AudioToABC": {}
                        });
                        ("200 OK", "application/json", info.to_string().into_bytes())
                    } else {
                        ("404 Not Found", "text/plain", b"not found".to_vec())
                    };

                    let header = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        resp_body.len()
                    );
                    let _ = stream.write_all(header.as_bytes()).await;
                    let _ = stream.write_all(&resp_body).await;
                });
            }
        });

        addr
    }

    #[tokio::test]
    async fn e2e_cover_from_audio_saves_abc_sidecar_and_reuses_last_abc() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let audio_out = tmp.path().join("audio_out");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&audio_out).unwrap();

        let song_path = ws.join("frogs_theme.mp3");
        std::fs::write(&song_path, b"ID3-fake-mp3").unwrap();

        let sample_abc = "X:1\nM:4/4\nQ:1/4=125\nK:G#m\n% intro\nV: Ins\ng2f2g4|\n".to_string();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let uploaded = Arc::new(Mutex::new(Vec::new()));
        let addr = spawn_mock_comfyui(captured.clone(), uploaded.clone(), sample_abc.clone()).await;

        let ctx = test_ctx(&ws, Some(&audio_out), Some("sess-audio-e2e"));

        // 1. Cover from local audio file: uploads audio, runs SheetSage2, downloads FLAC, saves .abc sidecar.
        let args1: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "audio": "frogs_theme.mp3",
            "style": "soulful jazz-pop, 88 BPM",
            "lyrics": "[Verse]\nMidnight rain",
            "seed": 100,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out1 = Tool::execute(args1, &ctx).await.unwrap();
        assert!(out1.contains("YuE2 cover complete:"), "got:\n{out1}");
        assert!(out1.contains("duration: 106.52s"), "got:\n{out1}");
        assert!(out1.contains("abc_file=\"last_abc\""), "got:\n{out1}");
        assert_eq!(uploaded.lock().unwrap().as_slice(), &["frogs_theme.mp3"]);

        let saved_audio = last_generated_audio_file("sess-audio-e2e").unwrap();
        assert!(saved_audio.is_file());
        assert_eq!(
            saved_audio.extension().and_then(|e| e.to_str()),
            Some("flac")
        );

        let saved_abc = last_generated_abc_file("sess-audio-e2e").unwrap();
        assert!(saved_abc.is_file());
        assert_eq!(saved_abc.with_extension("flac"), saved_audio);
        assert_eq!(std::fs::read_to_string(&saved_abc).unwrap(), sample_abc);

        // 2. Cover reusing `abc_file: "last_abc"`: skips upload & SheetSage2, feeds ABC directly.
        let args2: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "abc_file": "last_abc",
            "style": "heavy metal orchestra, 140 BPM",
            "seed": 200,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out2 = Tool::execute(args2, &ctx).await.unwrap();
        assert!(out2.contains("YuE2 cover complete:"), "got:\n{out2}");
        // Still only 1 upload (from step 1).
        assert_eq!(uploaded.lock().unwrap().len(), 1);

        let prompts = captured.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        let graph2 = prompts[1]["graph"].as_object().unwrap();
        assert!(
            !graph2
                .values()
                .any(|v| v["class_type"].as_str() == Some("SheetSage2AudioToABC"))
        );
        let yue2_2 = graph2
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateMusic"))
            .unwrap();
        assert_eq!(yue2_2["inputs"]["abc"], sample_abc);
    }

    #[tokio::test]
    async fn e2e_transcribe_saves_abc_without_clobbering_and_cover_accepts_abc_via_audio_shorthand()
    {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let audio_out = tmp.path().join("audio_out");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&audio_out).unwrap();

        let song_path = ws.join("theme.wav");
        std::fs::write(&song_path, b"RIFF-fake-wav").unwrap();

        let sample_abc = "X:1\nM:3/4\nQ:1/4=96\nK:Cm\n% intro\nV: Ins\nC8 G8|\n".to_string();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let uploaded = Arc::new(Mutex::new(Vec::new()));
        let addr = spawn_mock_comfyui(captured.clone(), uploaded.clone(), sample_abc.clone()).await;

        let ctx = test_ctx(&ws, Some(&audio_out), Some("sess-transcribe-e2e"));

        // 1. Transcribe once -> writes `theme.abc`.
        let t1: AudioGenArgs = serde_json::from_value(json!({
            "action": "transcribe",
            "audio": "theme.wav",
            "mode": "full",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out1 = Tool::execute(t1, &ctx).await.unwrap();
        assert!(
            out1.contains("SheetSage2 transcription complete:"),
            "got:\n{out1}"
        );
        assert!(out1.contains("key=Cm"), "got:\n{out1}");
        let abc1 = audio_out.join("theme.abc");
        assert!(abc1.is_file());
        assert_eq!(std::fs::read_to_string(&abc1).unwrap(), sample_abc);

        // 2. Transcribe again -> writes `theme_2.abc` instead of clobbering `theme.abc`.
        let t2: AudioGenArgs = serde_json::from_value(json!({
            "action": "transcribe",
            "audio": "theme.wav",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let _ = Tool::execute(t2, &ctx).await.unwrap();
        assert!(audio_out.join("theme_2.abc").is_file());

        // 3. Cover passing bare `.abc` filename via `audio=` shorthand also works cleanly!
        let c3: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "audio": "theme.abc",
            "style": "cinematic strings",
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out3 = Tool::execute(c3, &ctx).await.unwrap();
        assert!(out3.contains("YuE2 cover complete:"), "got:\n{out3}");

        // Confirm graph 3 had no SheetSage2 node and received the ABC file contents.
        let prompts = captured.lock().unwrap();
        let graph3 = prompts[2]["graph"].as_object().unwrap();
        assert!(
            !graph3
                .values()
                .any(|v| v["class_type"].as_str() == Some("SheetSage2AudioToABC"))
        );
        let yue2_3 = graph3
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateMusic"))
            .unwrap();
        assert_eq!(yue2_3["inputs"]["abc"], sample_abc);
    }

    #[tokio::test]
    async fn e2e_list_models_reports_checkpoints_and_audio_encoders() {
        let tmp = tempfile::tempdir().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let uploaded = Arc::new(Mutex::new(Vec::new()));
        let addr = spawn_mock_comfyui(captured, uploaded, String::new()).await;
        let ctx = test_ctx(tmp.path(), None, None);

        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "list_models",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### yue2/ (1)"), "got:\n{out}");
        assert!(
            out.contains("yue2/yue2_3b_int8_convrot.safetensors"),
            "got:\n{out}"
        );
        assert!(out.contains("### audio_encoders (1)"), "got:\n{out}");
        assert!(out.contains("sheetsage2_bf16.safetensors"), "got:\n{out}");
        assert!(
            out.contains("Detected audio nodes: YuE2GenerateMusic, SheetSage2AudioToABC"),
            "got:\n{out}"
        );
    }

    #[tokio::test]
    async fn validation_rejects_conflicting_or_missing_inputs() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(tmp.path(), None, None);

        // Cover without audio/abc_file/abc fails fast.
        let missing: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "style": "jazz"
        }))
        .unwrap();
        assert!(Tool::execute(missing, &ctx).await.is_err());

        // Cover with both audio and abc fails fast.
        let both: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "style": "jazz",
            "audio": "a.mp3",
            "abc": "X:1\nK:C\nC4|"
        }))
        .unwrap();
        assert!(Tool::execute(both, &ctx).await.is_err());

        // txt2music with audio fails fast and points to cover.
        let wrong_action: AudioGenArgs = serde_json::from_value(json!({
            "action": "txt2music",
            "style": "jazz",
            "audio": "a.mp3"
        }))
        .unwrap();
        let err = Tool::execute(wrong_action, &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("audio_gen cover"), "got: {err}");

        // transcribe with .abc file fails fast.
        let bad_transcribe: AudioGenArgs = serde_json::from_value(json!({
            "action": "transcribe",
            "audio": "score.abc"
        }))
        .unwrap();
        assert!(Tool::execute(bad_transcribe, &ctx).await.is_err());
    }

    #[test]
    fn build_yue2_comfy_graph_wires_ar_and_nar_loras_for_txt2music_and_covers() {
        // 1. txt2music with infinite_radio's two LoRAs auto-selects yue2_comfy backend.
        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "txt2music",
            "style": "165 BPM, atmospheric jungle, purely instrumental",
            "ar_lora": "yue2/ar_lora_inst_v3abc.safetensors",
            "ar_lora_strength": 1.0,
            "nar_lora": "yue2/nar_lora_joint_v4.safetensors",
            "nar_lora_strength": 0.85,
            "seed": 18_446_744_073_709_551_615u64,
            "format": "opus",
            "quality": "192k"
        }))
        .unwrap();

        let params = resolve_common_music_params(
            &args,
            "txt2music",
            AbcSource::GenerateAbc,
            YuE2Mode::Full,
            DEFAULT_TXT2MUSIC_PREFIX,
            None,
        )
        .unwrap();
        assert_eq!(params.backend, AudioGenBackend::YuE2Comfy);
        assert_eq!(params.loras.len(), 2);

        let built = build_yue2_music_graph(&params);
        let obj = built.graph.as_object().unwrap();

        let find_node = |ct: &str| {
            obj.iter()
                .find(|(_, v)| v["class_type"].as_str() == Some(ct))
                .unwrap_or_else(|| panic!("missing node {ct}"))
        };

        // Must NOT instantiate stock checkpoint/sampler nodes.
        for forbidden in [
            "CheckpointLoaderSimple",
            "YuE2GenerateABC",
            "YuE2GenerateMusic",
            "KSampler",
        ] {
            assert!(
                !obj.values()
                    .any(|v| v["class_type"].as_str() == Some(forbidden)),
                "unexpected stock node {forbidden} in yue2_comfy graph"
            );
        }

        let (opts_id, opts) = find_node("YuE2Options");
        assert_eq!(opts["inputs"]["cot"], "full");
        assert_eq!(opts["inputs"]["max_seconds"], 0.0);
        assert_eq!(opts["inputs"]["cfg_scale"], 0.0);
        assert_eq!(opts["inputs"]["ode_steps"], 32);
        assert_eq!(opts["inputs"]["checkpoint"], "auto");

        let (lora_id, lora) = find_node("YuE2LoRA");
        let rows: Vec<Value> =
            serde_json::from_str(lora["inputs"]["loras"].as_str().unwrap()).unwrap();
        assert_eq!(
            rows,
            vec![
                json!({
                    "name": "yue2/ar_lora_inst_v3abc.safetensors",
                    "ar": 1.0,
                    "nar": 0.0,
                    "on": true
                }),
                json!({
                    "name": "yue2/nar_lora_joint_v4.safetensors",
                    "ar": 0.0,
                    "nar": 0.85,
                    "on": true
                }),
            ]
        );

        let (song_id, song) = find_node("YuE2GenerateSong");
        assert_eq!(song["inputs"]["options"], json!([opts_id, 0]));
        assert_eq!(song["inputs"]["lora"], json!([lora_id, 0]));
        assert_eq!(song["inputs"]["seed"], json!(YUE2_SEED_MAX));
        assert!(song["inputs"].get("score_abc").is_none());

        let preview_abc_id = built.nodes.preview_abc_node_id.as_ref().unwrap();
        assert_eq!(obj[preview_abc_id]["class_type"], "PreviewAny");
        assert_eq!(obj[preview_abc_id]["inputs"]["source"], json!([song_id, 1]));

        let save = &obj[built.nodes.save_audio_node_id.as_ref().unwrap()];
        assert_eq!(save["class_type"], "SaveAudioAdvanced");
        assert_eq!(save["inputs"]["audio"], json!([song_id, 0]));
        assert_eq!(save["inputs"]["format"], "opus");
        assert_eq!(save["inputs"]["format.quality"], "192k");

        // 2. cover from inline ABC skips SheetSage2 and wires score_abc directly.
        let abc_body = "X:1\nM:4/4\nK:Cm\nC4 G4|\n";
        let cover_args: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "style": "synthwave",
            "ar_lora": "yue2/both.safetensors",
            "nar_lora": "yue2/both.safetensors",
            "ar_lora_strength": 0.9,
            "nar_lora_strength": 0.7,
            "max_duration": 180.0,
            "cfg_scale": 1.2,
            "checkpoint_name": "checkpoints/yue2/yue2_3b_bf16.safetensors",
            "seed": 9
        }))
        .unwrap();
        let cover_params = resolve_common_music_params(
            &cover_args,
            "cover",
            AbcSource::ProvidedAbc {
                content: abc_body.into(),
                source_path: None,
            },
            YuE2Mode::Melody,
            DEFAULT_COVER_PREFIX,
            None,
        )
        .unwrap();
        // Same LoRA file in ar_lora and nar_lora merges into one row.
        assert_eq!(
            cover_params.loras,
            vec![ResolvedYuE2Lora {
                name: "yue2/both.safetensors".into(),
                ar: 0.9,
                nar: 0.7,
            }]
        );
        let cover_built = build_yue2_music_graph(&cover_params);
        let cover_obj = cover_built.graph.as_object().unwrap();
        assert!(cover_built.nodes.preview_abc_node_id.is_none());
        let cover_opts = cover_obj
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2Options"))
            .unwrap();
        assert_eq!(cover_opts["inputs"]["cot"], "melody");
        assert_eq!(cover_opts["inputs"]["max_seconds"], 180.0);
        assert_eq!(cover_opts["inputs"]["cfg_scale"], 1.2);
        assert_eq!(
            cover_opts["inputs"]["checkpoint"],
            "checkpoints/yue2/yue2_3b_bf16.safetensors"
        );
        let cover_song = cover_obj
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateSong"))
            .unwrap();
        assert_eq!(cover_song["inputs"]["score_abc"], abc_body);

        // 3. cover from audio wires SheetSage2 -> PreviewAny -> YuE2GenerateSong.score_abc.
        let audio_cover_params = resolve_common_music_params(
            &serde_json::from_value::<AudioGenArgs>(json!({
                "action": "cover",
                "style": "jazz",
                "backend": "yue2_comfy",
                "loras": [
                    { "name": "yue2/ar_lora_inst_v3abc.safetensors", "strength": 0.6 },
                    { "name": "yue2/disabled.safetensors", "on": false }
                ]
            }))
            .unwrap(),
            "cover",
            AbcSource::SheetSageAudio {
                server_filename: "ref.mp3".into(),
                display_source: "ref.mp3".into(),
                audio_encoder_name: DEFAULT_AUDIO_ENCODER.into(),
            },
            YuE2Mode::Melody,
            DEFAULT_COVER_PREFIX,
            None,
        )
        .unwrap();
        assert_eq!(
            audio_cover_params.loras,
            vec![ResolvedYuE2Lora {
                name: "yue2/ar_lora_inst_v3abc.safetensors".into(),
                ar: 0.6,
                nar: 0.6,
            }]
        );
        let audio_cover_built = build_yue2_music_graph(&audio_cover_params);
        let ac_obj = audio_cover_built.graph.as_object().unwrap();
        let ac_preview = audio_cover_built
            .nodes
            .preview_abc_node_id
            .as_ref()
            .unwrap();
        let ac_song = ac_obj
            .values()
            .find(|v| v["class_type"].as_str() == Some("YuE2GenerateSong"))
            .unwrap();
        assert_eq!(ac_song["inputs"]["score_abc"], json!([ac_preview, 0]));
    }

    #[test]
    fn yue2_comfy_validation_rejects_invalid_combinations_and_limits() {
        let bad_cases = [
            // stock backend cannot load LoRAs
            json!({ "action": "txt2music", "style": "jazz", "backend": "stock", "ar_lora": "yue2/a.safetensors" }),
            // conflicting loras + ar_lora
            json!({ "action": "txt2music", "style": "jazz", "ar_lora": "yue2/a.safetensors", "loras": [{ "name": "yue2/b.safetensors" }] }),
            // orphan strength
            json!({ "action": "txt2music", "style": "jazz", "ar_lora_strength": 0.5 }),
            json!({ "action": "txt2music", "style": "jazz", "nar_lora_strength": 0.5 }),
            // strength out of [-10, 10]
            json!({ "action": "txt2music", "style": "jazz", "ar_lora": "yue2/a.safetensors", "ar_lora_strength": 11.0 }),
            // YuE2-ComfyUI parameter bounds
            json!({ "action": "txt2music", "style": "jazz", "backend": "yue2_comfy", "max_duration": 400.0 }),
            json!({ "action": "txt2music", "style": "jazz", "backend": "yue2_comfy", "steps": 4 }),
            json!({ "action": "txt2music", "style": "jazz", "backend": "yue2_comfy", "top_k": 2000 }),
            json!({ "action": "txt2music", "style": "jazz", "backend": "yue2_comfy", "cfg_scale": 25.0 }),
            json!({ "action": "txt2music", "style": "jazz", "backend": "yue2_comfy", "repetition_penalty": 0.05 }),
            json!({ "action": "txt2music", "style": "jazz", "backend": "unknown" }),
        ];

        for case in bad_cases {
            let args: AudioGenArgs = serde_json::from_value(case.clone()).unwrap();
            assert!(
                resolve_common_music_params(
                    &args,
                    "txt2music",
                    AbcSource::GenerateAbc,
                    YuE2Mode::Full,
                    DEFAULT_TXT2MUSIC_PREFIX,
                    None,
                )
                .is_err(),
                "expected error for case: {case}"
            );
        }
    }

    #[tokio::test]
    async fn list_models_includes_yue2_options_checkpoints_only() {
        use axum::{Json, Router, routing::get};

        let info = json!({
            "CheckpointLoaderSimple": {
                "input": { "required": { "ckpt_name": [["yue2/yue2_3b_int8_convrot.safetensors", "sdxl/other.safetensors"]] } }
            },
            "YuE2Options": {
                "input": {
                    "required": { "cot": [["full", "melody", "off"]] },
                    "optional": {
                        "vae": [["standard", "legacy"]],
                        "checkpoint": [["auto", "checkpoints/yue2/yue2_3b_bf16.safetensors", "checkpoints/sdxl/other.safetensors"]]
                    }
                }
            },
            "YuE2LoRA": {},
            "YuE2GenerateSong": {}
        });
        let app = Router::new().route("/api/object_info", get(move || async move { Json(info) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(tmp.path(), None, None);
        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "list_models",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### YuE2Options.checkpoint"), "got:\n{out}");
        assert!(
            out.contains("checkpoints/yue2/yue2_3b_bf16.safetensors"),
            "got:\n{out}"
        );
        assert!(
            !out.contains("checkpoints/sdxl/other.safetensors"),
            "non-audio ckpt leaked:\n{out}"
        );
        assert!(
            !out.contains("sdxl/other.safetensors"),
            "non-audio ckpt leaked:\n{out}"
        );
        assert!(
            !out.contains("melody"),
            "unexpected cot enum in list_models:\n{out}"
        );
        assert!(
            !out.contains("legacy"),
            "unexpected vae enum in list_models:\n{out}"
        );
        assert!(
            out.contains("Detected audio nodes: YuE2LoRA, YuE2Options, YuE2GenerateSong"),
            "got:\n{out}"
        );

        handle.abort();
    }

    #[tokio::test]
    async fn e2e_yue2_comfy_txt2music_with_loras_saves_audio_and_abc() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let audio_out = tmp.path().join("audio_out");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&audio_out).unwrap();

        let sample_abc = "X:1\nM:4/4\nQ:1/4=140\nK:Am\n% intro\nV: Ins\nA4 E4|\n".to_string();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let uploaded = Arc::new(Mutex::new(Vec::new()));
        let addr = spawn_mock_comfyui(captured.clone(), uploaded, sample_abc.clone()).await;

        let ctx = test_ctx(&ws, Some(&audio_out), Some("sess-yue2-comfy-e2e"));
        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "txt2music",
            "style": "140 BPM, acid techno, purely instrumental",
            "ar_lora": "yue2/ar_lora_inst_v3abc.safetensors",
            "nar_lora": "yue2/nar_lora_joint_v4.safetensors",
            "seed": 303303,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("backend: yue2_comfy"), "got:\n{out}");
        assert!(
            out.contains("yue2/ar_lora_inst_v3abc.safetensors (ar=1, nar=0)"),
            "got:\n{out}"
        );
        assert!(
            out.contains("yue2/nar_lora_joint_v4.safetensors (ar=0, nar=1)"),
            "got:\n{out}"
        );
        assert!(out.contains("abc_file=\"last_abc\""), "got:\n{out}");

        let saved_abc = last_generated_abc_file("sess-yue2-comfy-e2e").unwrap();
        assert_eq!(std::fs::read_to_string(&saved_abc).unwrap(), sample_abc);
    }

    #[tokio::test]
    async fn e2e_cover_ignores_load_audio_ui_preview_and_only_downloads_save_node() {
        use axum::{
            Json, Router,
            extract::Query,
            routing::{get, post},
        };
        use std::collections::HashMap;

        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let audio_out = tmp.path().join("audio_out");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&audio_out).unwrap();

        let src_audio = audio_out.join("source_ref.flac");
        let original_bytes = b"ORIGINAL-REF-AUDIO-BYTES";
        std::fs::write(&src_audio, original_bytes).unwrap();

        let sid = "sess-audio-cover-save-node-filter";
        let a1 = crate::audio_registry::attach_audio(
            sid,
            &src_audio,
            crate::audio_registry::AudioMetadata::default(),
        )
        .unwrap();
        assert_eq!(a1.id, 1);

        let node_ids: Arc<Mutex<(String, String, Option<String>)>> =
            Arc::new(Mutex::new((String::new(), String::new(), None)));
        let viewed_files: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let ids_prompt = node_ids.clone();
        let ids_hist = node_ids.clone();
        let viewed_ref = viewed_files.clone();

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(|_body: axum::body::Bytes| async {
                    Json(json!({ "name": "source_ref.flac", "subfolder": "" }))
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let ids = ids_prompt.clone();
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        let prompt = parsed.get("prompt").unwrap();
                        let obj = prompt.as_object().unwrap();
                        let load_id = obj
                            .iter()
                            .find_map(|(k, v)| (v["class_type"] == "LoadAudio").then(|| k.clone()))
                            .unwrap();
                        let save_id = obj
                            .iter()
                            .find_map(|(k, v)| {
                                (v["class_type"] == "SaveAudioAdvanced").then(|| k.clone())
                            })
                            .unwrap();
                        let preview_id = obj.iter().find_map(|(k, v)| {
                            (v["class_type"] == "PreviewAny").then(|| k.clone())
                        });
                        *ids.lock().unwrap() = (load_id, save_id, preview_id);
                        Json(json!({ "prompt_id": "yue2-cover-filter" }))
                    }
                }),
            )
            .route(
                "/api/history/yue2-cover-filter",
                get(move || {
                    let ids = ids_hist.clone();
                    async move {
                        let (load_id, save_id, preview_id) = ids.lock().unwrap().clone();
                        let mut outputs = serde_json::Map::new();
                        // LoadAudio emits a UI preview entry for the uploaded reference audio.
                        outputs.insert(
                            load_id,
                            json!({
                                "audio": [{
                                    "filename": "source_ref.flac",
                                    "subfolder": "",
                                    "type": "input"
                                }]
                            }),
                        );
                        if let Some(pid) = preview_id {
                            outputs.insert(pid, json!({ "text": ["X:1\nK:C\nC4 D4|\n"] }));
                        }
                        outputs.insert(
                            save_id,
                            json!({
                                "audio": [{
                                    "filename": "YuE2_cover_00001_.flac",
                                    "subfolder": "audio",
                                    "type": "output"
                                }]
                            }),
                        );
                        Json(json!({
                            "yue2-cover-filter": {
                                "status": { "status_str": "success", "completed": true },
                                "outputs": Value::Object(outputs)
                            }
                        }))
                    }
                }),
            )
            .route(
                "/api/view",
                get(move |Query(params): Query<HashMap<String, String>>| {
                    let viewed = viewed_ref.clone();
                    async move {
                        let fname = params.get("filename").cloned().unwrap_or_default();
                        viewed.lock().unwrap().push(fname);
                        b"fLaC-GENERATED-COVER".to_vec()
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let ctx = test_ctx(&ws, Some(&audio_out), Some(sid));
        let args: AudioGenArgs = serde_json::from_value(json!({
            "action": "cover",
            "audio": "a#1",
            "style": "acoustic folk, warm guitar",
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("YuE2_cover_00001_.flac"), "got:\n{out}");
        assert_eq!(
            *viewed_files.lock().unwrap(),
            vec!["YuE2_cover_00001_.flac".to_string()],
            "must never download LoadAudio input preview"
        );
        assert_eq!(
            std::fs::read(&src_audio).unwrap(),
            original_bytes,
            "source reference audio on disk must remain untouched"
        );

        let expected_gen = dunce::canonicalize(audio_out.join("YuE2_cover_00001_.flac")).unwrap();
        let a2 = crate::audio_registry::get_by_id(sid, 2).unwrap();
        assert_eq!(a2.path, expected_gen);
        assert_eq!(a2.parent_id, Some(1));

        handle.abort();
    }
}
