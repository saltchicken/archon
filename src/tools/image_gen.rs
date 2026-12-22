//! `image_gen` — generate and edit images via a local or remote ComfyUI server.
//!
//! This tool encapsulates ComfyUI image workflows — Qwen Image 2.1 image
//! editing (`edit`) and text-to-image (`txt2img`) — (upload attached
//! image when needed, submit a node graph to `/prompt`, poll `/history/{id}`
//! until it finishes, download the output to the configured image output
//! directory, and report the saved image path or `/view` URL) so callers no
//! longer need the manual `curl`-based ComfyUI skill.

use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::progress::TOOL_PROGRESS_TX,
    executor::utils::http::{SsrfPolicy, build_pinned_client_with_headers, validate_public_url},
};
use crate::config::{ComfyUiSettings, same_origin_url};
use crate::engine::{
    BackgroundTaskSpec, EngineEvent, background::format_background_task_list, cancel_hook,
};
use anyhow::{Context, Result, bail};
use reqwest::header::{self, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Url};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CLIENT_ID: &str = "archon";
const DEFAULT_WIDTH: u32 = 1024;
const DEFAULT_HEIGHT: u32 = 1024;

// ── Qwen Image 2.1 edit defaults ─────────────────────────────────────────────
const EDIT_DEFAULT_UNET: &str = "qwen_image_2.1_int8_convrot.safetensors";
const EDIT_DEFAULT_CLIP: &str = "qwen3vl_8b_int8_convrot.safetensors";
const EDIT_DEFAULT_VAE: &str = "qwen_image_2.1_vae_bf16.safetensors";
const EDIT_DEFAULT_STEPS: u32 = 25;
const EDIT_DEFAULT_CFG: f64 = 1.0;
const EDIT_DEFAULT_SAMPLER: &str = "euler";
const EDIT_DEFAULT_SCHEDULER: &str = "simple";
const EDIT_DEFAULT_DENOISE: f64 = 1.0;

// ── Krea2 Turbo defaults (from krea2.json) ───────────────────────────────────
const KREA2_DEFAULT_UNET: &str = "krea2_turbo_fp8_scaled.safetensors";
const KREA2_DEFAULT_CLIP: &str = "qwen3vl_4b_fp8_scaled.safetensors";
const KREA2_DEFAULT_VAE: &str = "qwen_image_vae.safetensors";
const KREA2_DEFAULT_LORA: &str = "krea2/krea2_darkbrush.safetensors";
const KREA2_DEFAULT_LORA_STRENGTH: f64 = 0.8;
const KREA2_DEFAULT_LORA_TRIGGER: &str = "muted minimalist sketch style";
const KREA2_DEFAULT_STEPS: u32 = 8;
const KREA2_DEFAULT_CFG: f64 = 1.0;
const KREA2_DEFAULT_SAMPLER: &str = "euler";
const KREA2_DEFAULT_SCHEDULER: &str = "simple";
const KREA2_DEFAULT_DENOISE: f64 = 1.0;
const KREA2_DEFAULT_FILENAME_PREFIX: &str = "Krea2_turbo";
/// Default denoise for the `img2img` action (image-to-image). Lower than
/// the t2i default so the input image's structure is preserved rather than fully
/// re-generated; override with `denoise=` (1.0 = full re-generation, 0.0 = no change).
const KREA2_IMG2IMG_DEFAULT_DENOISE: f64 = 0.75;

/// Resolve the image output directory from ComfyUI settings.
///
/// If `output_dir` is set and non-empty, expand `~/...` and `$VAR` references;
/// relative paths are anchored against `workspace_root` so output paths remain
/// consistent across `/cd` workspace switches and inline TUI image rendering.
/// Otherwise, fall back to `$XDG_CACHE_HOME/archon/images` (via
/// `dirs::cache_dir()`), `~/.cache/archon/images`, or
/// `std::env::temp_dir()/archon/images` as a last resort.
pub(crate) fn resolve_image_output_dir(
    settings: &ComfyUiSettings,
    workspace_root: &Path,
) -> PathBuf {
    let raw = settings.output_dir.trim();
    if !raw.is_empty() {
        let expanded = crate::config::expand_tilde(raw);
        return if expanded.is_absolute() {
            expanded
        } else {
            workspace_root.join(expanded)
        };
    }
    let base = dirs::cache_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("archon").join("images")
}

// ── Actions ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ImageGenAction {
    /// Edit an existing image (the one attached in the TUI) using Qwen Image 2.1.
    Edit,
    /// Generate an image from a text prompt (text-to-image, with optional LoRA).
    #[serde(rename = "txt2img")]
    Txt2Img,
    /// Re-render an input image with a text prompt (image-to-image).
    #[serde(rename = "img2img")]
    Img2Img,
    /// List active background `image_gen` jobs (or inspect a specific `job_id`).
    Status,
    /// Cancel a running background `image_gen` job (`job_id` or `"all"`).
    Cancel,
}

// ── Args ─────────────────────────────────────────────────────────────────────

/// A single LoRA to stack in the `txt2img` / `img2img` action (multi-LoRA support).
///
/// Multiple entries are chained in order (`LoraLoaderModelOnly` → next), and
/// each entry's optional `trigger` phrase is appended to the prompt.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoraSpec {
    /// LoRA filename (e.g. `krea2/characters/char_meriel.safetensors`).
    name: String,
    /// LoRA model strength (default `0.8` when omitted).
    #[serde(default)]
    strength: Option<f64>,
    /// Trigger phrase appended to the prompt for this LoRA (optional).
    #[serde(default)]
    trigger: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageGenArgs {
    /// The image_gen action to run (`edit`, `txt2img`, or `img2img`).
    action: ImageGenAction,
    /// Text prompt describing the edit instruction to apply (required for
    /// `edit`, `txt2img`, and `img2img`).
    #[serde(default)]
    prompt: String,
    /// Negative prompt — things to avoid (passed directly to
    /// `TextEncodeQwenImage21` in `edit`; used with `negative_mode="encode"`
    /// in `txt2img`/`img2img`, ignored when `negative_mode="zero_out"`).
    #[serde(default)]
    negative_prompt: String,
    /// Output image width in pixels (default 1024).
    #[serde(default)]
    width: Option<u32>,
    /// Output image height in pixels (default 1024).
    #[serde(default)]
    height: Option<u32>,
    /// Aspect ratio to generate at, e.g. `"16:9"`, `"9:16"`, `"4:3"`, `"1:1"`,
    /// `"21:9"` (or a bare number like `"1.78"`). When set and no explicit
    /// `width`/`height` are given, both dimensions are derived from a ~1 MP base
    /// area (so detail is preserved across ratios — e.g. 16:9 → 1368×768) and
    /// snapped to a multiple of 8 for VAE-friendliness. Explicit `width`/`height`
    /// always take precedence. Applies to `txt2img` and `edit`;
    /// ignored by `img2img`, which matches the input image's size.
    #[serde(default)]
    aspect_ratio: String,
    /// Random seed. Omit to use a fresh random seed on every run.
    #[serde(default)]
    seed: Option<u64>,
    /// Sampling steps (default from the action's workflow, else 20).
    #[serde(default)]
    steps: Option<u32>,
    /// CFG guidance scale (default from the action's workflow, else 7.0).
    #[serde(default)]
    cfg: Option<f64>,
    /// Sampler name (default from the action's workflow, else `euler`).
    #[serde(default)]
    sampler_name: String,
    /// Scheduler (default from the action's workflow, else `normal`).
    #[serde(default)]
    scheduler: String,
    /// Denoise strength in [0, 1] (default 1.0).
    #[serde(default)]
    denoise: Option<f64>,
    /// Filename prefix for the saved image (default `image_gen`).
    #[serde(default)]
    filename_prefix: String,
    /// ComfyUI server base URL (overrides `[comfyui] server_url` in config,
    /// which defaults to `http://localhost:8188`).
    #[serde(default)]
    server_url: String,
    /// How long (seconds) to keep polling for the generation to finish before
    /// giving up (overrides `[comfyui] poll_timeout_secs`, default 180). Raise
    /// this for high-resolution or many-step runs that take longer than the default.
    #[serde(default)]
    timeout_secs: Option<u64>,
    // ── Edit-specific fields ────────────────────────────────────────────────
    /// Input image for `edit` or `img2img`: a local image path (e.g. a
    /// downloaded file from a prior `image_gen` run or a workspace image —
    /// uploaded automatically to ComfyUI), a filename already in ComfyUI's
    /// input folder, or a session selector (`"attachment"` / `"attachment:N"`
    /// for staged TUI/Web attachments 1-based oldest-first, or `"last_generated"`
    /// for the latest generated image in this session). For `edit` this is the
    /// **canvas** — the image to be changed (wired as `images.image_1` /
    /// `<image1>`). When omitted, uses the most recent TUI attachment (or the
    /// most recently generated image in this session).
    #[serde(default)]
    image: String,
    /// Additional **reference** image(s) for `edit`, in order: local paths,
    /// ComfyUI server filenames, or session selectors (`"attachment"` for the
    /// latest pasted/attached TUI/Web image, `"attachment:1"` / `"attachment:2"`
    /// for specific 1-based attachments oldest-first, or `"last_generated"`).
    /// The primary `image` is always `images.image_1` (`<image1>`, the canvas);
    /// each entry here becomes `images.image_2` (`<image2>`), `images.image_3`
    /// (`<image3>`), ... fed to `TextEncodeQwenImage21` as reference material
    /// (e.g. an outfit or style reference). For multi-image edits (N >= 2),
    /// Qwen Image 2.1 expects `<image1>`, `<image2>`, ... tags in `prompt`,
    /// e.g. `"Replace the outfit on the woman in <image1> with the outfit shown
    /// in <image2>, keeping her face, pose, and background of <image1> unchanged."`
    /// Accepts a single string or an array of strings.
    #[serde(default)]
    reference_images: Vec<String>,
    /// UNET model filename for `edit` or `txt2img` / `img2img` (defaults from the action's workflow).
    #[serde(default)]
    unet_name: String,
    /// CLIP model filename for `edit` or `txt2img` / `img2img` (defaults from the action's workflow).
    #[serde(default)]
    clip_name: String,
    /// VAE model filename for `edit` or `txt2img` / `img2img` (defaults from the action's workflow).
    #[serde(default)]
    vae_name: String,
    /// CLIP architecture type for `txt2img` / `img2img` (e.g. `"krea2"`,
    /// `"sdxl"`, `"sd"`). Defaults to `"krea2"` when omitted.
    #[serde(default)]
    clip_type: String,
    /// Negative conditioning strategy for `txt2img` / `img2img`:
    /// - `"zero_out"` (default): uses `ConditioningZeroOut` (Flux/Krea2 pattern —
    ///   no separate negative encoder, negative prompt is ignored).
    /// - `"encode"`: uses a second `CLIPTextEncode` node for the negative prompt
    ///   (SDXL / SD1.5 pattern).
    ///
    /// Ignored by `edit` (which always uses `TextEncodeQwenImage21`).
    #[serde(default)]
    negative_mode: String,
    // ── LoRA fields (txt2img / img2img) ─────────────────────────────────────
    /// Enable the LoRA (`LoraLoaderModelOnly`) in `txt2img` / `img2img`. Defaults to `false`
    /// unless `lora_name` is explicitly set.
    #[serde(default)]
    lora: Option<bool>,
    /// LoRA filename for `txt2img` / `img2img` (default `krea2/krea2_darkbrush.safetensors` when `lora=true`).
    #[serde(default)]
    lora_name: String,
    /// LoRA model strength for `txt2img` / `img2img` (default `0.8`).
    #[serde(default)]
    lora_strength: Option<f64>,
    /// Trigger phrase appended to the prompt when LoRA is enabled in `txt2img`
    /// (defaults to `"muted minimalist sketch style"` for the default LoRA).
    #[serde(default)]
    lora_trigger: String,
    /// Multiple LoRAs to stack in `txt2img` / `img2img`. When non-empty this takes
    /// precedence over the single `lora`/`lora_name`/`lora_strength`/
    /// `lora_trigger` fields. Entries are chained in order and each entry's
    /// optional `trigger` is appended to the prompt.
    #[serde(default)]
    loras: Vec<LoraSpec>,
    /// Wait synchronously for generation/editing to finish before returning.
    /// Defaults to `false` in interactive sessions (submits to ComfyUI and
    /// polls/downloads in the background so chat stays responsive). In headless
    /// CLI, subagents, hooks, and tests, actions always run synchronously.
    #[serde(default)]
    wait: Option<bool>,
    /// Background job ID for `status` or `cancel` (e.g. `"bg-1"`, or `"all"` for `cancel`).
    #[serde(default)]
    job_id: String,
}

/// A single generated image plus where (if anywhere) it was saved locally.
#[derive(Debug)]
struct SavedImage {
    filename: String,
    subfolder: String,
    typ: String,
    /// Path in the configured image output directory if the bytes were downloaded and
    /// written; `None` when the download failed (fall back to the ComfyUI `/view` URL).
    local_path: Option<PathBuf>,
    /// Human-readable reason the local download failed (set only when
    /// `local_path` is `None`) so the result can tell the user *why* instead of
    /// a generic "could not download" line.
    download_error: Option<String>,
}

// ── Dimension resolution ─────────────────────────────────────────────────────

/// Bounds on accepted aspect ratios so extreme inputs like `"1e-308"` or
/// `"1000:1"` cannot overflow or produce degenerate pixel dimensions.
const MIN_ASPECT_RATIO: f64 = 1.0 / 64.0;
const MAX_ASPECT_RATIO: f64 = 64.0;

/// Parse an aspect-ratio spec into a `width / height` ratio.
///
/// Accepts `"16:9"`, `"4:3"`, `"1:1"`, `"21:9"` (also `"16x9"` / `"16-9"`), or a
/// bare number like `"1.78"`. Returns `None` when the value is blank, non-finite,
/// non-positive, out of bounds (`1:64..=64:1`), or otherwise invalid.
fn parse_aspect_ratio(value: &str) -> Option<f64> {
    let s = value.trim();
    if s.is_empty() {
        return None;
    }
    // Parse bare numeric strings before scanning separators so values like
    // `"1e-308"` or `"-1.78"` are not split on `'-'`.
    if let Ok(r) = s.parse::<f64>() {
        return (r.is_finite() && (MIN_ASPECT_RATIO..=MAX_ASPECT_RATIO).contains(&r)).then_some(r);
    }
    for sep in [':', 'x', 'X', '-'] {
        if let Some(idx) = s.find(sep) {
            let (a, b) = (&s[..idx], &s[idx + sep.len_utf8()..]);
            let a: f64 = a.trim().parse().ok()?;
            let b: f64 = b.trim().parse().ok()?;
            if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
                return None;
            }
            let ratio = a / b;
            return (ratio.is_finite() && (MIN_ASPECT_RATIO..=MAX_ASPECT_RATIO).contains(&ratio))
                .then_some(ratio);
        }
    }
    None
}

/// Snap a pixel dimension to the nearest multiple of `multiple` (VAE-friendly),
/// clamped to at least `multiple`.
fn snap_dim(value: f64, multiple: u32) -> u32 {
    let m = multiple as f64;
    let snapped = (value / m).round() * m;
    (snapped as u32).max(multiple)
}

/// Resolve output dimensions from explicit `width`/`height`, an `aspect_ratio`,
/// or the 1024×1024 default.
///
/// Precedence:
/// 1. Any explicit `width`/`height` → passed through unchanged (each side
///    independently defaults to 1024), preserving existing behavior.
/// 2. Otherwise, if `aspect_ratio` is set → derive from a ~1 MP base area so
///    detail is preserved across ratios (e.g. 16:9 → 1368×768), snapped to 8.
///    Returns an error if `aspect_ratio` is non-empty but invalid.
/// 3. Otherwise → 1024×1024.
fn resolve_dimensions(
    width: Option<u32>,
    height: Option<u32>,
    aspect_ratio: &str,
) -> Result<(u32, u32)> {
    if width.is_some() || height.is_some() {
        return Ok((
            width.unwrap_or(DEFAULT_WIDTH),
            height.unwrap_or(DEFAULT_HEIGHT),
        ));
    }
    let raw = aspect_ratio.trim();
    if !raw.is_empty() {
        let ratio = parse_aspect_ratio(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid `aspect_ratio`: '{raw}'. Expected formats like '16:9', '4:3', '1:1', or '1.78' (within 1:64..=64:1)."
            )
        })?;
        const BASE_AREA: f64 = 1024.0 * 1024.0;
        const MULTIPLE: u32 = 8;
        let h = (BASE_AREA / ratio).sqrt();
        let w = ratio * h;
        return Ok((snap_dim(w, MULTIPLE), snap_dim(h, MULTIPLE)));
    }
    Ok((DEFAULT_WIDTH, DEFAULT_HEIGHT))
}

// ── Edit action ─────────────────────────────────────────────────────────────

/// Fully-resolved parameters for the Qwen Image 2.1 edit action.
#[derive(Debug)]
struct ResolvedEdit {
    unet_name: String,
    clip_name: String,
    vae_name: String,
    /// ComfyUI server-side filenames of all input images, in order (after
    /// upload): index 0 is the canvas/subject (→ `images.image_1`), the rest are
    /// references (→ `images.image_2`, `image_3`, ...). Always non-empty for edit.
    images: Vec<String>,
    prompt: String,
    negative_prompt: String,
    /// When true, `ComfySwitchNode` selects `EmptyLatentImage` (`width`×`height`)
    /// instead of matching the input image's dimensions automatically.
    use_custom_size: bool,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    sampler_name: String,
    scheduler: String,
    denoise: f64,
    filename_prefix: String,
}

/// Resolve edit parameters from args, applying Qwen Image 2.1 defaults.
fn resolve_edit_params(args: &ImageGenArgs) -> Result<ResolvedEdit> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` (edit instruction) is required for image_gen edit.");
    }
    let (width, height) = resolve_dimensions(args.width, args.height, &args.aspect_ratio)?;
    // A custom size is requested when explicit dimensions are given OR a valid
    // aspect ratio is set — both override the input image's native dimensions.
    let use_custom_size = args.width.is_some()
        || args.height.is_some()
        || parse_aspect_ratio(&args.aspect_ratio).is_some();
    Ok(ResolvedEdit {
        unet_name: if args.unet_name.trim().is_empty() {
            EDIT_DEFAULT_UNET.to_string()
        } else {
            args.unet_name.trim().to_string()
        },
        clip_name: if args.clip_name.trim().is_empty() {
            EDIT_DEFAULT_CLIP.to_string()
        } else {
            args.clip_name.trim().to_string()
        },
        vae_name: if args.vae_name.trim().is_empty() {
            EDIT_DEFAULT_VAE.to_string()
        } else {
            args.vae_name.trim().to_string()
        },
        images: Vec::new(), // filled in at runtime after upload
        prompt: args.prompt.trim().to_string(),
        negative_prompt: args.negative_prompt.trim().to_string(),
        use_custom_size,
        width,
        height,
        seed: args.seed.unwrap_or_else(random_seed),
        steps: args.steps.unwrap_or(EDIT_DEFAULT_STEPS),
        cfg: args.cfg.unwrap_or(EDIT_DEFAULT_CFG),
        sampler_name: if args.sampler_name.trim().is_empty() {
            EDIT_DEFAULT_SAMPLER.to_string()
        } else {
            args.sampler_name.trim().to_string()
        },
        scheduler: if args.scheduler.trim().is_empty() {
            EDIT_DEFAULT_SCHEDULER.to_string()
        } else {
            args.scheduler.trim().to_string()
        },
        denoise: args.denoise.unwrap_or(EDIT_DEFAULT_DENOISE),
        filename_prefix: if args.filename_prefix.trim().is_empty() {
            "image_edit".to_string()
        } else {
            args.filename_prefix.trim().to_string()
        },
    })
}

// ── txt2img / img2img action ───────────────────────────────────────────────

/// A fully-resolved LoRA entry for the text-to-image generation action.
#[derive(Debug)]
struct ResolvedLora {
    name: String,
    strength: f64,
    trigger: String,
}

/// Fully-resolved parameters for the txt2img / img2img generation action.
#[derive(Debug)]
struct ResolvedTxt2Img {
    unet_name: String,
    clip_name: String,
    /// CLIP architecture type (e.g. `"krea2"`, `"sdxl"`).
    clip_type: String,
    vae_name: String,
    prompt: String,
    /// Negative prompt encoded when `negative_mode == "encode"`.
    negative_prompt: String,
    /// Negative conditioning strategy: `"zero_out"` or `"encode"`.
    negative_mode: String,
    /// Ordered list of LoRAs to chain (empty = no LoRA). Multi-LoRA support.
    loras: Vec<ResolvedLora>,
    /// When set (img2img), the ComfyUI server-side filename of the input image;
    /// the graph feeds it through `LoadImage → VAEEncode` instead of
    /// `EmptyLatentImage`. `None` for text-to-image.
    input_image: Option<String>,
    width: u32,
    height: u32,
    seed: u64,
    steps: u32,
    cfg: f64,
    sampler_name: String,
    scheduler: String,
    denoise: f64,
    filename_prefix: String,
}

/// Resolve the ordered LoRA list for `txt2img` / `img2img` from args.
///
/// The multi-LoRA `loras` array takes precedence when non-empty; otherwise the
/// legacy single-LoRA fields (`lora`/`lora_name`/`lora_strength`/
/// `lora_trigger`) are honored for backward compatibility.
fn resolve_loras(args: &ImageGenArgs) -> Vec<ResolvedLora> {
    // Multi-LoRA takes precedence when provided (skip blank names).
    if !args.loras.is_empty() {
        return args
            .loras
            .iter()
            .filter(|l| !l.name.trim().is_empty())
            .map(|l| ResolvedLora {
                name: l.name.trim().to_string(),
                strength: l.strength.unwrap_or(KREA2_DEFAULT_LORA_STRENGTH),
                trigger: l.trigger.trim().to_string(),
            })
            .collect();
    }

    // Fall back to the single-LoRA fields.
    let requested_lora = args.lora_name.trim();
    let lora_enabled = match args.lora {
        Some(flag) => flag,
        None => !requested_lora.is_empty(),
    };
    if !lora_enabled {
        return Vec::new();
    }
    let name = if requested_lora.is_empty() {
        KREA2_DEFAULT_LORA.to_string()
    } else {
        requested_lora.to_string()
    };
    let trigger = if !args.lora_trigger.trim().is_empty() {
        args.lora_trigger.trim().to_string()
    } else if name == KREA2_DEFAULT_LORA {
        KREA2_DEFAULT_LORA_TRIGGER.to_string()
    } else {
        String::new()
    };
    vec![ResolvedLora {
        name,
        strength: args.lora_strength.unwrap_or(KREA2_DEFAULT_LORA_STRENGTH),
        trigger,
    }]
}

/// Resolve txt2img parameters from args, applying defaults.
fn resolve_txt2img_params(args: &ImageGenArgs) -> Result<ResolvedTxt2Img> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` is required for image_gen (txt2img or img2img).");
    }

    let (width, height) = resolve_dimensions(args.width, args.height, &args.aspect_ratio)?;
    let negative_mode = match args.negative_mode.trim().to_ascii_lowercase().as_str() {
        "" | "zero_out" => "zero_out".to_string(),
        "encode" => "encode".to_string(),
        other => {
            bail!("Invalid `negative_mode` '{other}'. Expected \"zero_out\" or \"encode\".");
        }
    };
    Ok(ResolvedTxt2Img {
        unet_name: if args.unet_name.trim().is_empty() {
            KREA2_DEFAULT_UNET.to_string()
        } else {
            args.unet_name.trim().to_string()
        },
        clip_name: if args.clip_name.trim().is_empty() {
            KREA2_DEFAULT_CLIP.to_string()
        } else {
            args.clip_name.trim().to_string()
        },
        clip_type: if args.clip_type.trim().is_empty() {
            "krea2".to_string()
        } else {
            args.clip_type.trim().to_string()
        },
        vae_name: if args.vae_name.trim().is_empty() {
            KREA2_DEFAULT_VAE.to_string()
        } else {
            args.vae_name.trim().to_string()
        },
        prompt: args.prompt.trim().to_string(),
        negative_prompt: args.negative_prompt.trim().to_string(),
        negative_mode,
        loras: resolve_loras(args),
        input_image: None,
        width,
        height,
        seed: args.seed.unwrap_or_else(random_seed),
        steps: args.steps.unwrap_or(KREA2_DEFAULT_STEPS),
        cfg: args.cfg.unwrap_or(KREA2_DEFAULT_CFG),
        sampler_name: if args.sampler_name.trim().is_empty() {
            KREA2_DEFAULT_SAMPLER.to_string()
        } else {
            args.sampler_name.trim().to_string()
        },
        scheduler: if args.scheduler.trim().is_empty() {
            KREA2_DEFAULT_SCHEDULER.to_string()
        } else {
            args.scheduler.trim().to_string()
        },
        denoise: args.denoise.unwrap_or(KREA2_DEFAULT_DENOISE),
        filename_prefix: if args.filename_prefix.trim().is_empty() {
            KREA2_DEFAULT_FILENAME_PREFIX.to_string()
        } else {
            args.filename_prefix.trim().to_string()
        },
    })
}

/// Resolve img2img parameters from args.
///
/// Reuses [`resolve_txt2img_params`] (same model / LoRA / prompt / sampler handling)
/// but applies the img2img denoise default when `denoise` is not specified, so the
/// input image's structure is preserved rather than fully re-generated. The input
/// image itself is resolved and uploaded at runtime in [`run_img2img`] (the
/// same way `edit` handles its attachment).
fn resolve_img2img_params(args: &ImageGenArgs) -> Result<ResolvedTxt2Img> {
    let mut p = resolve_txt2img_params(args)?;
    if args.denoise.is_none() {
        p.denoise = KREA2_IMG2IMG_DEFAULT_DENOISE;
    }
    Ok(p)
}

// ── ComfyUI node graph ───────────────────────────────────────────────────────

/// Build a Qwen Image 2.1 image-editing ComfyUI node graph.
///
/// Node wiring:
/// - `UNETLoader` / `CLIPLoader` / `VAELoader` load the Qwen Image 2.1 models
/// - `LoadImage` node `4` loads the canvas image (→ `images.image_1`) and
///   optional `LoadImage` nodes `12`, `13`, ... load additional reference images
///   (→ `images.image_2`, `images.image_3`, ...), all pre-uploaded to ComfyUI
/// - `TextEncodeQwenImage21` encodes prompt + all input images → [0]=positive, [1]=negative, [2]=latent
/// - `QwenImage21Cache` wraps the UNET model for efficient sampling
/// - `KSampler` samples using the encoded conditioning and latent
/// - `ComfySwitchNode` selects the encoded-image latent by default (`switch=false`),
///   or `EmptyLatentImage` (`switch=true`) when explicit `width`/`height` are requested
/// - `VAEDecode` decodes samples
/// - `SaveImage` writes the PNG result
fn build_edit_graph(p: &ResolvedEdit) -> Result<Value> {
    let Some((canvas, refs)) = p.images.split_first() else {
        bail!(
            "image_gen edit requires at least one input image (the canvas); pass `image=` or attach an image in the TUI."
        );
    };
    let mut graph = serde_json::Map::new();

    // Base loaders (fixed IDs 1-3).
    graph.insert(
        "1".to_string(),
        json!({
            "class_type": "UNETLoader",
            "inputs": { "unet_name": p.unet_name, "weight_dtype": "default" }
        }),
    );
    graph.insert(
        "2".to_string(),
        json!({
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": p.clip_name, "type": "qwen_image", "device": "default" }
        }),
    );
    graph.insert(
        "3".to_string(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.vae_name }
        }),
    );

    // Canvas image → `images.image_1`.
    graph.insert(
        "4".to_string(),
        json!({
            "class_type": "LoadImage",
            "inputs": { "image": canvas }
        }),
    );

    // TextEncodeQwenImage21: wire the canvas as `images.image_1` and each
    // reference image as `images.image_2`, `images.image_3`, ... — each backed
    // by its own LoadImage node (IDs 12, 13, ...) so any number of references
    // can be stacked without colliding with the fixed tail nodes.
    let mut te_inputs = serde_json::Map::new();
    te_inputs.insert("prompt".to_string(), json!(p.prompt));
    te_inputs.insert("negative_prompt".to_string(), json!(p.negative_prompt));
    te_inputs.insert("resolution".to_string(), json!(0));
    te_inputs.insert("clip".to_string(), json!(["2", 0]));
    te_inputs.insert("images.image_1".to_string(), json!(["4", 0]));
    te_inputs.insert("vae".to_string(), json!(["3", 0]));

    for (i, ref_name) in refs.iter().enumerate() {
        let slot = i + 2; // image_2, image_3, ...
        let node_id = (12 + i).to_string(); // 12, 13, ...
        graph.insert(
            node_id.clone(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": ref_name }
            }),
        );
        te_inputs.insert(format!("images.image_{slot}"), json!([node_id, 0]));
    }

    graph.insert(
        "5".to_string(),
        json!({
            "class_type": "TextEncodeQwenImage21",
            "inputs": te_inputs
        }),
    );

    // Fixed tail (IDs 6-11): cache → sampler → latent switch → decode → save.
    graph.insert(
        "6".to_string(),
        json!({
            "class_type": "QwenImage21Cache",
            "inputs": { "device": "auto", "dtype": "default", "model": ["1", 0] }
        }),
    );
    graph.insert(
        "7".to_string(),
        json!({
            "class_type": "KSampler",
            "inputs": {
                "seed": p.seed,
                "steps": p.steps,
                "cfg": p.cfg,
                "sampler_name": p.sampler_name,
                "scheduler": p.scheduler,
                "denoise": p.denoise,
                "model": ["6", 0],
                "positive": ["5", 0],
                "negative": ["5", 1],
                "latent_image": ["8", 0]
            }
        }),
    );
    graph.insert(
        "8".to_string(),
        json!({
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": p.use_custom_size,
                "on_false": ["5", 2],
                "on_true": ["9", 0]
            }
        }),
    );
    graph.insert(
        "9".to_string(),
        json!({
            "class_type": "EmptyLatentImage",
            "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
        }),
    );
    graph.insert(
        "10".to_string(),
        json!({
            "class_type": "VAEDecode",
            "inputs": { "samples": ["7", 0], "vae": ["3", 0] }
        }),
    );
    graph.insert(
        "11".to_string(),
        json!({
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": p.filename_prefix, "images": ["10", 0] }
        }),
    );

    Ok(Value::Object(graph))
}

/// Build a text-to-image ComfyUI node graph.
///
/// Zero or more `LoraLoaderModelOnly` nodes are chained in order between the
/// `UNETLoader` and the `KSampler`. Node IDs are assigned dynamically so any
/// number of LoRAs can be stacked without colliding with the fixed tail nodes.
/// Each LoRA's optional trigger phrase is appended to the prompt (comma-separated).
fn build_txt2img_graph(p: &ResolvedTxt2Img) -> Value {
    let mut graph = serde_json::Map::new();
    let mut next_id = 1usize;
    let mut new_id = || {
        let id = next_id.to_string();
        next_id += 1;
        id
    };

    // Base loaders.
    let unet_id = new_id();
    graph.insert(
        unet_id.clone(),
        json!({
            "class_type": "UNETLoader",
            "inputs": { "unet_name": p.unet_name, "weight_dtype": "default" }
        }),
    );
    let clip_id = new_id();
    graph.insert(
        clip_id.clone(),
        json!({
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": p.clip_name, "type": p.clip_type, "device": "default" }
        }),
    );
    let vae_id = new_id();
    graph.insert(
        vae_id.clone(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.vae_name }
        }),
    );

    // LoRA chain: each node feeds the next; the final output is the model input.
    let mut model_out = json!([unet_id, 0]);
    for lora in &p.loras {
        let lora_id = new_id();
        graph.insert(
            lora_id.clone(),
            json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": lora.name,
                    "strength_model": lora.strength,
                    "model": model_out
                }
            }),
        );
        model_out = json!([lora_id, 0]);
    }

    // Concatenate any non-empty trigger phrases onto the base prompt.
    let mut prompt_text = p.prompt.clone();
    for lora in &p.loras {
        if !lora.trigger.is_empty() {
            prompt_text.push_str(", ");
            prompt_text.push_str(&lora.trigger);
        }
    }

    let text_id = new_id();
    graph.insert(
        text_id.clone(),
        json!({
            "class_type": "CLIPTextEncode",
            "inputs": { "text": prompt_text, "clip": [clip_id, 0] }
        }),
    );
    // Negative conditioning: either zero-out (Flux/Krea2) or a separate
    // CLIPTextEncode for the negative prompt (SDXL/SD1.5).
    let neg_out = if p.negative_mode == "encode" {
        let neg_id = new_id();
        graph.insert(
            neg_id.clone(),
            json!({
                "class_type": "CLIPTextEncode",
                "inputs": { "text": p.negative_prompt, "clip": [clip_id, 0] }
            }),
        );
        json!([neg_id, 0])
    } else {
        let zero_id = new_id();
        graph.insert(
            zero_id.clone(),
            json!({
                "class_type": "ConditioningZeroOut",
                "inputs": { "conditioning": [text_id, 0] }
            }),
        );
        json!([zero_id, 0])
    };
    // Latent source: image-to-image (LoadImage → VAEEncode) when an input image
    // is present, otherwise a fresh EmptyLatentImage (text-to-image).
    let latent_out = match &p.input_image {
        Some(filename) => {
            let load_id = new_id();
            graph.insert(
                load_id.clone(),
                json!({
                    "class_type": "LoadImage",
                    "inputs": { "image": filename }
                }),
            );
            let encode_id = new_id();
            graph.insert(
                encode_id.clone(),
                json!({
                    "class_type": "VAEEncode",
                    "inputs": { "pixels": [load_id, 0], "vae": [vae_id, 0] }
                }),
            );
            json!([encode_id, 0])
        }
        None => {
            let latent_id = new_id();
            graph.insert(
                latent_id.clone(),
                json!({
                    "class_type": "EmptyLatentImage",
                    "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
                }),
            );
            json!([latent_id, 0])
        }
    };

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
                "model": model_out,
                "positive": [text_id, 0],
                "negative": neg_out,
                "latent_image": latent_out
            }
        }),
    );
    let decode_id = new_id();
    graph.insert(
        decode_id.clone(),
        json!({
            "class_type": "VAEDecode",
            "inputs": { "samples": [sampler_id, 0], "vae": [vae_id, 0] }
        }),
    );
    let save_id = new_id();
    graph.insert(
        save_id,
        json!({
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": p.filename_prefix, "images": [decode_id, 0] }
        }),
    );

    Value::Object(graph)
}

// ── HTTP helpers ─────────────────────────────────────────────────────────────

/// Resolved per-call ComfyUI timeout and polling cadence.
#[derive(Clone, Copy, Debug)]
struct ComfyTimeouts {
    request_secs: u64,
    poll_secs: u64,
    poll_interval_ms: u64,
}

impl ComfyTimeouts {
    fn from_config(args: &ImageGenArgs, settings: &ComfyUiSettings) -> Self {
        Self {
            request_secs: settings.resolved_request_timeout_secs(),
            poll_secs: resolve_timeout_secs(args, settings),
            poll_interval_ms: settings.resolved_poll_interval_ms(),
        }
    }
}

/// Resolve the ComfyUI server base URL from an optional per-call override or
/// `[comfyui] server_url` in config.
fn resolve_server_url<'a>(arg_url: &'a str, settings: &'a ComfyUiSettings) -> &'a str {
    let trimmed = arg_url.trim();
    if trimmed.is_empty() {
        settings.resolved_server_url()
    } else {
        trimmed
    }
}

/// Returns `true` when `a` and `b` share the same scheme, host, and effective port.
fn same_origin(a: &Url, b: &Url) -> bool {
    same_origin_url(a, b)
}

/// Build default HTTP headers (custom headers + optional Bearer token) from
/// `[comfyui]` settings. Blank header values are ignored so a placeholder
/// like `Authorization = ""` does not suppress `api_key`. Error messages
/// intentionally omit header/key values.
fn build_comfy_headers(settings: &ComfyUiSettings) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    let mut has_auth = false;

    for (raw_name, raw_value) in &settings.headers {
        let name = raw_name.trim();
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .with_context(|| format!("Invalid header name in comfyui.headers: '{name}'"))?;
        let val = raw_value.trim();
        if val.is_empty() {
            continue;
        }
        let mut header_value = HeaderValue::from_str(val)
            .with_context(|| format!("Invalid header value in comfyui.headers for '{name}'"))?;
        header_value.set_sensitive(true);
        if header_name == header::AUTHORIZATION {
            has_auth = true;
        }
        headers.insert(header_name, header_value);
    }

    if !has_auth && let Some(api_key) = settings.resolve_api_key() {
        let mut auth_val = HeaderValue::from_str(&format!("Bearer {api_key}"))
            .context("Invalid comfyui.api_key value for Authorization header")?;
        auth_val.set_sensitive(true);
        headers.insert(header::AUTHORIZATION, auth_val);
    }

    Ok(headers)
}

/// Compute the effective SSRF policy for ComfyUI requests.
///
/// `comfyui.allow_private = true` permits private/loopback/Tailscale addresses
/// only for the configured ComfyUI origin (not arbitrary per-call `server_url`
/// overrides), avoiding widening SSRF exposure beyond the configured server.
fn comfy_ssrf_policy(ctx: &ToolContext, is_configured_origin: bool) -> SsrfPolicy {
    if ctx.config.comfyui.allow_private && is_configured_origin {
        SsrfPolicy::from_config(true, &[])
    } else {
        SsrfPolicy::from_config(
            ctx.config.app.http_allow_private,
            &ctx.config.app.http_allowed_cidrs,
        )
    }
}

/// Resolve the ComfyUI base URL and build an SSRF-checked, IP-pinned client.
async fn build_client(server_url: &str, ctx: &ToolContext) -> Result<(Client, Url)> {
    let settings = &ctx.config.comfyui;
    let base_raw = resolve_server_url(server_url, settings);
    let mut base = Url::parse(base_raw)
        .with_context(|| format!("Invalid ComfyUI server URL: '{base_raw}'"))?;
    // Ensure the base path ends with '/' so that `Url::join("prompt")` appends
    // rather than replacing the last segment (e.g. `http://host/comfyui/prompt`
    // instead of `http://host/prompt`).
    if !base.path().ends_with('/') {
        base.set_path(&format!("{}/", base.path().trim_end_matches('/')));
    }
    // Scope both `comfyui.allow_private` and configured credentials/headers to
    // the configured ComfyUI origin so a per-call `server_url` override cannot
    // reach unintended private hosts or leak secrets to another server.
    let is_configured_origin = server_url.trim().is_empty()
        || Url::parse(settings.resolved_server_url())
            .ok()
            .is_some_and(|configured| same_origin(&base, &configured));
    let policy = comfy_ssrf_policy(ctx, is_configured_origin);
    let addrs = validate_public_url(&base, &policy)
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "ComfyUI server '{base}' is not reachable: {e}. For a local or private-network server, configure `server_url` and `allow_private = true` under `[comfyui]` (or add its CIDR to `app.http_allowed_cidrs`) in your config."
            )
        })?;
    let default_headers = if is_configured_origin {
        build_comfy_headers(settings)?
    } else {
        HeaderMap::new()
    };
    let client = build_pinned_client_with_headers(&base, &addrs, default_headers)?;
    Ok((client, base))
}

/// Produce a pseudo-random seed from wall-clock nanos mixed with the process id.
/// Sufficient entropy for image-generation seeds without pulling in `rand`.
fn random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0) as u64;
    nanos ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Resolve the generation poll timeout from args, falling back to `[comfyui] poll_timeout_secs`.
fn resolve_timeout_secs(args: &ImageGenArgs, settings: &ComfyUiSettings) -> u64 {
    args.timeout_secs
        .filter(|&t| t > 0)
        .unwrap_or_else(|| settings.resolved_poll_timeout_secs())
}

/// Emit a live progress event to the UI so long generations don't look frozen.
///
/// No-ops when no task-local progress channel is scoped (e.g. in tests or when
/// run outside an engine-spawned tool task), mirroring `subagent::emit_progress`.
fn emit_progress(summary: String) {
    let _ = TOOL_PROGRESS_TX.try_with(|tx| {
        let _ = tx.send(EngineEvent::ToolStarted {
            summary,
            label: None,
            index: 0,
            total: 0,
        });
    });
}

/// Upload a local image file to ComfyUI's `/upload/image` endpoint and return
/// the server-side filename that can be referenced in a `LoadImage` node.
async fn upload_image(
    client: &Client,
    base: &Url,
    local_path: &Path,
    request_timeout_secs: u64,
) -> Result<String> {
    let url = base
        .join("upload/image")
        .with_context(|| "Failed to build /upload/image URL")?;
    let form = reqwest::multipart::Form::new()
        .file("image", local_path)
        .await
        .with_context(|| format!("Failed to read local image file: {}", local_path.display()))?;
    let resp = client
        .post(url)
        .multipart(form)
        .timeout(Duration::from_secs(request_timeout_secs))
        .send()
        .await
        .with_context(|| "Failed to POST image to ComfyUI /upload/image")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read /upload/image response body")?;
    if !status.is_success() {
        bail!("ComfyUI /upload/image returned HTTP {status}: {text}");
    }
    let parsed: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON from ComfyUI /upload/image: {text}"))?;
    parsed
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .ok_or_else(|| anyhow::anyhow!("ComfyUI /upload/image response missing 'name': {text}"))
}

/// Extract the most informative human-readable error message from a ComfyUI
/// `/history` status object. Prefers the `execution_error` entry's
/// `exception_message` (e.g. "Model not found: ..."), falling back to the raw
/// JSON so no diagnostic detail is lost when the shape is unexpected.
fn comfy_status_error_detail(status: &Value) -> String {
    if let Some(messages) = status.get("messages").and_then(Value::as_array) {
        // Scan newest-first so the terminal error wins over earlier lifecycle events.
        for msg in messages.iter().rev() {
            if msg.get(0).and_then(Value::as_str) == Some("execution_error")
                && let Some(detail) = msg
                    .get(1)
                    .and_then(|v| v.get("exception_message"))
                    .and_then(Value::as_str)
            {
                return detail.to_string();
            }
        }
    }
    status.to_string()
}

/// Submit a workflow graph to ComfyUI's `/prompt` endpoint and return the
/// assigned `prompt_id`.
///
/// Running submission synchronously before handing off polling ensures that
/// connectivity, SSRF, and ComfyUI validation errors fail fast as direct tool
/// errors even for backgrounded generations.
async fn submit_prompt(
    client: &Client,
    base: &Url,
    graph: Value,
    request_timeout_secs: u64,
) -> Result<String> {
    let prompt_url = base
        .join("prompt")
        .with_context(|| "Failed to build /prompt URL")?;
    let body = json!({ "prompt": graph, "client_id": CLIENT_ID }).to_string();
    let resp = client
        .post(prompt_url)
        .body(body)
        .timeout(Duration::from_secs(request_timeout_secs))
        .send()
        .await
        .with_context(|| "Failed to POST workflow to ComfyUI /prompt")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read /prompt response body")?;
    if !status.is_success() {
        bail!("ComfyUI /prompt returned HTTP {status}: {text}");
    }
    let parsed: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON from ComfyUI /prompt: {text}"))?;
    parsed
        .get("prompt_id")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| anyhow::anyhow!("ComfyUI /prompt response missing 'prompt_id': {text}"))
}

/// Poll ComfyUI `/history/{prompt_id}` until the generation finishes (or times
/// out), then download all output images to the configured output directory.
///
/// `on_progress` receives periodic human-readable status updates (routed either
/// to `TOOL_PROGRESS_TX` for synchronous calls or `BackgroundProgress` for
/// background tasks).
async fn poll_and_download<F>(
    client: &Client,
    base: &Url,
    prompt_id: &str,
    timeouts: ComfyTimeouts,
    output_dir: &Path,
    mut on_progress: F,
) -> Result<Vec<SavedImage>>
where
    F: FnMut(String),
{
    let history_url = base
        .join(&format!("history/{prompt_id}"))
        .with_context(|| "Failed to build /history URL")?;
    let deadline = Instant::now() + Duration::from_secs(timeouts.poll_secs);
    let started = Instant::now();
    let mut last_emitted_secs: u64 = 0;
    loop {
        let resp = client
            .get(history_url.clone())
            .timeout(Duration::from_secs(timeouts.request_secs))
            .send()
            .await
            .with_context(|| "Failed to GET ComfyUI /history")?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .context("Failed to read /history response body")?;
        if !status.is_success() {
            bail!("ComfyUI /history returned HTTP {status}: {text}");
        }
        let hist: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if let Some(entry) = hist.get(prompt_id) {
            // Surface a hard failure early instead of polling to the deadline.
            if let Some(status_str) = entry
                .get("status")
                .and_then(|s| s.get("status_str"))
                .and_then(Value::as_str)
                && (status_str == "error" || status_str == "failure")
            {
                let detail = match entry.get("status") {
                    Some(s) => comfy_status_error_detail(s),
                    None => String::new(),
                };
                bail!("ComfyUI generation failed (prompt_id={prompt_id}): {detail}");
            }
            if let Some(outputs) = entry.get("outputs") {
                let images = extract_images(outputs);
                if !images.is_empty() {
                    let mut saved: Vec<SavedImage> = Vec::with_capacity(images.len());
                    for (filename, subfolder, typ) in images {
                        match download_and_save(
                            client,
                            base,
                            &filename,
                            &subfolder,
                            &typ,
                            output_dir,
                            timeouts.request_secs,
                        )
                        .await
                        {
                            Ok(path) => saved.push(SavedImage {
                                filename,
                                subfolder,
                                typ,
                                local_path: Some(path),
                                download_error: None,
                            }),
                            Err(e) => saved.push(SavedImage {
                                filename,
                                subfolder,
                                typ,
                                local_path: None,
                                download_error: Some(format!("{e:#}")),
                            }),
                        }
                    }
                    return Ok(saved);
                }
            }
        }
        if Instant::now() >= deadline {
            bail!(
                "Timed out after {}s waiting for ComfyUI to finish (prompt_id={prompt_id}). The image may still be rendering — check the ComfyUI UI or retry. You can raise `timeout_secs` for high-resolution or many-step runs.",
                timeouts.poll_secs
            );
        }
        // Emit periodic progress so long generations don't look frozen.
        let elapsed = started.elapsed().as_secs();
        if elapsed >= last_emitted_secs + 5 {
            on_progress(format!("sampling... {elapsed}s elapsed"));
            last_emitted_secs = elapsed;
        }
        tokio::time::sleep(Duration::from_millis(timeouts.poll_interval_ms)).await;
    }
}

/// Submit a workflow graph to ComfyUI, poll until completion, and download all
/// output images synchronously.
///
/// `timeouts.poll_secs` bounds how long we keep polling; live progress events are
/// emitted while waiting so the TUI doesn't look frozen during long runs.
async fn submit_and_collect(
    client: &Client,
    base: &Url,
    graph: Value,
    timeouts: ComfyTimeouts,
    output_dir: &Path,
) -> Result<Vec<SavedImage>> {
    let prompt_id = submit_prompt(client, base, graph, timeouts.request_secs).await?;
    emit_progress(format!("submitted (prompt_id={prompt_id})"));
    poll_and_download(
        client,
        base,
        &prompt_id,
        timeouts,
        output_dir,
        emit_progress,
    )
    .await
}

/// Best-effort ComfyUI cancellation for a backgrounded prompt.
///
/// 1. Posts `{"delete": [prompt_id]}` to `/queue` to remove the prompt if it is
///    still waiting in `queue_pending`.
/// 2. Queries `GET /queue` and, only if `prompt_id` is currently executing in
///    `queue_running`, posts `{"prompt_id": prompt_id}` to `/interrupt` so we
///    never accidentally interrupt a different generation.
async fn cancel_comfy_prompt(client: Client, base: Url, prompt_id: String) {
    const CANCEL_REQ_TIMEOUT_SECS: u64 = 3;

    if let Ok(queue_url) = base.join("queue") {
        let _ = client
            .post(queue_url.clone())
            .json(&json!({ "delete": [&prompt_id] }))
            .timeout(Duration::from_secs(CANCEL_REQ_TIMEOUT_SECS))
            .send()
            .await;

        let is_running = match client
            .get(queue_url)
            .timeout(Duration::from_secs(CANCEL_REQ_TIMEOUT_SECS))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => resp
                .text()
                .await
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .is_some_and(|v| comfy_queue_contains_running(&v, &prompt_id)),
            _ => false,
        };

        if is_running && let Ok(interrupt_url) = base.join("interrupt") {
            let _ = client
                .post(interrupt_url)
                .json(&json!({ "prompt_id": &prompt_id }))
                .timeout(Duration::from_secs(CANCEL_REQ_TIMEOUT_SECS))
                .send()
                .await;
        }
    }
}

/// Returns `true` if a ComfyUI `GET /queue` payload lists `prompt_id` in its
/// `queue_running` array (where each item is `[number, prompt_id, ...]`).
fn comfy_queue_contains_running(queue_json: &Value, prompt_id: &str) -> bool {
    queue_json
        .get("queue_running")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get(1).and_then(Value::as_str) == Some(prompt_id))
        })
}

/// Shared execution pipeline for ComfyUI workflows (`edit`, `txt2img`, `img2img`).
///
/// Submits to `/prompt` synchronously so validation/connectivity errors fail
/// fast; when an engine [`crate::engine::BackgroundTaskSpawner`] is available
/// and `wait != Some(true)`, hands off polling/download to a background task
/// wired with a ComfyUI cancellation hook.
#[allow(clippy::too_many_arguments)]
async fn submit_with_bg_support<F>(
    client: Client,
    base: Url,
    graph: Value,
    timeouts: ComfyTimeouts,
    wait: Option<bool>,
    ctx: &ToolContext,
    tool_name: &str,
    label: String,
    queued_header: &str,
    queued_summary: String,
    format_result: F,
) -> Result<String>
where
    F: FnOnce(&Url, &[SavedImage]) -> String + Send + 'static,
{
    let run_in_background = !wait.unwrap_or(false);
    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    if run_in_background
        && let Some(spawner) = ctx.bg_tasks.as_ref()
        && let Some(session_id) = ctx.session_id.clone()
    {
        let prompt_id = submit_prompt(&client, &base, graph, timeouts.request_secs).await?;
        let prompt_id_bg = prompt_id.clone();
        let cancel_client = client.clone();
        let cancel_base = base.clone();
        let cancel_prompt_id = prompt_id.clone();
        let output_dir_bg = output_dir.clone();

        let session_id_bg = session_id.clone();
        let job_id = spawner.spawn_with_cancel(
            BackgroundTaskSpec {
                session_id,
                tool_name: tool_name.to_string(),
                label,
                include_in_context: true,
            },
            Some(cancel_hook(move || {
                cancel_comfy_prompt(cancel_client, cancel_base, cancel_prompt_id)
            })),
            move |progress| async move {
                progress.report(format!("submitted (prompt_id={prompt_id_bg})"));
                let saved = poll_and_download(
                    &client,
                    &base,
                    &prompt_id_bg,
                    timeouts,
                    &output_dir_bg,
                    |status| progress.report(status),
                )
                .await?;
                record_generated_images(Some(&session_id_bg), &saved);
                Ok(format_result(&base, &saved))
            },
        );

        return Ok(format!(
            "Queued {queued_header} in background (job={job_id}, prompt_id={prompt_id}).\n{queued_summary}\n\nThe generated image will appear in chat automatically once rendering finishes."
        ));
    }

    let saved = submit_and_collect(&client, &base, graph, timeouts, &output_dir).await?;
    record_generated_images(ctx.session_id.as_deref(), &saved);
    Ok(format_result(&base, &saved))
}

// ── Input image resolution & session generated-image tracking ────────────────

/// Process-local map of `session_id -> most recently downloaded image path`,
/// so `edit` / `img2img` can operate directly on an image generated
/// earlier in the same session even when no TUI attachment is staged.
static LAST_GENERATED_IMAGES: OnceLock<Mutex<HashMap<String, PathBuf>>> = OnceLock::new();
const MAX_TRACKED_SESSIONS: usize = 64;

fn record_generated_images(session_id: Option<&str>, saved: &[SavedImage]) {
    let Some(sid) = session_id else {
        return;
    };
    let Some(path) = saved.iter().rev().find_map(|img| img.local_path.as_ref()) else {
        return;
    };
    let map = LAST_GENERATED_IMAGES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        if guard.len() >= MAX_TRACKED_SESSIONS && !guard.contains_key(sid) {
            guard.clear();
        }
        guard.insert(sid.to_string(), path.clone());
    }
}

fn last_generated_image(session_id: &str) -> Option<PathBuf> {
    let map = LAST_GENERATED_IMAGES.get()?;
    let guard = map.lock().ok()?;
    let path = guard.get(session_id)?.clone();
    path.is_file().then_some(path)
}

#[derive(Debug, PartialEq, Eq)]
enum InputImageSource {
    /// Local image file that must be uploaded to ComfyUI's `/upload/image`.
    LocalUpload(PathBuf),
    /// Server-side filename already in ComfyUI's `input/` directory.
    ServerFilename(String),
}

fn has_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tif" | "tiff"
            )
        })
}

fn is_single_normal_filename(s: &str) -> bool {
    if s.contains('/') || s.contains('\\') {
        return false;
    }
    let mut comps = Path::new(s).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_explicit_local_path(s: &str) -> bool {
    s.starts_with('/')
        || s.starts_with("./")
        || s.starts_with("../")
        || s.starts_with("~/")
        || s == "~"
        || Path::new(s).is_absolute()
}

pub(super) fn canonical_if_under_root(path: &Path, root: &Path) -> Option<PathBuf> {
    if !path.is_file() {
        return None;
    }
    let canon_root = dunce::canonicalize(root).ok()?;
    let canon_path = dunce::canonicalize(path).ok()?;
    canon_path.starts_with(&canon_root).then_some(canon_path)
}

/// Check whether `path` is an existing file under either the configured image
/// output directory or the system temp dir (for backward compatibility with
/// images generated before the `output_dir` config was introduced).
pub(super) fn canonical_if_under_image_dirs(path: &Path, output_dir: &Path) -> Option<PathBuf> {
    if let Some(canon) = canonical_if_under_root(path, output_dir) {
        return Some(canon);
    }
    // Backward compat: also accept images in the system temp dir.
    canonical_if_under_root(path, &std::env::temp_dir())
}

/// Resolve special session image selectors (`"attachment"`, `"attachment:N"`,
/// `"attachment:last"`, `"last_generated"`, with optional leading `@`).
///
/// Returns `None` if `trimmed` is not a recognized selector token so callers
/// fall through to normal local-path / server-filename resolution.
async fn resolve_special_image_token(
    trimmed: &str,
    ctx: &ToolContext,
) -> Option<Result<InputImageSource>> {
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();

    if lower == "attachment" || lower == "attachment:last" {
        let attachments = ctx.attachment_paths().await;
        return Some(match attachments.into_iter().last() {
            Some(path) => Ok(InputImageSource::LocalUpload(path)),
            None => Err(anyhow::anyhow!(
                "No attached image found for `{trimmed}`. Attach an image in the TUI/Web UI first, or pass a local path or ComfyUI server filename."
            )),
        });
    }

    if let Some(idx_str) = lower.strip_prefix("attachment:") {
        let attachments = ctx.attachment_paths().await;
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => match attachments.into_iter().nth(n - 1) {
                Some(path) => Ok(InputImageSource::LocalUpload(path)),
                None => Err(anyhow::anyhow!(
                    "Attachment `{trimmed}` not found (1-based index out of range; attach at least {n} image(s) or use `attachment` for the latest)."
                )),
            },
            None => Err(anyhow::anyhow!(
                "Invalid attachment selector `{trimmed}`. Use `attachment` (latest) or a 1-based index like `attachment:1`, `attachment:2` (oldest-first)."
            )),
        });
    }

    if lower == "last_generated" {
        return Some(
            match ctx.session_id.as_deref().and_then(last_generated_image) {
                Some(path) => Ok(InputImageSource::LocalUpload(path)),
                None => Err(anyhow::anyhow!(
                    "No previously generated image found in this session for `{trimmed}`."
                )),
            },
        );
    }

    None
}

/// Resolve the input image for `edit` or `img2img`.
///
/// - When `raw_image` is empty: uses the most recent TUI attachment, falling
///   back to the most recently generated image in the current session.
/// - When `raw_image` is a session selector (`"attachment"`, `"attachment:N"`,
///   `"attachment:last"`, or `"last_generated"`, with optional leading `@`):
///   resolves directly from staged attachments or the session's last generated
///   image (failing fast if absent).
/// - When `raw_image` is a bare filename: checks the configured image output
///   directory (or system temp dir for backward compatibility) and the workspace
///   first so bare names like `Krea2_turbo_00151_.png` auto-upload seamlessly;
///   otherwise passes the filename through as a ComfyUI server-side input filename.
/// - When `raw_image` is a local path under the output dir, temp dir, workspace,
///   or configured `read_roots`: validates it is an image file and auto-uploads.
async fn resolve_input_image(raw_image: &str, ctx: &ToolContext) -> Result<InputImageSource> {
    let trimmed = raw_image.trim();
    if trimmed.is_empty() {
        if let Some(attachment) = ctx.attachment_paths().await.into_iter().last() {
            return Ok(InputImageSource::LocalUpload(attachment));
        }
        if let Some(sid) = ctx.session_id.as_deref()
            && let Some(last) = last_generated_image(sid)
        {
            return Ok(InputImageSource::LocalUpload(last));
        }
        bail!(
            "No attached image found. Attach an image in the TUI first, or pass `image=<path-or-filename>` with a local image path or a file already on the ComfyUI server."
        );
    }

    if let Some(resolved) = resolve_special_image_token(trimmed, ctx).await {
        return resolved;
    }

    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);

    if is_single_normal_filename(trimmed) {
        // Check configured output dir first.
        let out_candidate = output_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&out_candidate, &output_dir)
            && has_image_extension(&canon)
        {
            return Ok(InputImageSource::LocalUpload(canon));
        }
        // Backward compat: check system temp dir (images from before output_dir config).
        let tmp_candidate = std::env::temp_dir().join(trimmed);
        if let Some(canon) = canonical_if_under_root(&tmp_candidate, &std::env::temp_dir())
            && has_image_extension(&canon)
        {
            return Ok(InputImageSource::LocalUpload(canon));
        }
        if let Ok(local) = ctx.resolve_readable_path(trimmed)
            && local.is_file()
            && has_image_extension(&local)
        {
            return Ok(InputImageSource::LocalUpload(local));
        }
        return Ok(InputImageSource::ServerFilename(trimmed.to_string()));
    }

    let expanded = shellexpand::tilde(trimmed);
    let candidate = Path::new(expanded.as_ref());
    let is_explicit = is_explicit_local_path(trimmed) || candidate.is_absolute();

    // Accept files inside the configured image output directory (absolute or
    // workspace-relative), plus absolute paths inside the system temp dir for
    // backward compatibility with pre-`output_dir` images. Relative paths never
    // match the temp-dir fallback so workspace exclusion rules still apply when
    // `ctx.root` itself lives under `/tmp`.
    let allowed_image_dir_path = if candidate.is_absolute() {
        canonical_if_under_image_dirs(candidate, &output_dir)
    } else {
        canonical_if_under_root(&ctx.root.join(candidate), &output_dir)
    };
    if let Some(canon) = allowed_image_dir_path {
        if !has_image_extension(&canon) {
            bail!("Refusing to upload non-image file: {}", canon.display());
        }
        return Ok(InputImageSource::LocalUpload(canon));
    }

    match ctx.resolve_readable_path(expanded.as_ref()) {
        Ok(local) if local.is_file() => {
            if !has_image_extension(&local) {
                bail!("Refusing to upload non-image file: {}", local.display());
            }
            return Ok(InputImageSource::LocalUpload(local));
        }
        Ok(_) if is_explicit => {
            bail!("Local image path is not a file: {trimmed}");
        }
        Err(err) if is_explicit => {
            let check_path = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                ctx.root.join(candidate)
            };
            if !check_path.exists() {
                bail!("Local image file not found: {trimmed}");
            }
            if check_path.is_dir() {
                bail!("Local image path is not a file: {trimmed}");
            }
            return Err(err).with_context(|| {
                format!(
                    "Local image path '{trimmed}' is not readable (must be inside the workspace, configured image output directory, temp directory, or configured read_roots)"
                )
            });
        }
        Ok(_) | Err(_) => {}
    }

    Ok(InputImageSource::ServerFilename(trimmed.to_string()))
}

// ── Actions: edit / txt2img / img2img / status / cancel ────────────────────

/// Run the Qwen Image 2.1 image-editing action.
///
/// Resolves the input image (from TUI attachments, a local path, or an
/// explicit server filename), uploads it to ComfyUI if needed, builds the edit
/// graph, and runs the shared submit/poll/download pipeline (asynchronously in
/// interactive sessions unless `wait=true`).
async fn run_edit(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut params = resolve_edit_params(args)?;

    // Resolve ALL input images (canvas + every non-empty reference) before
    // connecting to ComfyUI so a missing attachment or invalid local path fails
    // fast with an actionable error instead of an SSRF/DNS failure or a leaked
    // canvas upload.
    let mut sources = Vec::with_capacity(1 + args.reference_images.len());
    sources.push(resolve_input_image(&args.image, ctx).await?);
    for ref_raw in &args.reference_images {
        // Skip empty entries so a stray `""` never falls back to the last
        // attachment / generated image.
        if ref_raw.trim().is_empty() {
            continue;
        }
        sources.push(resolve_input_image(ref_raw, ctx).await?);
    }

    let timeouts = ComfyTimeouts::from_config(args, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    // Upload local files (canvas → `images.image_1`, refs → `image_2`, ...).
    for source in sources {
        params.images.push(match source {
            InputImageSource::LocalUpload(path) => {
                upload_image(&client, &base, &path, timeouts.request_secs).await?
            }
            InputImageSource::ServerFilename(name) => name,
        });
    }

    let graph = build_edit_graph(&params)?;
    let label = format_prompt_label_str("edit", &params.prompt);
    let queued_summary = format_edit_queued(&params);
    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        "image_gen:edit",
        label,
        "Qwen Image 2.1 edit",
        queued_summary,
        move |base, saved| format_edit_result(base, &params, saved),
    )
    .await
}

/// Run the text-to-image action.
///
/// When an engine [`crate::engine::BackgroundTaskSpawner`] is available in
/// `ctx.bg_tasks` (interactive TUI / Web sessions) and `args.wait` is not
/// `Some(true)`, this submits the workflow to ComfyUI synchronously and hands
/// off polling + download to a background Tokio task so the conversation turn
/// finishes immediately. Otherwise it falls back to synchronous execution.
async fn run_txt2img(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_txt2img_params(args)?;
    let graph = build_txt2img_graph(&params);

    let timeouts = ComfyTimeouts::from_config(args, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let label = format_prompt_label_str("txt2img", &params.prompt);
    let queued_summary = format_txt2img_queued(&params);
    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        "image_gen:txt2img",
        label,
        "Text-to-image generation",
        queued_summary,
        move |base, saved| format_txt2img_result(base, &params, saved),
    )
    .await
}

/// Run the image-to-image action.
///
/// Resolves the input image (explicit local path, ComfyUI filename, TUI
/// attachment, or most recently generated image), uploads it to ComfyUI if
/// local, builds the img2img graph (input fed through `LoadImage → VAEEncode`),
/// and runs the shared submit/poll/download pipeline. Background execution
/// follows the same rules as [`run_txt2img`].
async fn run_img2img(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut params = resolve_img2img_params(args)?;

    // Resolve the input image before connecting to ComfyUI so a missing
    // attachment or invalid local path fails fast with an actionable error
    // instead of an SSRF/DNS failure.
    let source = resolve_input_image(&args.image, ctx).await?;

    let timeouts = ComfyTimeouts::from_config(args, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    params.input_image = Some(match source {
        InputImageSource::LocalUpload(path) => {
            upload_image(&client, &base, &path, timeouts.request_secs).await?
        }
        InputImageSource::ServerFilename(name) => name,
    });

    let graph = build_txt2img_graph(&params);
    let label = format_prompt_label_str("img2img", &params.prompt);
    let queued_summary = format_txt2img_queued(&params);
    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        "image_gen:img2img",
        label,
        "Image-to-image generation",
        queued_summary,
        move |base, saved| format_txt2img_result(base, &params, saved),
    )
    .await
}

/// Inspect currently active background `image_gen` jobs.
fn run_status(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let Some(spawner) = ctx.bg_tasks.as_ref() else {
        return Ok(
            "No active background image_gen tasks (background execution is disabled in this mode)."
                .to_string(),
        );
    };
    let tasks: Vec<_> = spawner
        .snapshot()
        .into_iter()
        .filter(|t| t.tool_name.starts_with("image_gen:"))
        .collect();
    let requested = args.job_id.trim();
    if !requested.is_empty() {
        let matched: Vec<_> = tasks.into_iter().filter(|t| t.id == requested).collect();
        if matched.is_empty() {
            return Ok(format!(
                "No active background image_gen job with id '{requested}' (it may have already finished or been cancelled)."
            ));
        }
        return Ok(format_background_task_list(&matched));
    }
    if tasks.is_empty() {
        return Ok("No active background image_gen tasks.".to_string());
    }
    Ok(format_background_task_list(&tasks))
}

/// Cancel one or all running background `image_gen` jobs (also triggering
/// best-effort ComfyUI `/queue` removal or `/interrupt`).
fn run_cancel(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let Some(spawner) = ctx.bg_tasks.as_ref() else {
        return Ok("No active background image_gen tasks to cancel.".to_string());
    };
    let tasks: Vec<_> = spawner
        .snapshot()
        .into_iter()
        .filter(|t| t.tool_name.starts_with("image_gen:"))
        .collect();
    let requested = args.job_id.trim();

    if requested.eq_ignore_ascii_case("all") {
        if tasks.is_empty() {
            return Ok("No active background image_gen tasks to cancel.".to_string());
        }
        let mut cancelled = Vec::new();
        for t in tasks {
            if spawner.cancel(&t.id) {
                cancelled.push(t.id);
            }
        }
        return Ok(format!(
            "Cancelled {} image_gen background job(s): {}.",
            cancelled.len(),
            cancelled.join(", ")
        ));
    }

    if !requested.is_empty() {
        if !tasks.iter().any(|t| t.id == requested) {
            let active: Vec<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
            if active.is_empty() {
                return Ok(format!(
                    "No active background image_gen job with id '{requested}' (no image_gen jobs are currently running)."
                ));
            }
            bail!(
                "No active background image_gen job with id '{requested}'. Running image_gen job(s): {}.",
                active.join(", ")
            );
        }
        spawner.cancel(requested);
        return Ok(format!(
            "Cancelled image_gen background job {requested} (sent ComfyUI cancellation request)."
        ));
    }

    match tasks.as_slice() {
        [] => Ok("No active background image_gen tasks to cancel.".to_string()),
        [only] => {
            spawner.cancel(&only.id);
            Ok(format!(
                "Cancelled image_gen background job {} (sent ComfyUI cancellation request).",
                only.id
            ))
        }
        many => {
            let ids: Vec<&str> = many.iter().map(|t| t.id.as_str()).collect();
            bail!(
                "Multiple image_gen jobs are running ({}). Specify `job_id` or `job_id=\"all\"`.",
                ids.join(", ")
            );
        }
    }
}

fn format_edit_inputs(out: &mut String, images: &[String]) {
    if let Some((canvas, refs)) = images.split_first() {
        if refs.is_empty() {
            let _ = writeln!(out, "  input_image: {canvas}");
        } else {
            let _ = writeln!(out, "  input_image (<image1>): {canvas}");
            let _ = writeln!(out, "  reference_images ({}):", refs.len());
            for (i, ref_name) in refs.iter().enumerate() {
                let _ = writeln!(out, "    - <image{}>: {ref_name}", i + 2);
            }
        }
    }
}

fn format_edit_queued(p: &ResolvedEdit) -> String {
    let mut out = String::new();
    format_edit_inputs(&mut out, &p.images);
    if p.use_custom_size {
        let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    } else {
        let _ = writeln!(out, "  size: auto (matches input)  seed: {}", p.seed);
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    out.trim_end().to_string()
}

fn format_txt2img_queued(p: &ResolvedTxt2Img) -> String {
    let mut out = String::new();
    if let Some(input) = &p.input_image {
        let _ = writeln!(out, "  input_image: {input}");
    }
    if p.input_image.is_some() {
        let _ = writeln!(out, "  size: auto (matches input image)  seed: {}", p.seed);
    } else {
        let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    out.trim_end().to_string()
}

fn format_saved_images(out: &mut String, base: &Url, images: &[SavedImage]) {
    for img in images {
        if let Some(local) = &img.local_path {
            // Saved to the configured image output directory — the TUI detects
            // the image path and embeds the image inline in the conversation
            // window (see ui/images.rs).
            let _ = writeln!(out, "  image: {}", local.display());
        } else {
            let url = view_url(base, &img.filename, &img.subfolder, &img.typ);
            let _ = writeln!(out, "  image: {}", img.filename);
            let _ = writeln!(out, "    view: {url}");
            let _ = writeln!(
                out,
                "    (could not download locally — open the URL in a browser)"
            );
            if let Some(reason) = &img.download_error {
                let _ = writeln!(out, "    reason: {reason}");
            }
        }
    }
}

/// Format the result of a txt2img / img2img generation for display.
fn format_txt2img_result(base: &Url, p: &ResolvedTxt2Img, images: &[SavedImage]) -> String {
    let mut out = String::new();
    if p.input_image.is_some() {
        let _ = writeln!(out, "Re-rendered {} image(s) (img2img).", images.len());
    } else {
        let _ = writeln!(out, "Generated {} image(s).", images.len());
    }
    if let Some(input) = &p.input_image {
        let _ = writeln!(out, "  input_image: {input}");
    }
    let _ = writeln!(out, "  unet: {}", p.unet_name);
    let _ = writeln!(out, "  clip: {}", p.clip_name);
    let _ = writeln!(out, "  vae: {}", p.vae_name);
    if !p.loras.is_empty() {
        let _ = writeln!(out, "  loras ({}):", p.loras.len());
        for lora in &p.loras {
            if lora.trigger.is_empty() {
                let _ = writeln!(out, "    - {} (strength={})", lora.name, lora.strength);
            } else {
                let _ = writeln!(
                    out,
                    "    - {} (strength={}, trigger={})",
                    lora.name, lora.strength, lora.trigger
                );
            }
        }
    }
    if p.input_image.is_some() {
        let _ = writeln!(out, "  size: auto (matches input image)  seed: {}", p.seed);
    } else {
        let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    if p.negative_mode == "encode" && !p.negative_prompt.is_empty() {
        let _ = writeln!(out, "  negative: {}", p.negative_prompt);
    }
    let _ = writeln!(out, "  filename_prefix: {}", p.filename_prefix);
    out.push('\n');
    format_saved_images(&mut out, base, images);
    out.trim_end().to_string()
}

/// Format the result of an edit operation for display.
fn format_edit_result(base: &Url, p: &ResolvedEdit, images: &[SavedImage]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Edited image via Qwen Image 2.1 ({} output(s)).",
        images.len()
    );
    format_edit_inputs(&mut out, &p.images);
    let _ = writeln!(out, "  unet: {}", p.unet_name);
    let _ = writeln!(out, "  clip: {}", p.clip_name);
    let _ = writeln!(out, "  vae: {}", p.vae_name);
    if p.use_custom_size {
        let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    } else {
        let _ = writeln!(out, "  size: auto (matches input)  seed: {}", p.seed);
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    if !p.negative_prompt.is_empty() {
        let _ = writeln!(out, "  negative: {}", p.negative_prompt);
    }
    out.push('\n');
    format_saved_images(&mut out, base, images);
    out.trim_end().to_string()
}

/// Pull `(filename, subfolder, type)` tuples out of a ComfyUI `/history` outputs object.
fn extract_images(outputs: &Value) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    if let Some(nodes) = outputs.as_object() {
        for node in nodes.values() {
            if let Some(images) = node.get("images").and_then(Value::as_array) {
                for img in images {
                    let filename = img
                        .get("filename")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if filename.is_empty() {
                        continue;
                    }
                    let subfolder = img
                        .get("subfolder")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let typ = img
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("output")
                        .to_string();
                    out.push((filename.to_string(), subfolder, typ));
                }
            }
        }
    }
    out
}

/// Build a ComfyUI `/view` URL for a saved image.
fn view_url(base: &Url, filename: &str, subfolder: &str, typ: &str) -> String {
    let mut url = match base.join("view") {
        Ok(u) => u,
        Err(_) => return format!("{base}/view?filename={filename}&type={typ}"),
    };
    {
        let mut q = url.query_pairs_mut();
        q.append_pair("filename", filename);
        if !subfolder.is_empty() {
            q.append_pair("subfolder", subfolder);
        }
        q.append_pair("type", typ);
    }
    url.to_string()
}

/// Resolve a destination path inside `root` for a downloaded image, rejecting
/// absolute paths and any `..` traversal so an LLM- or server-supplied filename
/// cannot write outside the target directory. Pure and unit-testable.
fn dest_path(root: &Path, filename: &str) -> Result<PathBuf> {
    let name = filename.trim();
    if name.is_empty() || Path::new(name).is_absolute() {
        bail!("Refusing to write image outside the target directory: '{name}'");
    }
    if Path::new(name)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        bail!("Refusing to write image outside the target directory (traversal): '{name}'");
    }
    Ok(root.join(name))
}

/// Download a generated image from ComfyUI's `/view` endpoint and write it into
/// the configured output directory (`root`) so the TUI can embed it directly in
/// the conversation window instead of relying on a browser. Returns a specific,
/// human-readable error on any failure so callers can report *why* the download
/// failed rather than silently falling back to the remote `/view` URL.
async fn download_and_save(
    client: &Client,
    base: &Url,
    filename: &str,
    subfolder: &str,
    typ: &str,
    root: &Path,
    request_timeout_secs: u64,
) -> Result<PathBuf> {
    let url = view_url(base, filename, subfolder, typ);
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(request_timeout_secs))
        .send()
        .await
        .with_context(|| format!("network request to ComfyUI /view failed for '{filename}'"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("ComfyUI /view returned HTTP {status} for '{filename}'");
    }
    let bytes = resp.bytes().await.with_context(|| {
        format!("failed to read image body from ComfyUI /view for '{filename}'")
    })?;
    if bytes.is_empty() {
        bail!("ComfyUI /view returned an empty body for '{filename}'");
    }
    let dest = dest_path(root, filename)?;
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    tokio::fs::write(&dest, &bytes)
        .await
        .with_context(|| format!("failed to write image to {}", dest.display()))?;
    Ok(dest)
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

fn format_prompt_label_str(action: &str, prompt: &str) -> String {
    let prompt = prompt.trim();
    if prompt.is_empty() {
        action.to_string()
    } else {
        // Truncate long prompts by Unicode scalar value count.
        let short: String = prompt.chars().take(40).collect();
        let truncated = prompt.chars().nth(40).is_some();
        format!(
            "{action} [{}]",
            if truncated {
                format!("{short}…")
            } else {
                short
            }
        )
    }
}

fn format_prompt_label(action: &str, args: &Value) -> String {
    let prompt = args.get("prompt").and_then(Value::as_str).unwrap_or("");
    format_prompt_label_str(action, prompt)
}

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "image_gen";
    const DESCRIPTION: &'static str = "Generate or edit images via a local or remote ComfyUI server (configured under `[comfyui]` in config). Actions: `edit` (apply an edit instruction using Qwen Image 2.1; pass `image=` as the canvas `<image1>` and optional `reference_images=[...]` for reference images `<image2>`, `<image3>`, ... — accepts local paths, ComfyUI filenames, or session selectors `attachment`, `attachment:1`, `last_generated`; in multi-image prompts refer to images as `<image1>`, `<image2>`, ...), `txt2img` (generate an image from a text prompt with optional LoRA — one or more, stacked via the `loras` array; supports `clip_type` to select the CLIP architecture, defaulting to `\"krea2\"`, and `negative_mode` to choose between `\"zero_out\"` (Flux/Krea2, default) or `\"encode\"` (SDXL/SD1.5, encodes `negative_prompt`)), `img2img` (re-render an input image with a text prompt — image-to-image; pass `image=` or attach in the TUI, and set `denoise` < 1.0 to preserve the input's structure; shares `clip_type`, `negative_mode`, `negative_prompt`, and LoRA support with `txt2img`), `status` (list active background image_gen jobs), `cancel` (cancel a running background job by `job_id` or `\"all\"`, also signalling ComfyUI to stop). In interactive sessions, generation/editing actions submit immediately and poll/download asynchronously in the background so the image appears in chat automatically when finished (pass `wait=true` to block until completion).";
    const SUBACTIONS: &'static [&'static str] = &["edit", "txt2img", "img2img", "status", "cancel"];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<edit|txt2img|img2img|status|cancel> [prompt=...|job_id=...] [image=...] [reference_images=[...]] [width=..] [height=..] [aspect_ratio=16:9] [seed=..] [denoise=..] [clip_type=..] [negative_mode=zero_out|encode] [negative_prompt=..] [lora=.. | loras=[{name,strength,trigger},...]]";
    const SHORT_SUMMARY: &'static str =
        "Generate or edit images via ComfyUI (edit, txt2img, img2img, status, cancel).";
    type Args = ImageGenArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "edit" => &["prompt", "image"],
            "txt2img" => &["prompt"],
            "img2img" => &["prompt", "image"],
            "status" | "cancel" => &["job_id"],
            _ => &["prompt"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        match action {
            "edit" => Some(format_prompt_label("edit", args)),
            "txt2img" => Some(format_prompt_label("txt2img", args)),
            "img2img" => Some(format_prompt_label("img2img", args)),
            "status" | "cancel" => {
                let id = args
                    .get("job_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if id.is_empty() {
                    Some(action.to_string())
                } else {
                    Some(format!("{action} {id}"))
                }
            }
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
            ImageGenAction::Edit => run_edit(&args, ctx).await,
            ImageGenAction::Txt2Img => run_txt2img(&args, ctx).await,
            ImageGenAction::Img2Img => run_img2img(&args, ctx).await,
            ImageGenAction::Status => run_status(&args, ctx),
            ImageGenAction::Cancel => run_cancel(&args, ctx),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn resolve_image_output_dir_defaults_to_xdg_cache() {
        let ws = Path::new("/workspace");
        let settings = ComfyUiSettings::default();
        let dir = resolve_image_output_dir(&settings, ws);
        // Should end with archon/images
        assert!(
            dir.ends_with("archon/images"),
            "expected path ending in archon/images, got: {}",
            dir.display()
        );
        // Whitespace-only output_dir falls back to the same default.
        let blank = ComfyUiSettings {
            output_dir: "   \t  ".into(),
            ..Default::default()
        };
        assert_eq!(resolve_image_output_dir(&blank, ws), dir);
    }

    #[test]
    fn resolve_image_output_dir_respects_custom_path() {
        let settings = ComfyUiSettings {
            output_dir: "/custom/output/dir".into(),
            ..Default::default()
        };
        let dir = resolve_image_output_dir(&settings, Path::new("/workspace"));
        assert_eq!(dir, PathBuf::from("/custom/output/dir"));
    }

    #[test]
    fn resolve_image_output_dir_expands_tilde() {
        let settings = ComfyUiSettings {
            output_dir: "~/Pictures/generated".into(),
            ..Default::default()
        };
        let dir = resolve_image_output_dir(&settings, Path::new("/workspace"));
        // Should not contain ~ after expansion
        assert!(!dir.to_string_lossy().contains('~'));
        assert!(dir.ends_with("Pictures/generated"));
    }

    #[test]
    fn resolve_image_output_dir_anchors_relative_path_to_workspace() {
        let settings = ComfyUiSettings {
            output_dir: "renders/comfy".into(),
            ..Default::default()
        };
        let dir = resolve_image_output_dir(&settings, Path::new("/my/workspace"));
        assert_eq!(dir, PathBuf::from("/my/workspace/renders/comfy"));
    }

    #[test]
    fn canonical_if_under_root_accepts_child_and_rejects_outside() {
        let dir = tempfile::tempdir().unwrap();
        let child = dir.path().join("child.png");
        std::fs::write(&child, b"fake").unwrap();

        // File under root is accepted.
        assert!(canonical_if_under_root(&child, dir.path()).is_some());

        // File outside root is rejected.
        let other = tempfile::tempdir().unwrap();
        let outside = other.path().join("outside_test_file.png");
        std::fs::write(&outside, b"fake").unwrap();
        assert!(canonical_if_under_root(&outside, dir.path()).is_none());
    }

    #[test]
    fn canonical_if_under_image_dirs_falls_back_to_temp_dir() {
        // Place a file in the system temp dir.
        let tmp_file = std::env::temp_dir().join(format!("archon_test_{}.png", std::process::id()));
        std::fs::write(&tmp_file, b"fake-png").unwrap();

        // Use a different output dir that does NOT contain the file.
        let other_dir = tempfile::tempdir().unwrap();

        // File inside output_dir is accepted.
        let in_output = other_dir.path().join("in_output.png");
        std::fs::write(&in_output, b"fake-png").unwrap();
        assert!(canonical_if_under_image_dirs(&in_output, other_dir.path()).is_some());

        // File in system temp dir is still accepted via backward-compat fallback.
        assert!(canonical_if_under_image_dirs(&tmp_file, other_dir.path()).is_some());

        let _ = std::fs::remove_file(&tmp_file);
    }

    #[tokio::test]
    async fn resolve_input_image_resolves_custom_and_relative_output_dir() {
        use crate::config::Config;
        use crate::tools::SessionToolState;

        let ws = tempfile::tempdir().unwrap();
        let ws_root = dunce::canonicalize(ws.path()).unwrap();

        // 1. Custom absolute output_dir (distinct from workspace and temp_dir root).
        let custom_out = tempfile::tempdir().unwrap();
        let custom_png = custom_out.path().join("custom_bare_00001_.png");
        std::fs::write(&custom_png, b"\x89PNG\r\n\x1a\n").unwrap();
        let custom_txt = custom_out.path().join("not_an_image.txt");
        std::fs::write(&custom_txt, b"plain text").unwrap();

        let mut cfg = Config::default();
        cfg.comfyui.output_dir = custom_out.path().to_string_lossy().into_owned();
        let ctx = ToolContext {
            root: ws_root.clone(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        };

        // Bare filename resolves from custom output_dir.
        let got_bare = resolve_input_image("custom_bare_00001_.png", &ctx)
            .await
            .unwrap();
        assert_eq!(
            got_bare,
            InputImageSource::LocalUpload(dunce::canonicalize(&custom_png).unwrap())
        );

        // Absolute path inside custom output_dir resolves.
        let got_abs = resolve_input_image(&custom_png.to_string_lossy(), &ctx)
            .await
            .unwrap();
        assert_eq!(
            got_abs,
            InputImageSource::LocalUpload(dunce::canonicalize(&custom_png).unwrap())
        );

        // Non-image file inside custom output_dir is refused.
        let err_txt = resolve_input_image(&custom_txt.to_string_lossy(), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err_txt.contains("Refusing to upload non-image"),
            "{err_txt}"
        );

        // 2. Relative output_dir (even a hidden workspace subdirectory) anchors to ctx.root.
        let rel_dir = ws_root.join(".generated");
        std::fs::create_dir_all(&rel_dir).unwrap();
        let rel_png = rel_dir.join("rel_render_00001_.png");
        std::fs::write(&rel_png, b"\x89PNG\r\n\x1a\n").unwrap();

        let mut rel_cfg = Config::default();
        rel_cfg.comfyui.output_dir = ".generated".into();
        let rel_ctx = ToolContext {
            root: ws_root.clone(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: rel_cfg,
            attachments: None,
            bg_tasks: None,
        };

        let got_rel_bare = resolve_input_image("rel_render_00001_.png", &rel_ctx)
            .await
            .unwrap();
        assert_eq!(
            got_rel_bare,
            InputImageSource::LocalUpload(dunce::canonicalize(&rel_png).unwrap())
        );

        let got_rel_path = resolve_input_image(".generated/rel_render_00001_.png", &rel_ctx)
            .await
            .unwrap();
        assert_eq!(
            got_rel_path,
            InputImageSource::LocalUpload(dunce::canonicalize(&rel_png).unwrap())
        );
    }
    #[test]
    fn view_url_includes_filename_type_and_subfolder() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let url = view_url(&base, "image_gen_00001_.png", "portraits", "output");
        assert!(url.starts_with("http://localhost:8188/view?"));
        assert!(url.contains("filename=image_gen_00001_.png"));
        assert!(url.contains("subfolder=portraits"));
        assert!(url.contains("type=output"));

        // Empty subfolder is omitted.
        let url2 = view_url(&base, "shot.png", "", "output");
        assert!(!url2.contains("subfolder="));
    }

    #[test]
    fn extract_images_collects_all_outputs() {
        let outputs = json!({
            "7": { "images": [
                { "filename": "a.png", "subfolder": "", "type": "output" },
                { "filename": "b.png", "subfolder": "portraits", "type": "temp" }
            ]},
            "9": { "gifs": [ { "filename": "ignored.gif" } ] }
        });
        let imgs = extract_images(&outputs);
        assert_eq!(imgs.len(), 2);
        assert_eq!(
            imgs[0],
            ("a.png".to_string(), "".to_string(), "output".to_string())
        );
        assert_eq!(
            imgs[1],
            (
                "b.png".to_string(),
                "portraits".to_string(),
                "temp".to_string()
            )
        );
    }

    #[test]
    fn dest_path_accepts_relative_and_rejects_absolute_or_traversal() {
        let root = Path::new("/tmp");
        // Normal relative filename is accepted and joined under the target dir.
        assert_eq!(
            dest_path(root, "image_gen_00004_.png").unwrap(),
            PathBuf::from("/tmp/image_gen_00004_.png")
        );
        // Absolute paths are rejected.
        assert!(dest_path(root, "/etc/cron.d/evil").is_err());
        // Any `..` traversal is rejected.
        assert!(dest_path(root, "../../evil.png").is_err());
        assert!(dest_path(root, "a/../../evil.png").is_err());
        // Empty / whitespace-only names are rejected.
        assert!(dest_path(root, "").is_err());
        assert!(dest_path(root, "   ").is_err());
    }

    #[test]
    fn comfy_status_error_detail_prefers_execution_error_message() {
        let status = json!({
            "status_str": "error",
            "completed": false,
            "messages": [
                ["execution_start", {"prompt_id": "abc"}],
                ["execution_cached", {"nodes": []}],
                ["execution_error", {
                    "prompt_id": "abc",
                    "node_id": "1",
                    "node_type": "UNETLoader",
                    "exception_message": "Model not found: qwen_image_2.1.safetensors",
                    "exception_type": "ValueError"
                }]
            ]
        });
        assert_eq!(
            comfy_status_error_detail(&status),
            "Model not found: qwen_image_2.1.safetensors"
        );

        // No execution_error entry → falls back to the raw JSON so nothing is lost.
        let status2 = json!({ "status_str": "error", "messages": [["execution_start", {}]] });
        assert!(comfy_status_error_detail(&status2).contains("status_str"));

        // No messages array at all → raw JSON fallback.
        let status3 = json!({ "status_str": "failure" });
        assert!(comfy_status_error_detail(&status3).contains("failure"));
    }

    #[test]
    fn format_saved_images_reports_download_failure_reason() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let img = SavedImage {
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: None,
            download_error: Some(
                "ComfyUI /view returned HTTP 404 for 'Krea2_turbo_00001_.png'".to_string(),
            ),
        };
        let mut out = String::new();
        format_saved_images(&mut out, &base, &[img]);
        assert!(
            out.contains("could not download locally"),
            "unexpected: {out}"
        );
        assert!(
            out.contains("reason: ComfyUI /view returned HTTP 404"),
            "expected the specific failure reason: {out}"
        );
        assert!(
            out.contains("view: http://localhost:8188/view?"),
            "fallback /view URL should still be shown: {out}"
        );

        // When no reason is recorded, the generic line appears without a reason line.
        let img_noreason = SavedImage {
            filename: "x.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: None,
            download_error: None,
        };
        let mut out2 = String::new();
        format_saved_images(&mut out2, &base, &[img_noreason]);
        assert!(
            out2.contains("could not download locally"),
            "unexpected: {out2}"
        );
        assert!(!out2.contains("reason:"), "no reason line expected: {out2}");
    }

    #[test]
    fn args_reject_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "image_gen",
            &json!({ "action": "edit", "prompt": "a cat", "bogus_field": 1 }),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unknown field `bogus_field`"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn args_accept_string_valued_floats() {
        // Regression: LLMs sometimes emit float params (cfg/denoise/strength) as
        // JSON strings ("1") instead of numbers, which used to fail with
        // `invalid type: string "1", expected f64`. Every float field must now
        // accept both the string and numeric forms.
        let args: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "txt2img",
                "prompt": "x",
                "cfg": "1",
                "denoise": "0.75",
                "lora_strength": "0.8",
                "seed": "9.876543210987654e+15",
                "loras": [
                    { "name": "a.safetensors", "strength": "1" },
                    { "name": "b.safetensors" }
                ]
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.cfg, Some(1.0));
        assert_eq!(args.denoise, Some(0.75));
        assert_eq!(args.lora_strength, Some(0.8));
        assert_eq!(args.seed, Some(9_876_543_210_987_654));
        assert_eq!(args.loras[0].strength, Some(1.0));
        assert_eq!(args.loras[1].strength, None);

        // Numeric (non-string) floats must keep working too.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "x",
            "cfg": 7.5,
            "denoise": 1
        }))
        .unwrap();
        assert_eq!(args2.cfg, Some(7.5));
        assert_eq!(args2.denoise, Some(1.0));
    }

    #[test]
    fn resolve_timeout_secs_defaults_and_overrides() {
        let mut settings = ComfyUiSettings::default();
        // Omitted → default 180s from settings.
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "x"
        }))
        .unwrap();
        assert_eq!(
            resolve_timeout_secs(&args, &settings),
            crate::config::DEFAULT_COMFYUI_POLL_TIMEOUT_SECS
        );

        // Configured poll_timeout_secs is used when arg is omitted.
        settings.poll_timeout_secs = 420;
        assert_eq!(resolve_timeout_secs(&args, &settings), 420);

        // Explicit per-call override wins over config.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "x",
            "timeout_secs": 300
        }))
        .unwrap();
        assert_eq!(resolve_timeout_secs(&args2, &settings), 300);

        // Zero per-call override falls back to config instead of timing out immediately.
        let args3: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "x",
            "timeout_secs": 0
        }))
        .unwrap();
        assert_eq!(resolve_timeout_secs(&args3, &settings), 420);
    }

    #[tokio::test]
    async fn emit_progress_forwards_events_when_task_local_scoped() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        TOOL_PROGRESS_TX
            .scope(tx, async {
                emit_progress("sampling... 5s elapsed".into());
            })
            .await;

        let ev = rx
            .try_recv()
            .expect("expected a ToolStarted progress event");
        match ev {
            EngineEvent::ToolStarted {
                summary,
                label,
                index,
                total,
            } => {
                assert_eq!(summary, "sampling... 5s elapsed");
                assert!(label.is_none());
                assert_eq!(index, 0);
                assert_eq!(total, 0);
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn url_join_appends_correctly_with_path_prefix() {
        // Simulates the normalized base URL (always ends with '/') that
        // `build_client` produces after path normalization.
        let base = Url::parse("http://host:8188/comfyui/").unwrap();
        assert_eq!(
            base.join("prompt").unwrap().as_str(),
            "http://host:8188/comfyui/prompt"
        );
        assert_eq!(
            base.join("history/abc123").unwrap().as_str(),
            "http://host:8188/comfyui/history/abc123"
        );

        // Without trailing slash, join would replace the last segment — this is
        // why build_client normalizes. Verify the broken case for documentation.
        let no_slash = Url::parse("http://host:8188/comfyui").unwrap();
        assert_eq!(
            no_slash.join("prompt").unwrap().as_str(),
            "http://host:8188/prompt", // wrong! last segment replaced
        );
    }

    // ── Edit action tests ────────────────────────────────────────────────────

    fn resolved_edit(input_image: &str, prompt: &str) -> ResolvedEdit {
        ResolvedEdit {
            unet_name: EDIT_DEFAULT_UNET.to_string(),
            clip_name: EDIT_DEFAULT_CLIP.to_string(),
            vae_name: EDIT_DEFAULT_VAE.to_string(),
            images: vec![input_image.to_string()],
            prompt: prompt.into(),
            negative_prompt: String::new(),
            use_custom_size: false,
            width: 1024,
            height: 1024,
            seed: 12345,
            steps: 25,
            cfg: 1.0,
            sampler_name: "euler".into(),
            scheduler: "simple".into(),
            denoise: 1.0,
            filename_prefix: "image_edit".into(),
        }
    }

    #[test]
    fn build_edit_graph_has_expected_nodes_and_wiring() {
        let mut p = resolved_edit("input.png", "change shirt to blue");
        p.negative_prompt = "blurry, watermark".into();
        let g = build_edit_graph(&p).unwrap();
        let obj = g.as_object().unwrap();
        assert_eq!(obj.len(), 11);

        // UNET loader.
        assert_eq!(obj["1"]["class_type"], "UNETLoader");
        assert_eq!(obj["1"]["inputs"]["unet_name"], EDIT_DEFAULT_UNET);

        // CLIP loader.
        assert_eq!(obj["2"]["class_type"], "CLIPLoader");
        assert_eq!(obj["2"]["inputs"]["clip_name"], EDIT_DEFAULT_CLIP);
        assert_eq!(obj["2"]["inputs"]["type"], "qwen_image");

        // VAE loader.
        assert_eq!(obj["3"]["class_type"], "VAELoader");
        assert_eq!(obj["3"]["inputs"]["vae_name"], EDIT_DEFAULT_VAE);

        // LoadImage references the uploaded filename.
        assert_eq!(obj["4"]["class_type"], "LoadImage");
        assert_eq!(obj["4"]["inputs"]["image"], "input.png");

        // TextEncodeQwenImage21 wiring (including negative_prompt).
        let te = &obj["5"]["inputs"];
        assert_eq!(te["prompt"], "change shirt to blue");
        assert_eq!(te["negative_prompt"], "blurry, watermark");
        assert_eq!(te["clip"], json!(["2", 0]));
        assert_eq!(te["images.image_1"], json!(["4", 0]));
        assert_eq!(te["vae"], json!(["3", 0]));

        // QwenImage21Cache wraps the UNET.
        assert_eq!(obj["6"]["class_type"], "QwenImage21Cache");
        assert_eq!(obj["6"]["inputs"]["model"], json!(["1", 0]));

        // KSampler wiring.
        let ks = &obj["7"]["inputs"];
        assert_eq!(ks["seed"], 12345);
        assert_eq!(ks["steps"], 25);
        assert_eq!(ks["cfg"], 1.0);
        assert_eq!(ks["sampler_name"], "euler");
        assert_eq!(ks["scheduler"], "simple");
        assert_eq!(ks["denoise"], 1.0);
        assert_eq!(ks["model"], json!(["6", 0]));
        assert_eq!(ks["positive"], json!(["5", 0]));
        assert_eq!(ks["negative"], json!(["5", 1]));
        assert_eq!(ks["latent_image"], json!(["8", 0]));

        // ComfySwitchNode selects the encoded-image latent by default (switch=false).
        let sw = &obj["8"]["inputs"];
        assert_eq!(sw["switch"], false);
        assert_eq!(sw["on_false"], json!(["5", 2]));
        assert_eq!(sw["on_true"], json!(["9", 0]));

        // VAEDecode uses the VAE loader output.
        assert_eq!(obj["10"]["inputs"]["samples"], json!(["7", 0]));
        assert_eq!(obj["10"]["inputs"]["vae"], json!(["3", 0]));

        // Standard SaveImage writes PNG without SaveImageAdvanced DynamicCombo inputs.
        assert_eq!(obj["11"]["class_type"], "SaveImage");
        assert_eq!(obj["11"]["inputs"]["filename_prefix"], "image_edit");
        assert_eq!(obj["11"]["inputs"]["images"], json!(["10", 0]));

        // When custom dimensions are requested, ComfySwitchNode flips to EmptyLatentImage.
        p.use_custom_size = true;
        p.width = 512;
        p.height = 768;
        let g_custom = build_edit_graph(&p).unwrap();
        assert_eq!(g_custom["8"]["inputs"]["switch"], true);
        assert_eq!(g_custom["9"]["inputs"]["width"], 512);
        assert_eq!(g_custom["9"]["inputs"]["height"], 768);
    }

    #[test]
    fn build_edit_graph_wires_reference_images_as_image_2_and_beyond() {
        let mut p = resolved_edit(
            "canvas.png",
            "Replace the outfit on the person in <image1> with the outfit in <image2>",
        );
        p.images.push("outfit_ref.png".to_string());
        p.images.push("style_ref.png".to_string());
        let g = build_edit_graph(&p).unwrap();
        let obj = g.as_object().unwrap();

        // Canvas is image_1 (node 4).
        assert_eq!(obj["4"]["inputs"]["image"], "canvas.png");
        let te = &obj["5"]["inputs"];
        assert_eq!(te["images.image_1"], json!(["4", 0]));
        assert_eq!(te["images.image_2"], json!(["12", 0]));
        assert_eq!(te["images.image_3"], json!(["13", 0]));

        // Each reference has its own LoadImage node.
        assert_eq!(obj["12"]["class_type"], "LoadImage");
        assert_eq!(obj["12"]["inputs"]["image"], "outfit_ref.png");
        assert_eq!(obj["13"]["class_type"], "LoadImage");
        assert_eq!(obj["13"]["inputs"]["image"], "style_ref.png");

        // No image_4 slot (only two references).
        assert!(te.get("images.image_4").is_none());
    }

    #[test]
    fn build_edit_graph_errors_when_images_empty() {
        let mut p = resolved_edit("canvas.png", "edit something");
        p.images.clear();
        let err = build_edit_graph(&p).unwrap_err().to_string();
        assert!(err.contains("at least one input image"), "{err}");
    }

    #[test]
    fn format_edit_queued_and_result_handle_single_multi_and_empty_images() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let img = SavedImage {
            filename: "out.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/out.png")),
            download_error: None,
        };

        // Single image: plain `input_image:`.
        let single = resolved_edit("canvas.png", "brighten");
        let q_single = format_edit_queued(&single);
        assert!(q_single.contains("input_image: canvas.png"), "{q_single}");
        assert!(!q_single.contains("reference_images"), "{q_single}");

        // Multi-image: labels `<image1>` and each reference `<image2>`, `<image3>`.
        let mut multi = resolved_edit("canvas.png", "swap outfit from <image2>");
        multi.images.push("outfit.png".to_string());
        multi.images.push("style.png".to_string());
        let q_multi = format_edit_queued(&multi);
        assert!(
            q_multi.contains("input_image (<image1>): canvas.png"),
            "{q_multi}"
        );
        assert!(q_multi.contains("reference_images (2):"), "{q_multi}");
        assert!(q_multi.contains("- <image2>: outfit.png"), "{q_multi}");
        assert!(q_multi.contains("- <image3>: style.png"), "{q_multi}");

        let r_multi = format_edit_result(&base, &multi, std::slice::from_ref(&img));
        assert!(
            r_multi.contains("input_image (<image1>): canvas.png"),
            "{r_multi}"
        );
        assert!(r_multi.contains("- <image2>: outfit.png"), "{r_multi}");

        // Empty images must never panic.
        let mut empty = resolved_edit("canvas.png", "test");
        empty.images.clear();
        let _ = format_edit_queued(&empty);
        let _ = format_edit_result(&base, &empty, &[img]);
    }

    #[test]
    fn reference_images_accepts_string_array_null_or_omitted() {
        let single: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "edit",
                "prompt": "x",
                "reference_images": "ref.png"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(single.reference_images, vec!["ref.png".to_string()]);

        let multi: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "edit",
                "prompt": "x",
                "reference_images": ["a.png", "b.png"]
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(
            multi.reference_images,
            vec!["a.png".to_string(), "b.png".to_string()]
        );

        let null_val: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "edit",
                "prompt": "x",
                "reference_images": null
            }),
            Tool::NAME,
        )
        .unwrap();
        assert!(null_val.reference_images.is_empty());

        // Omitted → empty (canvas-only edit still works).
        let none: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "edit",
                "prompt": "x"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert!(none.reference_images.is_empty());
    }

    #[test]
    fn resolve_edit_params_applies_defaults() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "change shirt to blue"
        }))
        .unwrap();
        let p = resolve_edit_params(&args).unwrap();
        assert_eq!(p.unet_name, EDIT_DEFAULT_UNET);
        assert_eq!(p.clip_name, EDIT_DEFAULT_CLIP);
        assert_eq!(p.vae_name, EDIT_DEFAULT_VAE);
        assert_eq!(p.prompt, "change shirt to blue");
        assert_eq!(p.negative_prompt, "");
        assert!(!p.use_custom_size);
        assert_eq!(p.steps, 25);
        assert_eq!(p.cfg, 1.0);
        assert_eq!(p.sampler_name, "euler");
        assert_eq!(p.scheduler, "simple");
        assert_eq!(p.denoise, 1.0);
        assert_eq!(p.width, DEFAULT_WIDTH);
        assert_eq!(p.height, DEFAULT_HEIGHT);
        assert_eq!(p.filename_prefix, "image_edit");
    }

    #[test]
    fn resolve_edit_params_respects_overrides() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it sunset",
            "negative_prompt": "oversaturated",
            "unet_name": "custom_unet.safetensors",
            "clip_name": "custom_clip.safetensors",
            "vae_name": "custom_vae.safetensors",
            "steps": 40,
            "cfg": 2.5,
            "sampler_name": "dpmpp_2m",
            "scheduler": "karras",
            "denoise": 0.7,
            "width": 512,
            "height": 768,
            "seed": 999,
            "filename_prefix": "my_edit"
        }))
        .unwrap();
        let p = resolve_edit_params(&args).unwrap();
        assert_eq!(p.unet_name, "custom_unet.safetensors");
        assert_eq!(p.clip_name, "custom_clip.safetensors");
        assert_eq!(p.vae_name, "custom_vae.safetensors");
        assert_eq!(p.negative_prompt, "oversaturated");
        assert!(p.use_custom_size);
        assert_eq!(p.steps, 40);
        assert_eq!(p.cfg, 2.5);
        assert_eq!(p.sampler_name, "dpmpp_2m");
        assert_eq!(p.scheduler, "karras");
        assert_eq!(p.denoise, 0.7);
        assert_eq!(p.width, 512);
        assert_eq!(p.height, 768);
        assert_eq!(p.seed, 999);
        assert_eq!(p.filename_prefix, "my_edit");
    }

    #[test]
    fn resolve_edit_params_requires_prompt() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit"
        }))
        .unwrap();
        let err = resolve_edit_params(&args).unwrap_err().to_string();
        assert!(err.contains("prompt"), "unexpected: {err}");
    }

    // ── Aspect ratio / dimension resolution tests ────────────────────────────

    #[test]
    fn parse_aspect_ratio_accepts_common_formats() {
        assert!((parse_aspect_ratio("16:9").unwrap() - 16.0 / 9.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("4:3").unwrap() - 4.0 / 3.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("1:1").unwrap() - 1.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("21:9").unwrap() - 21.0 / 9.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("16x9").unwrap() - 16.0 / 9.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("16X9").unwrap() - 16.0 / 9.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("16-9").unwrap() - 16.0 / 9.0).abs() < 1e-9);
        assert!((parse_aspect_ratio("1.78").unwrap() - 1.78).abs() < 1e-9);
        assert!((parse_aspect_ratio("1.78e0").unwrap() - 1.78).abs() < 1e-9);
        // Blank / invalid / non-positive / non-finite / extreme → None.
        assert!(parse_aspect_ratio("").is_none());
        assert!(parse_aspect_ratio("   ").is_none());
        assert!(parse_aspect_ratio("abc").is_none());
        assert!(
            parse_aspect_ratio("16:0").is_none(),
            "zero height is invalid"
        );
        assert!(parse_aspect_ratio("0:9").is_none(), "zero width is invalid");
        assert!(
            parse_aspect_ratio("16:-9").is_none(),
            "negative height is invalid"
        );
        assert!(
            parse_aspect_ratio("-1.78").is_none(),
            "negative ratio is invalid"
        );
        assert!(parse_aspect_ratio("inf").is_none());
        assert!(parse_aspect_ratio("NaN").is_none());
        assert!(parse_aspect_ratio("1e308:1e-308").is_none());
        assert!(parse_aspect_ratio("1e-308").is_none());
        assert!(parse_aspect_ratio("1000:1").is_none());
        assert!(parse_aspect_ratio("1:1000").is_none());
    }

    #[test]
    fn resolve_dimensions_explicit_size_and_default() {
        // Both explicit → passed through unchanged.
        assert_eq!(
            resolve_dimensions(Some(512), Some(768), "").unwrap(),
            (512, 768)
        );
        // One side only → the other defaults to 1024 (existing behavior).
        assert_eq!(
            resolve_dimensions(Some(832), None, "").unwrap(),
            (832, 1024)
        );
        assert_eq!(
            resolve_dimensions(None, Some(640), "").unwrap(),
            (1024, 640)
        );
        // Nothing set → 1024×1024.
        assert_eq!(resolve_dimensions(None, None, "").unwrap(), (1024, 1024));
    }

    #[test]
    fn resolve_dimensions_derives_from_aspect_ratio() {
        // 1:1 → square at ~1 MP.
        assert_eq!(resolve_dimensions(None, None, "1:1").unwrap(), (1024, 1024));

        // 16:9 → landscape, area ≈ 1 MP, both multiples of 8.
        let (w, h) = resolve_dimensions(None, None, "16:9").unwrap();
        assert_eq!((w, h), (1368, 768));
        assert_eq!(w % 8, 0);
        assert_eq!(h % 8, 0);
        let area = (w as f64) * (h as f64);
        let base = 1024.0 * 1024.0;
        assert!(
            (area - base).abs() / base < 0.05,
            "area {area} should be within 5% of 1 MP"
        );

        // 9:16 → portrait (mirror of 16:9).
        let (w, h) = resolve_dimensions(None, None, "9:16").unwrap();
        assert_eq!((w, h), (768, 1368));

        // Explicit size still wins over aspect ratio.
        assert_eq!(
            resolve_dimensions(Some(512), Some(512), "16:9").unwrap(),
            (512, 512)
        );

        // Invalid non-empty aspect ratios return an error instead of silently defaulting.
        for bad in ["abc", "16:0", "16:-9", "inf", "NaN", "1e-308"] {
            let err = resolve_dimensions(None, None, bad).unwrap_err().to_string();
            assert!(
                err.contains("aspect_ratio"),
                "expected aspect_ratio error for '{bad}': {err}"
            );
        }
    }

    #[test]
    fn resolve_txt2img_params_applies_aspect_ratio() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley",
            "aspect_ratio": "16:9"
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        assert!(
            p.width > p.height,
            "expected landscape: {}x{}",
            p.width,
            p.height
        );
        assert_eq!(p.width % 8, 0);
        assert_eq!(p.height % 8, 0);

        // Explicit width/height take precedence over aspect_ratio.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley",
            "width": 512,
            "height": 512,
            "aspect_ratio": "16:9"
        }))
        .unwrap();
        let p2 = resolve_txt2img_params(&args2).unwrap();
        assert_eq!((p2.width, p2.height), (512, 512));

        // Invalid aspect_ratio fails loudly.
        let args3: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley",
            "aspect_ratio": "wide"
        }))
        .unwrap();
        let err = resolve_txt2img_params(&args3).unwrap_err().to_string();
        assert!(err.contains("aspect_ratio"), "unexpected: {err}");
    }

    #[test]
    fn resolve_edit_params_aspect_ratio_enables_custom_size() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it sunset",
            "aspect_ratio": "9:16"
        }))
        .unwrap();
        let p = resolve_edit_params(&args).unwrap();
        assert!(p.use_custom_size, "aspect ratio should force a custom size");
        assert!(
            p.height > p.width,
            "expected portrait: {}x{}",
            p.width,
            p.height
        );

        // No aspect ratio and no explicit size → auto (matches input).
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it sunset"
        }))
        .unwrap();
        assert!(!resolve_edit_params(&args2).unwrap().use_custom_size);

        // Invalid aspect_ratio fails instead of silently forcing 1024×1024 custom sizing.
        let args3: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it sunset",
            "aspect_ratio": "wide"
        }))
        .unwrap();
        let err = resolve_edit_params(&args3).unwrap_err().to_string();
        assert!(err.contains("aspect_ratio"), "unexpected: {err}");
    }

    #[test]
    fn format_edit_result_reports_auto_vs_custom_size_and_negative_prompt() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_edit("input.png", "change shirt to blue");
        let img = SavedImage {
            filename: "image_edit_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/image_edit_00001_.png")),
            download_error: None,
        };
        let out_auto = format_edit_result(&base, &p, std::slice::from_ref(&img));
        assert!(
            out_auto.contains("/tmp/image_edit_00001_.png"),
            "unexpected: {out_auto}"
        );
        assert!(
            out_auto.contains("Qwen Image 2.1"),
            "unexpected: {out_auto}"
        );
        assert!(
            out_auto.contains("size: auto (matches input)"),
            "expected auto size label: {out_auto}"
        );
        assert!(
            !out_auto.contains("1024x1024"),
            "must not misreport default 1024x1024 when matching input: {out_auto}"
        );
        assert!(
            out_auto.contains("change shirt to blue"),
            "unexpected: {out_auto}"
        );

        p.use_custom_size = true;
        p.width = 512;
        p.height = 768;
        p.negative_prompt = "blurry".into();
        let out_custom = format_edit_result(&base, &p, &[img]);
        assert!(
            out_custom.contains("size: 512x768"),
            "expected custom dimensions: {out_custom}"
        );
        assert!(
            out_custom.contains("negative: blurry"),
            "expected negative prompt line: {out_custom}"
        );
    }

    #[test]
    fn edit_action_deserializes_correctly() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it blue",
            "image": "my_photo.png"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Edit);
        assert_eq!(args.image, "my_photo.png");
    }

    #[test]
    fn header_label_for_edit_counts_unicode_chars_not_bytes() {
        assert_eq!(
            Tool::header_label(&json!({ "action": "edit" })).as_deref(),
            Some("edit")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "edit", "prompt": "make shirt blue" }))
                .as_deref(),
            Some("edit [make shirt blue]")
        );
        // 15 Chinese characters = 45 UTF-8 bytes, but <= 40 chars: must NOT truncate.
        let zh_short = "把他的衬衫改成亮蓝色并保留背景";
        assert_eq!(zh_short.chars().count(), 15);
        assert!(zh_short.len() > 40);
        assert_eq!(
            Tool::header_label(&json!({ "action": "edit", "prompt": zh_short })).as_deref(),
            Some("edit [把他的衬衫改成亮蓝色并保留背景]")
        );
        // 41 ASCII characters: must truncate to 40 + ellipsis.
        let long = "a".repeat(41);
        let expected = format!("edit [{}…]", "a".repeat(40));
        assert_eq!(
            Tool::header_label(&json!({ "action": "edit", "prompt": long })).as_deref(),
            Some(expected.as_str())
        );
    }

    #[test]
    fn positional_keys_dispatch_by_action() {
        let mut empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("edit", &empty), &["action"]);
        // A non-action token defaults to the fallback positional order.
        assert_eq!(Tool::positional_keys("a cat", &empty), &["prompt"]);

        empty.insert("action".into(), json!("edit"));
        assert_eq!(
            Tool::positional_keys("make it blue", &empty),
            &["prompt", "image"]
        );
    }

    #[tokio::test]
    async fn run_edit_fails_fast_when_no_attachment_even_with_private_http_blocked() {
        use crate::config::Config;
        // Default config has `http_allow_private = false`; missing attachment must
        // report "No attached image found" before hitting SSRF/DNS validation.
        let cfg = Config::default();

        let ctx = ToolContext {
            root: std::env::temp_dir(),
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 0,
        };

        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "change shirt to blue"
        }))
        .unwrap();

        let result = run_edit(&args, &ctx).await;
        assert!(
            result.is_err(),
            "expected an error when no attachment is available"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("No attached image found"),
            "unexpected error message: {err}"
        );
    }

    #[tokio::test]
    async fn upload_image_streams_multipart_file_and_parses_server_name() {
        use axum::{Router, body::Bytes, http::HeaderMap, routing::post};
        use std::sync::{Arc, Mutex};

        let captured = Arc::new(Mutex::new((String::new(), Vec::<u8>::new())));
        let captured_srv = Arc::clone(&captured);

        let app = Router::new().route(
            "/upload/image",
            post(move |headers: HeaderMap, body: Bytes| {
                let captured = Arc::clone(&captured_srv);
                async move {
                    let ct = headers
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    *captured.lock().unwrap() = (ct, body.to_vec());
                    axum::Json(json!({
                        "name": "uploaded_photo (1).png",
                        "subfolder": "",
                        "type": "input"
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("sample.png");
        let payload = b"\x89PNG\r\n\x1a\nfake-png-bytes";
        std::fs::write(&img_path, payload).unwrap();

        let client = Client::new();
        let base = Url::parse(&format!("http://{addr}/")).unwrap();
        let uploaded = upload_image(&client, &base, &img_path, 30).await.unwrap();
        assert_eq!(uploaded, "uploaded_photo (1).png");

        let (ct, body) = captured.lock().unwrap().clone();
        assert!(
            ct.starts_with("multipart/form-data; boundary="),
            "unexpected content-type: {ct}"
        );
        let body_str = String::from_utf8_lossy(&body);
        assert!(body_str.contains("name=\"image\""), "body: {body_str}");
        assert!(
            body_str.contains("filename=\"sample.png\""),
            "body: {body_str}"
        );
        assert!(
            body_str.contains("Content-Type: image/png"),
            "body: {body_str}"
        );
        assert!(
            body.windows(payload.len()).any(|w| w == payload),
            "uploaded payload bytes missing from multipart body"
        );

        server.abort();
    }

    // ── txt2img / img2img action tests ─────────────────────────────────────

    fn resolved_txt2img(prompt: &str) -> ResolvedTxt2Img {
        ResolvedTxt2Img {
            unet_name: KREA2_DEFAULT_UNET.to_string(),
            clip_name: KREA2_DEFAULT_CLIP.to_string(),
            clip_type: "krea2".to_string(),
            vae_name: KREA2_DEFAULT_VAE.to_string(),
            prompt: prompt.into(),
            negative_prompt: String::new(),
            negative_mode: "zero_out".to_string(),
            loras: Vec::new(),
            input_image: None,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            seed: 594361197674106,
            steps: KREA2_DEFAULT_STEPS,
            cfg: KREA2_DEFAULT_CFG,
            sampler_name: KREA2_DEFAULT_SAMPLER.into(),
            scheduler: KREA2_DEFAULT_SCHEDULER.into(),
            denoise: KREA2_DEFAULT_DENOISE,
            filename_prefix: KREA2_DEFAULT_FILENAME_PREFIX.into(),
        }
    }

    #[test]
    fn build_txt2img_graph_default_uses_raw_prompt_without_lora() {
        let p = resolved_txt2img("a martini glass with ink doodles");
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // No LoRA → exactly 9 nodes (loaders + text/zero/latent/sampler/decode/save).
        assert_eq!(obj.len(), 9);

        assert_eq!(obj["1"]["class_type"], "UNETLoader");
        assert_eq!(obj["1"]["inputs"]["unet_name"], KREA2_DEFAULT_UNET);
        assert_eq!(obj["2"]["class_type"], "CLIPLoader");
        assert_eq!(obj["2"]["inputs"]["clip_name"], KREA2_DEFAULT_CLIP);
        assert_eq!(obj["2"]["inputs"]["type"], "krea2");
        assert_eq!(obj["3"]["class_type"], "VAELoader");
        assert_eq!(obj["3"]["inputs"]["vae_name"], KREA2_DEFAULT_VAE);

        // No LoRA node anywhere in the graph.
        for node in obj.values() {
            assert_ne!(node["class_type"], "LoraLoaderModelOnly");
        }

        // CLIPTextEncode consumes the raw prompt directly; ConditioningZeroOut is negative.
        assert_eq!(obj["4"]["class_type"], "CLIPTextEncode");
        assert_eq!(
            obj["4"]["inputs"]["text"],
            "a martini glass with ink doodles"
        );
        assert_eq!(obj["4"]["inputs"]["clip"], json!(["2", 0]));
        assert_eq!(obj["5"]["class_type"], "ConditioningZeroOut");
        assert_eq!(obj["5"]["inputs"]["conditioning"], json!(["4", 0]));

        // KSampler reads UNET directly when LoRA is disabled.
        let ks = &obj["7"]["inputs"];
        assert_eq!(ks["model"], json!(["1", 0]));
        assert_eq!(ks["positive"], json!(["4", 0]));
        assert_eq!(ks["negative"], json!(["5", 0]));
        assert_eq!(ks["latent_image"], json!(["6", 0]));
        assert_eq!(ks["steps"], 8);
        assert_eq!(ks["cfg"], 1.0);
        assert_eq!(ks["sampler_name"], "euler");
        assert_eq!(ks["scheduler"], "simple");

        assert_eq!(obj["9"]["class_type"], "SaveImage");
        assert_eq!(obj["9"]["inputs"]["filename_prefix"], "Krea2_turbo");
    }

    #[test]
    fn build_txt2img_graph_with_lora_appends_trigger_to_prompt() {
        let mut p = resolved_txt2img("a forest cabin");
        p.loras = vec![ResolvedLora {
            name: KREA2_DEFAULT_LORA.to_string(),
            strength: 0.75,
            trigger: KREA2_DEFAULT_LORA_TRIGGER.to_string(),
        }];

        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // One LoRA → 10 nodes; the LoRA sits at id "4" between UNET and CLIPTextEncode.
        assert_eq!(obj.len(), 10);
        assert_eq!(obj["4"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(obj["4"]["inputs"]["lora_name"], KREA2_DEFAULT_LORA);
        assert_eq!(obj["4"]["inputs"]["strength_model"], 0.75);
        assert_eq!(obj["4"]["inputs"]["model"], json!(["1", 0]));

        // KSampler (id "8") reads the LoRA output.
        assert_eq!(obj["8"]["inputs"]["model"], json!(["4", 0]));

        // Trigger phrase is appended to the raw prompt (CLIPTextEncode at id "5").
        assert_eq!(
            obj["5"]["inputs"]["text"],
            "a forest cabin, muted minimalist sketch style"
        );
    }

    #[test]
    fn build_txt2img_graph_chains_multiple_loras_in_order() {
        let mut p = resolved_txt2img("a woman with green eyes");
        p.loras = vec![
            ResolvedLora {
                name: "krea2/Krea2_jackOpose9.safetensors".to_string(),
                strength: 0.76,
                trigger: String::new(),
            },
            ResolvedLora {
                name: "krea2/characters/char_meriel.safetensors".to_string(),
                strength: 1.0,
                trigger: "char_meriel".to_string(),
            },
        ];

        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // Two LoRAs → 11 nodes; ids "4" and "5" are the chained LoRA loaders.
        assert_eq!(obj.len(), 11);
        assert_eq!(obj["4"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(
            obj["4"]["inputs"]["lora_name"],
            "krea2/Krea2_jackOpose9.safetensors"
        );
        assert_eq!(obj["4"]["inputs"]["strength_model"], 0.76);
        // First LoRA feeds off the UNET.
        assert_eq!(obj["4"]["inputs"]["model"], json!(["1", 0]));

        assert_eq!(obj["5"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(
            obj["5"]["inputs"]["lora_name"],
            "krea2/characters/char_meriel.safetensors"
        );
        assert_eq!(obj["5"]["inputs"]["strength_model"], 1.0);
        // Second LoRA chains off the first.
        assert_eq!(obj["5"]["inputs"]["model"], json!(["4", 0]));

        // KSampler (id "9") reads the final LoRA output.
        assert_eq!(obj["9"]["inputs"]["model"], json!(["5", 0]));

        // Only the non-empty trigger is appended to the prompt (CLIPTextEncode at id "6").
        assert_eq!(
            obj["6"]["inputs"]["text"],
            "a woman with green eyes, char_meriel"
        );
    }

    #[test]
    fn resolve_txt2img_params_applies_defaults_and_lora_rules() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Txt2Img);
        let p = resolve_txt2img_params(&args).unwrap();
        assert_eq!(p.unet_name, KREA2_DEFAULT_UNET);
        assert_eq!(p.clip_name, KREA2_DEFAULT_CLIP);
        assert_eq!(p.vae_name, KREA2_DEFAULT_VAE);
        assert!(p.loras.is_empty());
        assert_eq!(p.steps, 8);
        assert_eq!(p.cfg, 1.0);
        assert_eq!(p.sampler_name, "euler");
        assert_eq!(p.scheduler, "simple");
        assert_eq!(p.filename_prefix, "Krea2_turbo");

        // `lora: true` uses default LoRA + default trigger.
        let lora_default: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley",
            "lora": true
        }))
        .unwrap();
        let p_def = resolve_txt2img_params(&lora_default).unwrap();
        assert_eq!(p_def.loras.len(), 1);
        assert_eq!(p_def.loras[0].name, KREA2_DEFAULT_LORA);
        assert_eq!(p_def.loras[0].trigger, KREA2_DEFAULT_LORA_TRIGGER);
        assert_eq!(p_def.loras[0].strength, 0.8);

        // Passing a custom `lora_name` auto-enables LoRA without default trigger pollution.
        let lora_custom: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley",
            "lora_name": "custom/my_style.safetensors",
            "lora_strength": 0.6
        }))
        .unwrap();
        let p_custom = resolve_txt2img_params(&lora_custom).unwrap();
        assert_eq!(p_custom.loras.len(), 1);
        assert_eq!(p_custom.loras[0].name, "custom/my_style.safetensors");
        assert_eq!(p_custom.loras[0].strength, 0.6);
        assert_eq!(p_custom.loras[0].trigger, "");

        // `lora: false` explicitly disables even when `lora_name` is set.
        let lora_off: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a quiet alley",
            "lora": false,
            "lora_name": "custom/my_style.safetensors"
        }))
        .unwrap();
        assert!(resolve_txt2img_params(&lora_off).unwrap().loras.is_empty());
    }

    #[test]
    fn resolve_txt2img_params_multi_lora_array_takes_precedence() {
        // The `loras` array wins over the single-LoRA fields when non-empty.
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a woman with green eyes",
            "lora_name": "should_be_ignored.safetensors",
            "loras": [
                { "name": "krea2/Krea2_jackOpose9.safetensors", "strength": 0.76 },
                { "name": "krea2/characters/char_meriel.safetensors", "strength": 1.0, "trigger": "char_meriel" }
            ]
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        assert_eq!(p.loras.len(), 2);
        assert_eq!(p.loras[0].name, "krea2/Krea2_jackOpose9.safetensors");
        assert_eq!(p.loras[0].strength, 0.76);
        assert_eq!(p.loras[0].trigger, "");
        assert_eq!(p.loras[1].name, "krea2/characters/char_meriel.safetensors");
        assert_eq!(p.loras[1].strength, 1.0);
        assert_eq!(p.loras[1].trigger, "char_meriel");

        // Omitted strength falls back to the default.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a woman with green eyes",
            "loras": [ { "name": "krea2/characters/char_meriel.safetensors" } ]
        }))
        .unwrap();
        let p2 = resolve_txt2img_params(&args2).unwrap();
        assert_eq!(p2.loras.len(), 1);
        assert_eq!(p2.loras[0].strength, KREA2_DEFAULT_LORA_STRENGTH);

        // Blank names are filtered out.
        let args3: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a woman with green eyes",
            "loras": [ { "name": "   " }, { "name": "real.safetensors" } ]
        }))
        .unwrap();
        let p3 = resolve_txt2img_params(&args3).unwrap();
        assert_eq!(p3.loras.len(), 1);
        assert_eq!(p3.loras[0].name, "real.safetensors");
    }

    #[test]
    fn resolve_txt2img_params_requires_prompt() {
        let args: ImageGenArgs = serde_json::from_value(json!({ "action": "txt2img" })).unwrap();
        let err = resolve_txt2img_params(&args).unwrap_err().to_string();
        assert!(err.contains("prompt"), "unexpected: {err}");
    }

    #[test]
    fn resolve_txt2img_params_supports_clip_type_and_negative_mode() {
        // Defaults to clip_type="krea2" and negative_mode="zero_out".
        let defaults: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a lantern"
        }))
        .unwrap();
        let p_def = resolve_txt2img_params(&defaults).unwrap();
        assert_eq!(p_def.clip_type, "krea2");
        assert_eq!(p_def.negative_mode, "zero_out");
        assert_eq!(p_def.negative_prompt, "");

        // Explicit overrides are trimmed and normalized.
        let custom: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a lantern",
            "clip_type": "  sdxl  ",
            "negative_mode": "  ENCODE  ",
            "negative_prompt": "  blurry, watermark  "
        }))
        .unwrap();
        let p_custom = resolve_txt2img_params(&custom).unwrap();
        assert_eq!(p_custom.clip_type, "sdxl");
        assert_eq!(p_custom.negative_mode, "encode");
        assert_eq!(p_custom.negative_prompt, "blurry, watermark");

        // Invalid negative_mode fails loudly with an actionable error.
        let bad: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a lantern",
            "negative_mode": "drop"
        }))
        .unwrap();
        let err = resolve_txt2img_params(&bad).unwrap_err().to_string();
        assert!(err.contains("negative_mode"), "unexpected: {err}");
        assert!(err.contains("zero_out"), "unexpected: {err}");
        assert!(err.contains("encode"), "unexpected: {err}");
    }

    #[test]
    fn build_txt2img_graph_supports_clip_type_and_negative_encode() {
        let mut p = resolved_txt2img("a studio portrait");
        p.clip_type = "sdxl".to_string();
        p.negative_mode = "encode".to_string();
        p.negative_prompt = "blurry, extra fingers".to_string();
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        assert_eq!(obj["2"]["class_type"], "CLIPLoader");
        assert_eq!(obj["2"]["inputs"]["type"], "sdxl");

        // Negative node (id "5") is a second CLIPTextEncode wired to the CLIP loader.
        assert_eq!(obj["5"]["class_type"], "CLIPTextEncode");
        assert_eq!(obj["5"]["inputs"]["text"], "blurry, extra fingers");
        assert_eq!(obj["5"]["inputs"]["clip"], json!(["2", 0]));

        // KSampler (id "7") uses node "5" as its negative conditioning.
        assert_eq!(obj["7"]["class_type"], "KSampler");
        assert_eq!(obj["7"]["inputs"]["negative"], json!(["5", 0]));

        // No ConditioningZeroOut node when negative_mode == "encode".
        for node in obj.values() {
            assert_ne!(node["class_type"], "ConditioningZeroOut");
        }
    }

    #[test]
    fn build_txt2img_graph_zero_out_ignores_negative_prompt() {
        let mut p = resolved_txt2img("a studio portrait");
        p.negative_mode = "zero_out".to_string();
        p.negative_prompt = "should be ignored".to_string();
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        assert_eq!(obj["5"]["class_type"], "ConditioningZeroOut");
        assert_eq!(obj["5"]["inputs"]["conditioning"], json!(["4", 0]));
        assert_eq!(obj["7"]["inputs"]["negative"], json!(["5", 0]));
    }

    #[test]
    fn format_txt2img_result_shows_negative_prompt_only_in_encode_mode() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let img = SavedImage {
            filename: "out.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/out.png")),
            download_error: None,
        };

        let mut p_zero = resolved_txt2img("a lantern");
        p_zero.negative_mode = "zero_out".to_string();
        p_zero.negative_prompt = "ignored".to_string();
        let out_zero = format_txt2img_result(&base, &p_zero, std::slice::from_ref(&img));
        assert!(!out_zero.contains("  negative:"), "unexpected: {out_zero}");

        let mut p_enc = resolved_txt2img("a lantern");
        p_enc.negative_mode = "encode".to_string();
        p_enc.negative_prompt = "blurry, lowres".to_string();
        let out_enc = format_txt2img_result(&base, &p_enc, &[img]);
        assert!(
            out_enc.contains("  negative: blurry, lowres"),
            "unexpected: {out_enc}"
        );
    }

    #[test]
    fn tool_meta_advertises_txt2img_and_img2img_actions() {
        assert!(Tool::SUBACTIONS.contains(&"txt2img"));
        assert!(Tool::SUBACTIONS.contains(&"img2img"));
        assert!(!Tool::SUBACTIONS.contains(&"krea2"));
        assert!(!Tool::SUBACTIONS.contains(&"krea2_img2img"));

        assert!(Tool::DESCRIPTION.contains("`txt2img`"));
        assert!(Tool::DESCRIPTION.contains("`img2img`"));
        assert!(Tool::DESCRIPTION.contains("clip_type"));
        assert!(Tool::DESCRIPTION.contains("negative_mode"));
        assert!(!Tool::DESCRIPTION.contains("`krea2`"));
        assert!(!Tool::DESCRIPTION.contains("krea2_img2img"));

        assert!(Tool::PARAM_HINT.contains("txt2img"));
        assert!(Tool::PARAM_HINT.contains("img2img"));
        assert!(!Tool::PARAM_HINT.contains("krea2"));
        assert!(!Tool::PARAM_HINT.contains("krea2_img2img"));

        assert!(Tool::SHORT_SUMMARY.contains("txt2img"));
        assert!(Tool::SHORT_SUMMARY.contains("img2img"));
        assert!(!Tool::SHORT_SUMMARY.contains("krea2"));
    }

    // ── image-to-image (img2img) tests ───────────────────────────────────────

    #[test]
    fn build_txt2img_graph_img2img_uses_loadimage_and_vaeencode() {
        let mut p = resolved_txt2img("a woman with green eyes");
        p.input_image = Some("input.png".to_string());
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // No LoRA → 10 nodes (loaders + text/zero + LoadImage/VAEEncode + sampler/decode/save).
        assert_eq!(obj.len(), 10);

        // LoadImage references the uploaded filename.
        assert_eq!(obj["6"]["class_type"], "LoadImage");
        assert_eq!(obj["6"]["inputs"]["image"], "input.png");

        // VAEEncode feeds off LoadImage and the VAE loader.
        assert_eq!(obj["7"]["class_type"], "VAEEncode");
        assert_eq!(obj["7"]["inputs"]["pixels"], json!(["6", 0]));
        assert_eq!(obj["7"]["inputs"]["vae"], json!(["3", 0]));

        // KSampler reads the encoded latent (not an EmptyLatentImage).
        assert_eq!(obj["8"]["class_type"], "KSampler");
        assert_eq!(obj["8"]["inputs"]["latent_image"], json!(["7", 0]));

        // No EmptyLatentImage anywhere in the img2img graph.
        for node in obj.values() {
            assert_ne!(node["class_type"], "EmptyLatentImage");
        }
    }

    #[test]
    fn build_txt2img_graph_img2img_with_lora_still_chains_lora() {
        let mut p = resolved_txt2img("a woman with green eyes");
        p.input_image = Some("input.png".to_string());
        p.loras = vec![ResolvedLora {
            name: "krea2/characters/char_meriel.safetensors".to_string(),
            strength: 1.0,
            trigger: "char_meriel".to_string(),
        }];
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // One LoRA → 11 nodes; the LoRA sits at id "4" between UNET and CLIPTextEncode.
        assert_eq!(obj.len(), 11);
        assert_eq!(obj["4"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(obj["4"]["inputs"]["model"], json!(["1", 0]));

        // KSampler (id "9") reads the LoRA output and the encoded latent.
        assert_eq!(obj["9"]["inputs"]["model"], json!(["4", 0]));
        assert_eq!(obj["9"]["inputs"]["latent_image"], json!(["8", 0]));

        // Trigger phrase is appended to the prompt (CLIPTextEncode at id "5").
        assert_eq!(
            obj["5"]["inputs"]["text"],
            "a woman with green eyes, char_meriel"
        );
    }

    #[test]
    fn resolve_img2img_params_defaults_denoise_below_one() {
        // Omitted denoise → img2img default 0.75 (not the t2i 1.0).
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "img2img",
            "prompt": "a woman with green eyes"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Img2Img);
        let p = resolve_img2img_params(&args).unwrap();
        assert_eq!(p.denoise, KREA2_IMG2IMG_DEFAULT_DENOISE);
        assert!(
            p.input_image.is_none(),
            "input image is resolved at runtime"
        );
        // Other txt2img defaults still apply.
        assert_eq!(p.steps, KREA2_DEFAULT_STEPS);
        assert_eq!(p.unet_name, KREA2_DEFAULT_UNET);

        // Explicit denoise is honored (e.g. a more aggressive 0.4).
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "img2img",
            "prompt": "a woman with green eyes",
            "denoise": 0.4
        }))
        .unwrap();
        assert_eq!(resolve_img2img_params(&args2).unwrap().denoise, 0.4);
    }

    #[test]
    fn img2img_action_deserializes_correctly() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "img2img",
            "prompt": "make her smile",
            "image": "my_photo.png"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Img2Img);
        assert_eq!(args.image, "my_photo.png");
    }

    #[test]
    fn header_label_and_positional_keys_support_img2img() {
        let mut empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("img2img", &empty), &["action"]);
        empty.insert("action".into(), json!("img2img"));
        assert_eq!(
            Tool::positional_keys("make her smile", &empty),
            &["prompt", "image"]
        );

        assert_eq!(
            Tool::header_label(&json!({ "action": "img2img" })).as_deref(),
            Some("img2img")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "img2img", "prompt": "make her smile" }))
                .as_deref(),
            Some("img2img [make her smile]")
        );
    }

    #[tokio::test]
    async fn run_img2img_fails_fast_when_no_attachment() {
        use crate::config::Config;
        let cfg = Config::default();
        let ctx = ToolContext {
            root: std::env::temp_dir(),
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 0,
        };

        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "img2img",
            "prompt": "make her smile"
        }))
        .unwrap();

        let result = run_img2img(&args, &ctx).await;
        assert!(
            result.is_err(),
            "expected an error when no attachment is available"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("No attached image found"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn format_txt2img_result_includes_details_and_lora_when_enabled() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_txt2img("a quiet alley");
        p.loras = vec![ResolvedLora {
            name: KREA2_DEFAULT_LORA.to_string(),
            strength: 0.8,
            trigger: KREA2_DEFAULT_LORA_TRIGGER.to_string(),
        }];
        let img = SavedImage {
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/Krea2_turbo_00001_.png")),
            download_error: None,
        };
        let out = format_txt2img_result(&base, &p, &[img]);
        assert!(out.contains("Generated"), "unexpected: {out}");
        assert!(out.contains(KREA2_DEFAULT_LORA), "unexpected: {out}");
        assert!(
            out.contains(KREA2_DEFAULT_LORA_TRIGGER),
            "unexpected: {out}"
        );
        assert!(
            out.contains("/tmp/Krea2_turbo_00001_.png"),
            "unexpected: {out}"
        );
    }

    #[test]
    fn format_txt2img_result_lists_multiple_loras() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_txt2img("a woman with green eyes");
        p.loras = vec![
            ResolvedLora {
                name: "krea2/Krea2_jackOpose9.safetensors".to_string(),
                strength: 0.76,
                trigger: String::new(),
            },
            ResolvedLora {
                name: "krea2/characters/char_meriel.safetensors".to_string(),
                strength: 1.0,
                trigger: "char_meriel".to_string(),
            },
        ];
        let img = SavedImage {
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/Krea2_turbo_00001_.png")),
            download_error: None,
        };
        let out = format_txt2img_result(&base, &p, &[img]);
        assert!(out.contains("loras (2):"), "unexpected: {out}");
        assert!(
            out.contains("krea2/Krea2_jackOpose9.safetensors (strength=0.76)"),
            "unexpected: {out}"
        );
        assert!(
            out.contains(
                "krea2/characters/char_meriel.safetensors (strength=1, trigger=char_meriel)"
            ),
            "unexpected: {out}"
        );
    }

    #[test]
    fn header_label_and_positional_keys_support_txt2img() {
        let mut empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("txt2img", &empty), &["action"]);
        empty.insert("action".into(), json!("txt2img"));
        assert_eq!(Tool::positional_keys("a cabin", &empty), &["prompt"]);

        assert_eq!(
            Tool::header_label(&json!({ "action": "txt2img" })).as_deref(),
            Some("txt2img")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "txt2img", "prompt": "a quiet alley" }))
                .as_deref(),
            Some("txt2img [a quiet alley]")
        );
    }

    fn test_krea2_ctx(
        session_id: Option<&str>,
        bg_tasks: Option<crate::engine::BackgroundTaskSpawner>,
    ) -> ToolContext {
        let mut cfg = crate::config::Config::default();
        cfg.app.http_allow_private = true;
        ToolContext {
            root: std::env::temp_dir(),
            active_skill: None,
            session_id: session_id.map(String::from),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks,
            max_output_size: 4096,
        }
    }

    #[tokio::test]
    async fn run_txt2img_async_submits_immediately_and_delivers_image_in_background() {
        use crate::engine::{BackgroundTaskEvent, BackgroundTaskSpawner};
        use axum::{
            Router,
            routing::{get, post},
        };
        use tokio::sync::watch;

        let unique_png = format!("archon_krea2_async_test_{}.png", std::process::id());
        let png_for_hist = unique_png.clone();
        let (release_tx, release_rx) = watch::channel(false);

        let app = Router::new()
            .route(
                "/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "krea2-prompt-1" })) }),
            )
            .route(
                "/history/krea2-prompt-1",
                get(move || {
                    let mut rx = release_rx.clone();
                    let fname = png_for_hist.clone();
                    async move {
                        let _ = rx.wait_for(|&ready| ready).await;
                        axum::Json(json!({
                            "krea2-prompt-1": {
                                "outputs": {
                                    "9": {
                                        "images": [
                                            { "filename": fname, "subfolder": "", "type": "output" }
                                        ]
                                    }
                                }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/view",
                get(|| async { b"\x89PNG\r\n\x1a\nmock-krea2-bytes".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let (spawner, mut bg_rx) = BackgroundTaskSpawner::new();
        let mut ctx = test_krea2_ctx(Some("sess-krea2"), Some(spawner.clone()));
        ctx.config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a neon fox in rain",
            "seed": 42,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        // Must return immediately while /history is still blocked on `release_tx`.
        let ack = run_txt2img(&args, &ctx).await.unwrap();
        assert!(ack.contains("Queued"), "unexpected: {ack}");
        assert!(ack.contains("bg-1"), "unexpected: {ack}");
        assert!(ack.contains("krea2-prompt-1"), "unexpected: {ack}");
        assert!(ack.contains("seed: 42"), "unexpected: {ack}");
        assert_eq!(spawner.active_count(), 1);

        // Unblock ComfyUI history polling and wait for the background completion.
        let _ = release_tx.send(true);
        let mut finished = None;
        while let Some(ev) = bg_rx.recv().await {
            if let BackgroundTaskEvent::Finished { .. } = ev {
                finished = Some(ev);
                break;
            }
        }
        let expected_path = out_dir.path().join(&unique_png);
        match finished.expect("expected Finished event") {
            BackgroundTaskEvent::Finished {
                id,
                session_id,
                tool_name,
                label,
                output,
                include_in_context,
            } => {
                assert_eq!(id, "bg-1");
                assert_eq!(session_id, "sess-krea2");
                assert_eq!(tool_name, "image_gen:txt2img");
                assert_eq!(label, "txt2img [a neon fox in rain]");
                assert!(include_in_context);
                let body = output.expect("expected Ok output");
                assert!(body.contains("Generated 1 image(s)"), "{body}");
                assert!(
                    body.contains(&expected_path.display().to_string()),
                    "expected saved path in output: {body}"
                );
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(expected_path.exists(), "expected downloaded PNG on disk");
        let _ = std::fs::remove_file(&expected_path);
        server.abort();
    }

    #[tokio::test]
    async fn run_txt2img_runs_synchronously_when_wait_true_or_spawner_absent() {
        use crate::engine::BackgroundTaskSpawner;
        use axum::{
            Router,
            routing::{get, post},
        };

        let unique_png = format!("archon_krea2_sync_test_{}.png", std::process::id());
        let png_for_hist = unique_png.clone();

        let app = Router::new()
            .route(
                "/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "krea2-sync-1" })) }),
            )
            .route(
                "/history/krea2-sync-1",
                get(move || {
                    let fname = png_for_hist.clone();
                    async move {
                        axum::Json(json!({
                            "krea2-sync-1": {
                                "outputs": {
                                    "9": {
                                        "images": [
                                            { "filename": fname, "subfolder": "", "type": "output" }
                                        ]
                                    }
                                }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/view",
                get(|| async { b"\x89PNG\r\n\x1a\nmock-sync-bytes".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let expected_path = out_dir.path().join(&unique_png);

        // 1. Headless / no spawner → synchronous fallback.
        let mut ctx_no_bg = test_krea2_ctx(Some("sess-sync"), None);
        ctx_no_bg.config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        let args_default: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a mossy stone",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out1 = run_txt2img(&args_default, &ctx_no_bg).await.unwrap();
        assert!(out1.contains("Generated 1 image(s)"), "{out1}");
        assert!(expected_path.exists());
        let _ = std::fs::remove_file(&expected_path);

        // 2. Spawner present, but `wait: true` → synchronous, spawns 0 bg tasks.
        let (spawner, mut bg_rx) = BackgroundTaskSpawner::new();
        let mut ctx_with_bg = test_krea2_ctx(Some("sess-sync"), Some(spawner.clone()));
        ctx_with_bg.config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        let args_wait: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "a mossy stone",
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out2 = run_txt2img(&args_wait, &ctx_with_bg).await.unwrap();
        assert!(out2.contains("Generated 1 image(s)"), "{out2}");
        assert_eq!(spawner.active_count(), 0);
        assert!(bg_rx.try_recv().is_err());

        let _ = std::fs::remove_file(&expected_path);
        server.abort();
    }

    #[tokio::test]
    async fn run_txt2img_async_fails_fast_on_prompt_error_and_surfaces_bg_execution_error() {
        use crate::engine::{BackgroundTaskEvent, BackgroundTaskSpawner};
        use axum::{
            Router,
            http::StatusCode,
            routing::{get, post},
        };

        // 1. Synchronous submission failure returns Err immediately with 0 bg tasks.
        let err_app = Router::new().route(
            "/prompt",
            post(|| async { (StatusCode::BAD_REQUEST, "invalid node graph") }),
        );
        let listener1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr1 = listener1.local_addr().unwrap();
        let server1 = tokio::spawn(async move {
            let _ = axum::serve(listener1, err_app).await;
        });

        let (spawner1, mut bg_rx1) = BackgroundTaskSpawner::new();
        let ctx1 = test_krea2_ctx(Some("sess-err"), Some(spawner1.clone()));
        let args1: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "broken",
            "server_url": format!("http://{addr1}")
        }))
        .unwrap();
        let err = run_txt2img(&args1, &ctx1).await.unwrap_err().to_string();
        assert!(err.contains("HTTP 400"), "{err}");
        assert_eq!(spawner1.active_count(), 0);
        assert!(bg_rx1.try_recv().is_err());
        server1.abort();

        // 2. ComfyUI execution error during background poll surfaces via Finished(Err).
        let bg_err_app = Router::new()
            .route(
                "/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "krea2-fail-1" })) }),
            )
            .route(
                "/history/krea2-fail-1",
                get(|| async {
                    axum::Json(json!({
                        "krea2-fail-1": {
                            "status": {
                                "status_str": "error",
                                "messages": [
                                    ["execution_error", {
                                        "exception_message": "Model not found: krea2_turbo"
                                    }]
                                ]
                            }
                        }
                    }))
                }),
            );
        let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let server2 = tokio::spawn(async move {
            let _ = axum::serve(listener2, bg_err_app).await;
        });

        let (spawner2, mut bg_rx2) = BackgroundTaskSpawner::new();
        let ctx2 = test_krea2_ctx(Some("sess-err"), Some(spawner2));
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "missing model",
            "server_url": format!("http://{addr2}")
        }))
        .unwrap();
        let ack = run_txt2img(&args2, &ctx2).await.unwrap();
        assert!(ack.contains("Queued"), "{ack}");

        let mut finished_err = None;
        while let Some(ev) = bg_rx2.recv().await {
            if let BackgroundTaskEvent::Finished { output, .. } = ev {
                finished_err = Some(output.unwrap_err());
                break;
            }
        }
        let msg = finished_err.expect("expected Finished(Err)");
        assert!(msg.contains("Model not found: krea2_turbo"), "{msg}");
        server2.abort();
    }

    #[tokio::test]
    async fn cancel_comfy_prompt_deletes_queue_and_only_interrupts_if_running() {
        use axum::{Router, extract::Json, routing::post};
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let deleted_ids = Arc::new(Mutex::new(Vec::<String>::new()));
        let interrupts = Arc::new(AtomicUsize::new(0));
        let running_id = Arc::new(Mutex::new(String::from("other-prompt")));

        let deleted_srv = Arc::clone(&deleted_ids);
        let running_srv = Arc::clone(&running_id);
        let interrupts_srv = Arc::clone(&interrupts);

        let app = Router::new()
            .route(
                "/queue",
                post(move |Json(body): Json<Value>| {
                    let deleted = Arc::clone(&deleted_srv);
                    async move {
                        if let Some(arr) = body.get("delete").and_then(Value::as_array) {
                            let mut guard = deleted.lock().unwrap();
                            for v in arr {
                                if let Some(s) = v.as_str() {
                                    guard.push(s.to_string());
                                }
                            }
                        }
                        axum::http::StatusCode::OK
                    }
                })
                .get(move || {
                    let running = Arc::clone(&running_srv);
                    async move {
                        let cur = running.lock().unwrap().clone();
                        axum::Json(json!({
                            "queue_running": [[0, cur, {}, {}, []]],
                            "queue_pending": []
                        }))
                    }
                }),
            )
            .route(
                "/interrupt",
                post(move || {
                    let interrupts = Arc::clone(&interrupts_srv);
                    async move {
                        interrupts.fetch_add(1, Ordering::SeqCst);
                        axum::http::StatusCode::OK
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = Client::new();
        let base = Url::parse(&format!("http://{addr}/")).unwrap();

        // 1. Prompt is NOT currently running → /queue delete called, /interrupt NOT called.
        cancel_comfy_prompt(client.clone(), base.clone(), "p-queued".into()).await;
        assert_eq!(*deleted_ids.lock().unwrap(), vec!["p-queued".to_string()]);
        assert_eq!(interrupts.load(Ordering::SeqCst), 0);

        // 2. Prompt IS currently running → both /queue delete AND /interrupt are called.
        *running_id.lock().unwrap() = "p-running".to_string();
        cancel_comfy_prompt(client, base, "p-running".into()).await;
        assert_eq!(
            *deleted_ids.lock().unwrap(),
            vec!["p-queued".to_string(), "p-running".to_string()]
        );
        assert_eq!(interrupts.load(Ordering::SeqCst), 1);

        server.abort();
    }

    #[tokio::test]
    async fn run_edit_async_with_status_and_cancel_triggers_comfy_cancel_hook() {
        use crate::engine::BackgroundTaskSpawner;
        use axum::{
            Router,
            routing::{get, post},
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let interrupt_hits = Arc::new(AtomicUsize::new(0));
        let interrupt_srv = Arc::clone(&interrupt_hits);

        let app = Router::new()
            .route(
                "/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "edit-prompt-1" })) }),
            )
            .route(
                "/history/edit-prompt-1",
                get(|| async {
                    // Stay pending so the edit stays active until cancelled.
                    std::future::pending::<axum::Json<Value>>().await
                }),
            )
            .route(
                "/queue",
                post(|| async { axum::http::StatusCode::OK }).get(|| async {
                    axum::Json(json!({
                        "queue_running": [[0, "edit-prompt-1", {}, {}, []]],
                        "queue_pending": []
                    }))
                }),
            )
            .route(
                "/interrupt",
                post(move || {
                    let hits = Arc::clone(&interrupt_srv);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        axum::http::StatusCode::OK
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (spawner, _bg_rx) = BackgroundTaskSpawner::new();
        let ctx = test_krea2_ctx(Some("sess-edit"), Some(spawner.clone()));
        let edit_args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make the sky purple",
            "image": "existing.png",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let ack = run_edit(&edit_args, &ctx).await.unwrap();
        assert!(ack.contains("Queued Qwen Image 2.1 edit"), "{ack}");
        assert!(ack.contains("bg-1"), "{ack}");
        assert!(ack.contains("edit-prompt-1"), "{ack}");
        assert_eq!(spawner.active_count(), 1);

        // `status` lists the active edit job.
        let status_args: ImageGenArgs = serde_json::from_value(json!({
            "action": "status"
        }))
        .unwrap();
        let status_out = run_status(&status_args, &ctx).unwrap();
        assert!(status_out.contains("bg-1"), "{status_out}");
        assert!(status_out.contains("image_gen:edit"), "{status_out}");

        // `cancel` with no `job_id` auto-selects the single active image_gen job
        // and triggers ComfyUI cancellation.
        let cancel_args: ImageGenArgs = serde_json::from_value(json!({
            "action": "cancel"
        }))
        .unwrap();
        let cancel_out = run_cancel(&cancel_args, &ctx).unwrap();
        assert!(
            cancel_out.contains("Cancelled image_gen background job bg-1"),
            "{cancel_out}"
        );
        assert_eq!(spawner.active_count(), 0);

        for _ in 0..50 {
            if interrupt_hits.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            interrupt_hits.load(Ordering::SeqCst),
            1,
            "expected ComfyUI /interrupt to be called when cancelling running edit"
        );

        server.abort();
    }

    #[tokio::test]
    async fn run_cancel_handles_multiple_jobs_and_preserves_other_tools() {
        use crate::engine::BackgroundTaskSpawner;

        let (spawner, _bg_rx) = BackgroundTaskSpawner::new();
        let ctx = test_krea2_ctx(Some("sess-multi"), Some(spawner.clone()));

        let spawn_pending = |tool_name: &str, label: &str| {
            spawner.spawn(
                BackgroundTaskSpec {
                    session_id: "sess-multi".into(),
                    tool_name: tool_name.into(),
                    label: label.into(),
                    include_in_context: true,
                },
                |_p| async move { std::future::pending::<anyhow::Result<String>>().await },
            )
        };
        let _img1 = spawn_pending("image_gen:txt2img", "txt2img [one]");
        let _img2 = spawn_pending("image_gen:edit", "edit [two]");
        let other = spawn_pending("other_tool:work", "work");

        // Omitting job_id with >1 active image_gen jobs returns an error listing them.
        let ambiguous: ImageGenArgs =
            serde_json::from_value(json!({ "action": "cancel" })).unwrap();
        let err = run_cancel(&ambiguous, &ctx).unwrap_err().to_string();
        assert!(err.contains("Multiple image_gen jobs"), "{err}");
        assert_eq!(spawner.active_count(), 3);

        // `job_id: "all"` cancels all image_gen jobs while leaving `other_tool` running.
        let all: ImageGenArgs = serde_json::from_value(json!({
            "action": "cancel",
            "job_id": "all"
        }))
        .unwrap();
        let out = run_cancel(&all, &ctx).unwrap();
        assert!(
            out.contains("Cancelled 2 image_gen background job(s)"),
            "{out}"
        );
        assert_eq!(spawner.active_count(), 1);
        let remaining = spawner.snapshot();
        assert_eq!(remaining[0].id, other);

        spawner.abort_all();
    }

    #[tokio::test]
    async fn resolve_input_image_handles_temp_path_bare_name_workspace_session_and_server() {
        use crate::config::Config;
        use crate::tools::SessionToolState;

        let ws = tempfile::tempdir().unwrap();
        let ws_img = ws.path().join("assets").join("hero.png");
        std::fs::create_dir_all(ws_img.parent().unwrap()).unwrap();
        std::fs::write(&ws_img, b"\x89PNG\r\n\x1a\n").unwrap();

        let tmp_name = format!(
            "archon_resolve_test_{}_{}.png",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let tmp_img = std::env::temp_dir().join(&tmp_name);
        std::fs::write(&tmp_img, b"\x89PNG\r\n\x1a\n").unwrap();
        let tmp_txt = std::env::temp_dir().join(format!("{tmp_name}.txt"));
        std::fs::write(&tmp_txt, b"not an image").unwrap();

        let session_id = format!("sess_resolve_{}", std::process::id());
        let ctx = ToolContext {
            root: dunce::canonicalize(ws.path()).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(session_id.clone()),
            session_tools: SessionToolState::default(),
            config: Config::default(),
            attachments: None,
            bg_tasks: None,
        };

        // 1. Absolute path inside temp dir → LocalUpload.
        let got_abs = resolve_input_image(&tmp_img.to_string_lossy(), &ctx)
            .await
            .unwrap();
        assert_eq!(
            got_abs,
            InputImageSource::LocalUpload(dunce::canonicalize(&tmp_img).unwrap())
        );

        // 2. Bare filename matching a downloaded output in temp dir → LocalUpload.
        let got_bare = resolve_input_image(&tmp_name, &ctx).await.unwrap();
        assert_eq!(
            got_bare,
            InputImageSource::LocalUpload(dunce::canonicalize(&tmp_img).unwrap())
        );

        // 3. Workspace-relative image path → LocalUpload.
        let got_ws = resolve_input_image("assets/hero.png", &ctx).await.unwrap();
        assert_eq!(
            got_ws,
            InputImageSource::LocalUpload(dunce::canonicalize(&ws_img).unwrap())
        );

        // 4. Bare filename not found locally → ComfyUI server filename.
        let got_srv = resolve_input_image("already_on_server_001.png", &ctx)
            .await
            .unwrap();
        assert_eq!(
            got_srv,
            InputImageSource::ServerFilename("already_on_server_001.png".into())
        );

        // 5. Explicit local path to non-image file in temp dir → refused.
        let err_txt = resolve_input_image(&tmp_txt.to_string_lossy(), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err_txt.contains("Refusing to upload non-image"),
            "{err_txt}"
        );

        // 6. Explicit local path that does not exist → fails fast.
        let err_missing = resolve_input_image("/tmp/definitely_missing_archon_999.png", &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err_missing.contains("Local image file not found"),
            "{err_missing}"
        );

        // 7. Explicit relative path `./assets/hero.png` resolves against `ctx.root`.
        let got_rel = resolve_input_image("./assets/hero.png", &ctx)
            .await
            .unwrap();
        assert_eq!(
            got_rel,
            InputImageSource::LocalUpload(dunce::canonicalize(&ws_img).unwrap())
        );

        // 8. Existing hidden file under `ctx.root` preserves the readability error
        //    rather than falsely reporting "not found" (even though `ctx.root != CWD`).
        let hidden_img = ws.path().join(".hidden").join("secret.png");
        std::fs::create_dir_all(hidden_img.parent().unwrap()).unwrap();
        std::fs::write(&hidden_img, b"\x89PNG\r\n\x1a\n").unwrap();
        let err_hidden = resolve_input_image("./.hidden/secret.png", &ctx)
            .await
            .unwrap_err();
        let err_hidden_chain = format!("{err_hidden:#}");
        assert!(
            !err_hidden_chain.contains("Local image file not found"),
            "existing hidden file should not report not found: {err_hidden_chain}"
        );
        assert!(
            err_hidden_chain.contains("not readable"),
            "expected preserved readability context: {err_hidden_chain}"
        );

        // 9. Directory under temp dir reports "not a file" rather than "outside ...".
        let tmp_dir = tempfile::tempdir_in(std::env::temp_dir()).unwrap();
        let err_dir = resolve_input_image(&tmp_dir.path().to_string_lossy(), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err_dir.contains("Local image path is not a file"),
            "{err_dir}"
        );

        // 10. Empty image falls back to most recently generated image in this session.
        record_generated_images(
            Some(&session_id),
            &[SavedImage {
                filename: tmp_name.clone(),
                subfolder: String::new(),
                typ: "output".into(),
                local_path: Some(tmp_img.clone()),
                download_error: None,
            }],
        );
        let got_last = resolve_input_image("", &ctx).await.unwrap();
        assert_eq!(got_last, InputImageSource::LocalUpload(tmp_img.clone()));

        let _ = std::fs::remove_file(&tmp_img);
        let _ = std::fs::remove_file(&tmp_txt);
    }

    #[tokio::test]
    async fn run_edit_auto_uploads_bare_filename_from_temp_dir() {
        use crate::config::Config;
        use crate::tools::SessionToolState;
        use axum::{
            Router,
            routing::{get, post},
        };
        use std::sync::{Arc, Mutex};

        let tmp_name = format!(
            "Krea2_turbo_autoupload_{}_{}.png",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let tmp_img = std::env::temp_dir().join(&tmp_name);
        std::fs::write(&tmp_img, b"\x89PNG\r\n\x1a\nfake-png-bytes").unwrap();

        let uploaded_called = Arc::new(Mutex::new(false));
        let submitted_image = Arc::new(Mutex::new(String::new()));
        let up_flag = Arc::clone(&uploaded_called);
        let sub_img = Arc::clone(&submitted_image);

        let app = Router::new()
            .route(
                "/upload/image",
                post(move |body: axum::body::Bytes| {
                    let up_flag = Arc::clone(&up_flag);
                    async move {
                        assert!(
                            !body.is_empty(),
                            "expected multipart upload body to be non-empty"
                        );
                        *up_flag.lock().unwrap() = true;
                        axum::Json(json!({
                            "name": "uploaded_krea2.png",
                            "subfolder": "",
                            "type": "input"
                        }))
                    }
                }),
            )
            .route(
                "/prompt",
                post(move |body: String| {
                    let sub_img = Arc::clone(&sub_img);
                    async move {
                        if let Ok(parsed) = serde_json::from_str::<Value>(&body)
                            && let Some(name) = parsed["prompt"]["4"]["inputs"]["image"].as_str()
                        {
                            *sub_img.lock().unwrap() = name.to_string();
                        }
                        axum::Json(json!({ "prompt_id": "pid-auto-1" }))
                    }
                }),
            )
            .route(
                "/history/pid-auto-1",
                get(|| async {
                    axum::Json(json!({
                        "pid-auto-1": {
                            "status": { "completed": true },
                            "outputs": {
                                "11": {
                                    "images": [{
                                        "filename": "edited_out.png",
                                        "subfolder": "",
                                        "type": "output"
                                    }]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/view",
                get(|| async { b"\x89PNG\r\n\x1a\nedited".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.http_allow_private = true;
        cfg.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        let ctx = ToolContext {
            root: std::env::temp_dir(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        };

        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "image": tmp_name,
            "prompt": "remove the pillows",
            "server_url": format!("http://{addr}"),
            "wait": true
        }))
        .unwrap();

        let out = run_edit(&args, &ctx).await.unwrap();
        assert!(
            *uploaded_called.lock().unwrap(),
            "expected /upload/image to be called"
        );
        assert_eq!(
            submitted_image.lock().unwrap().as_str(),
            "uploaded_krea2.png"
        );
        let expected_out = out_dir.path().join("edited_out.png");
        assert!(
            expected_out.exists(),
            "expected output in custom output_dir"
        );
        assert!(out.contains(&expected_out.display().to_string()), "{out}");

        let _ = std::fs::remove_file(&tmp_img);
    }

    #[tokio::test]
    async fn resolve_input_image_handles_attachment_and_last_generated_tokens() {
        use crate::attachments::ImageStaging;
        use crate::config::Config;
        use crate::tools::SessionToolState;
        use std::sync::Arc;

        let staging = Arc::new(ImageStaging::new().unwrap());
        let src_dir = tempfile::tempdir().unwrap();
        let src_png = src_dir.path().join("dot.png");
        image::ImageBuffer::from_fn(1, 1, |_, _| image::Rgba([255u8, 0, 0, 255]))
            .save(&src_png)
            .unwrap();

        let session_id = format!(
            "test-token-session-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );

        let ctx = ToolContext {
            root: src_dir.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(session_id.clone()),
            session_tools: SessionToolState::default(),
            config: Config::default(),
            attachments: Some(Arc::clone(&staging)),
            bg_tasks: None,
        };

        // 1. No attachments yet → `attachment` fails fast (does NOT fall back to last_generated).
        record_generated_images(
            Some(&session_id),
            &[SavedImage {
                filename: "gen.png".into(),
                subfolder: String::new(),
                typ: "output".into(),
                local_path: Some(src_png.clone()),
                download_error: None,
            }],
        );
        let err = resolve_input_image("attachment", &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("No attached image found"), "{err}");

        // 2. `last_generated` resolves the recorded generated image.
        let got_gen = resolve_input_image("last_generated", &ctx).await.unwrap();
        assert_eq!(got_gen, InputImageSource::LocalUpload(src_png.clone()));
        let got_gen_at = resolve_input_image("@last_generated", &ctx).await.unwrap();
        assert_eq!(got_gen_at, InputImageSource::LocalUpload(src_png.clone()));

        // 3. Stage two attachments oldest-first and address them individually.
        let first = staging.import_file(&src_png).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        let second = staging.import_file(&src_png).unwrap();

        assert_eq!(
            resolve_input_image("attachment", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(second.clone())
        );
        assert_eq!(
            resolve_input_image("@attachment", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(second.clone())
        );
        assert_eq!(
            resolve_input_image("attachment:last", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(second.clone())
        );
        assert_eq!(
            resolve_input_image("attachment:1", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(first.clone())
        );
        assert_eq!(
            resolve_input_image("attachment:2", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(second.clone())
        );

        // 4. Out-of-range and 0-based indices fail fast with actionable messages.
        let err_oob = resolve_input_image("attachment:3", &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err_oob.contains("out of range"), "{err_oob}");
        let err_zero = resolve_input_image("attachment:0", &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err_zero.contains("Invalid attachment selector"),
            "{err_zero}"
        );
    }

    #[tokio::test]
    async fn run_edit_fails_fast_on_invalid_reference_image_before_connecting() {
        use crate::config::Config;
        use crate::tools::SessionToolState;

        let mut cfg = Config::default();
        cfg.app.http_allow_private = false;
        cfg.comfyui.allow_private = false;

        let ctx = ToolContext {
            root: std::env::temp_dir(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        };

        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "image": "existing_on_server.png",
            "reference_images": ["/tmp/definitely_missing_ref_image_99999.png"],
            "prompt": "Transfer the outfit from <image2> onto <image1>",
            "server_url": "http://127.0.0.1:8188",
            "wait": true
        }))
        .unwrap();

        let err = run_edit(&args, &ctx).await.unwrap_err().to_string();
        assert!(
            err.contains("Local image file not found"),
            "expected fail-fast path error before SSRF/connection check, got: {err}"
        );
    }

    #[tokio::test]
    async fn run_edit_uploads_canvas_and_attachment_reference_and_wires_multi_image_graph() {
        use crate::attachments::ImageStaging;
        use crate::config::Config;
        use crate::tools::SessionToolState;
        use axum::{
            Router,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let staging = Arc::new(ImageStaging::new().unwrap());
        let src_dir = tempfile::tempdir().unwrap();
        let canvas_png = src_dir.path().join("canvas.png");
        let ref_png = src_dir.path().join("outfit.png");
        image::ImageBuffer::from_fn(1, 1, |_, _| image::Rgba([10u8, 20, 30, 255]))
            .save(&canvas_png)
            .unwrap();
        image::ImageBuffer::from_fn(1, 1, |_, _| image::Rgba([200u8, 100, 50, 255]))
            .save(&ref_png)
            .unwrap();
        let _staged_ref = staging.import_file(&ref_png).unwrap();

        let upload_count = Arc::new(AtomicUsize::new(0));
        let submitted_graph = Arc::new(Mutex::new(Value::Null));
        let up_cnt = Arc::clone(&upload_count);
        let sub_graph = Arc::clone(&submitted_graph);

        let app = Router::new()
            .route(
                "/upload/image",
                post(move |_body: axum::body::Bytes| {
                    let up_cnt = Arc::clone(&up_cnt);
                    async move {
                        let idx = up_cnt.fetch_add(1, Ordering::SeqCst) + 1;
                        axum::Json(json!({
                            "name": format!("uploaded_{idx}.png"),
                            "subfolder": "",
                            "type": "input"
                        }))
                    }
                }),
            )
            .route(
                "/prompt",
                post(move |body: String| {
                    let sub_graph = Arc::clone(&sub_graph);
                    async move {
                        if let Ok(parsed) = serde_json::from_str::<Value>(&body) {
                            *sub_graph.lock().unwrap() = parsed["prompt"].clone();
                        }
                        axum::Json(json!({ "prompt_id": "pid-multi-1" }))
                    }
                }),
            )
            .route(
                "/history/pid-multi-1",
                get(|| async {
                    axum::Json(json!({
                        "pid-multi-1": {
                            "status": { "completed": true },
                            "outputs": {
                                "11": {
                                    "images": [{
                                        "filename": "multi_edited_out.png",
                                        "subfolder": "",
                                        "type": "output"
                                    }]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/view",
                get(|| async { b"\x89PNG\r\n\x1a\nmulti".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.http_allow_private = true;
        cfg.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        let ctx = ToolContext {
            root: src_dir.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: Some(staging),
            bg_tasks: None,
        };

        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "image": canvas_png.to_string_lossy(),
            "reference_images": ["attachment", ""],
            "prompt": "Replace the outfit on the person in <image1> with the outfit in <image2>",
            "server_url": format!("http://{addr}"),
            "wait": true
        }))
        .unwrap();

        let out = run_edit(&args, &ctx).await.unwrap();
        assert_eq!(upload_count.load(Ordering::SeqCst), 2);

        let graph = submitted_graph.lock().unwrap().clone();
        assert_eq!(graph["4"]["class_type"], "LoadImage");
        assert_eq!(graph["4"]["inputs"]["image"], "uploaded_1.png");
        assert_eq!(graph["12"]["class_type"], "LoadImage");
        assert_eq!(graph["12"]["inputs"]["image"], "uploaded_2.png");
        assert_eq!(graph["5"]["inputs"]["images.image_1"], json!(["4", 0]));
        assert_eq!(graph["5"]["inputs"]["images.image_2"], json!(["12", 0]));
        assert!(graph["5"]["inputs"].get("images.image_3").is_none());

        assert!(
            out.contains("input_image (<image1>): uploaded_1.png"),
            "{out}"
        );
        assert!(out.contains("- <image2>: uploaded_2.png"), "{out}");
        let expected_out = out_dir.path().join("multi_edited_out.png");
        assert!(
            expected_out.exists(),
            "expected output in custom output_dir"
        );
        assert!(out.contains(&expected_out.display().to_string()), "{out}");

        server.abort();
    }

    #[test]
    fn resolve_server_url_prefers_arg_then_config_then_default() {
        let mut settings = ComfyUiSettings::default();
        assert_eq!(
            resolve_server_url("", &settings),
            crate::config::DEFAULT_COMFYUI_URL
        );

        settings.server_url = "  https://comfy.example.com/app  ".into();
        assert_eq!(
            resolve_server_url("   ", &settings),
            "https://comfy.example.com/app"
        );
        assert_eq!(
            resolve_server_url("http://other:8188", &settings),
            "http://other:8188"
        );

        settings.server_url = "   ".into();
        assert_eq!(
            resolve_server_url("", &settings),
            crate::config::DEFAULT_COMFYUI_URL
        );
    }

    #[test]
    fn same_origin_compares_scheme_host_and_effective_port() {
        let a = Url::parse("https://Comfy.Example.com/api/").unwrap();
        let b = Url::parse("https://comfy.example.com:443/other").unwrap();
        let c = Url::parse("http://comfy.example.com/api/").unwrap();
        let d = Url::parse("https://comfy.example.com:8188/api/").unwrap();
        let e = Url::parse("https://attacker.example.com/api/").unwrap();
        assert!(same_origin(&a, &b));
        assert!(!same_origin(&a, &c));
        assert!(!same_origin(&a, &d));
        assert!(!same_origin(&a, &e));
    }

    #[test]
    fn build_comfy_headers_sets_bearer_and_respects_custom_auth_without_leaking_values() {
        // Bearer token from api_key + custom proxy header.
        let mut settings = ComfyUiSettings {
            api_key: "  secret-token-123  ".into(),
            ..ComfyUiSettings::default()
        };
        settings
            .headers
            .insert("X-Proxy-Key".into(), "proxy-val".into());
        let headers = build_comfy_headers(&settings).unwrap();
        assert_eq!(
            headers.get(header::AUTHORIZATION).unwrap(),
            "Bearer secret-token-123"
        );
        assert!(headers.get(header::AUTHORIZATION).unwrap().is_sensitive());
        assert_eq!(headers.get("x-proxy-key").unwrap(), "proxy-val");
        assert!(headers.get("x-proxy-key").unwrap().is_sensitive());

        // Blank Authorization placeholder does not suppress api_key or send an empty header.
        settings
            .headers
            .insert("Authorization".into(), "   ".into());
        let headers = build_comfy_headers(&settings).unwrap();
        assert_eq!(
            headers.get(header::AUTHORIZATION).unwrap(),
            "Bearer secret-token-123"
        );
        settings.headers.remove("Authorization");

        // Explicit non-blank Authorization header (any case) takes precedence over api_key.
        settings
            .headers
            .insert("authorization".into(), "Basic dXNlcjpwYXNz".into());
        let headers = build_comfy_headers(&settings).unwrap();
        assert_eq!(
            headers.get(header::AUTHORIZATION).unwrap(),
            "Basic dXNlcjpwYXNz"
        );

        // Invalid header value error must name the header without leaking the secret value.
        let mut bad = ComfyUiSettings::default();
        bad.headers
            .insert("X-Secret".into(), "super-secret\r\ninjected".into());
        let err = build_comfy_headers(&bad).unwrap_err().to_string();
        assert!(err.contains("X-Secret"), "error should mention name: {err}");
        assert!(
            !err.contains("super-secret"),
            "error must not leak header value: {err}"
        );

        // Invalid api_key error must not leak the key.
        let bad_key = ComfyUiSettings {
            api_key: "tok-secret\nnewline".into(),
            ..ComfyUiSettings::default()
        };
        let err = build_comfy_headers(&bad_key).unwrap_err().to_string();
        assert!(
            !err.contains("tok-secret"),
            "error must not leak api_key: {err}"
        );
    }

    #[tokio::test]
    async fn build_client_uses_comfyui_allow_private_and_sends_headers_only_to_configured_origin() {
        use crate::config::Config;
        use crate::tools::SessionToolState;
        use axum::{Router, http::HeaderMap, routing::get};
        use std::sync::{Arc, Mutex};

        let captured = Arc::new(Mutex::new((String::new(), String::new())));
        let captured_srv = Arc::clone(&captured);

        let app = Router::new().route(
            "/history/test",
            get(move |headers: HeaderMap| {
                let captured = Arc::clone(&captured_srv);
                async move {
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    let proxy = headers
                        .get("x-custom-proxy")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    *captured.lock().unwrap() = (auth, proxy);
                    axum::Json(json!({}))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = Config::default();
        // Global SSRF stays strict; only [comfyui].allow_private is enabled.
        cfg.app.http_allow_private = false;
        cfg.comfyui.server_url = format!("http://{addr}");
        cfg.comfyui.allow_private = true;
        cfg.comfyui.api_key = "remote-secret".into();
        cfg.comfyui
            .headers
            .insert("X-Custom-Proxy".into(), "cf-val".into());

        let ctx = ToolContext {
            root: std::env::temp_dir(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };

        // 1. Using configured server_url succeeds despite app.http_allow_private = false
        //    and sends Authorization + custom header.
        let (client, base) = build_client("", &ctx).await.unwrap();
        client
            .get(base.join("history/test").unwrap())
            .send()
            .await
            .unwrap();
        assert_eq!(
            *captured.lock().unwrap(),
            ("Bearer remote-secret".to_string(), "cf-val".to_string())
        );

        // 2. Per-call override to a *different* private origin is blocked when
        //    only `comfyui.allow_private` is enabled (not `app.http_allow_private`),
        //    and when global `app.http_allow_private` allows it, configured
        //    credentials are NOT leaked to the different origin.
        let other_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let other_addr = other_listener.local_addr().unwrap();
        let other_captured = Arc::new(Mutex::new((String::new(), String::new())));
        let other_captured_srv = Arc::clone(&other_captured);
        let other_app = Router::new().route(
            "/history/test",
            get(move |headers: HeaderMap| {
                let captured = Arc::clone(&other_captured_srv);
                async move {
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    let proxy = headers
                        .get("x-custom-proxy")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    *captured.lock().unwrap() = (auth, proxy);
                    axum::Json(json!({}))
                }
            }),
        );
        let other_server = tokio::spawn(async move {
            let _ = axum::serve(other_listener, other_app).await;
        });

        let blocked_override = build_client(&format!("http://{other_addr}"), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            blocked_override.contains("[comfyui]"),
            "different private origin must be blocked when only comfyui.allow_private=true: {blocked_override}"
        );

        let mut global_private_cfg = cfg.clone();
        global_private_cfg.app.http_allow_private = true;
        let global_private_ctx = ToolContext {
            root: std::env::temp_dir(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: global_private_cfg,
            attachments: None,
            bg_tasks: None,
        };
        let (other_client, other_base) =
            build_client(&format!("http://{other_addr}"), &global_private_ctx)
                .await
                .unwrap();
        other_client
            .get(other_base.join("history/test").unwrap())
            .send()
            .await
            .unwrap();
        assert_eq!(
            *other_captured.lock().unwrap(),
            (String::new(), String::new()),
            "credentials must not be sent to a different origin override"
        );

        // 3. When both allow_private flags are false, loopback is blocked with a hint
        //    pointing to `[comfyui]` allow_private.
        let mut strict_cfg = cfg;
        strict_cfg.comfyui.allow_private = false;
        let strict_ctx = ToolContext {
            root: std::env::temp_dir(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: strict_cfg,
            attachments: None,
            bg_tasks: None,
        };
        let err = build_client("", &strict_ctx).await.unwrap_err().to_string();
        assert!(
            err.contains("[comfyui]"),
            "error should point to [comfyui] allow_private: {err}"
        );

        server.abort();
        other_server.abort();
    }

    // ── LLM stringification tolerance tests ──────────────────────────────────

    #[test]
    fn loras_accepts_native_array() {
        let args: ImageGenArgs = crate::tools::parse_args(
            &serde_json::json!({
                "action": "txt2img",
                "prompt": "test",
                "loras": [
                    {"name": "a.safetensors", "strength": 1.0, "trigger": "char_a"},
                    {"name": "b.safetensors", "strength": 0.8}
                ]
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.loras.len(), 2);
        assert_eq!(args.loras[0].name, "a.safetensors");
        assert_eq!(args.loras[0].strength, Some(1.0));
        assert_eq!(args.loras[1].name, "b.safetensors");
        assert_eq!(args.loras[1].strength, Some(0.8));
    }

    #[test]
    fn loras_accepts_stringified_array() {
        // LLM sometimes double-serializes the entire array as a JSON string.
        let args: ImageGenArgs = crate::tools::parse_args(
            &serde_json::json!({
                "action": "txt2img",
                "prompt": "test",
                "loras": "[{\"name\": \"a.safetensors\", \"strength\": \"1.0\", \"trigger\": \"char_a\"}, {\"name\": \"b.safetensors\"}]"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.loras.len(), 2);
        assert_eq!(args.loras[0].name, "a.safetensors");
        assert_eq!(args.loras[0].strength, Some(1.0));
        assert_eq!(args.loras[1].name, "b.safetensors");
    }

    #[test]
    fn loras_accepts_single_object() {
        // LLM sometimes omits the surrounding array for a single LoRA.
        let args: ImageGenArgs = crate::tools::parse_args(
            &serde_json::json!({
                "action": "txt2img",
                "prompt": "test",
                "loras": {"name": "solo.safetensors", "strength": 0.9, "trigger": "char_solo"}
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.loras.len(), 1);
        assert_eq!(args.loras[0].name, "solo.safetensors");
        assert_eq!(args.loras[0].strength, Some(0.9));
    }

    #[test]
    fn loras_accepts_stringified_strength() {
        // LLM sometimes emits numeric values as strings.
        let args: ImageGenArgs = crate::tools::parse_args(
            &serde_json::json!({
                "action": "txt2img",
                "prompt": "test",
                "loras": [{"name": "a.safetensors", "strength": "1.0"}]
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.loras.len(), 1);
        assert_eq!(args.loras[0].strength, Some(1.0));
    }
}
