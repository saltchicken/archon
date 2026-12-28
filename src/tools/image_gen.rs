//! `image_gen` — generate and edit images via a local or remote ComfyUI server.
//!
//! This tool encapsulates ComfyUI image workflows — Qwen Image 2.1 image
//! editing (`edit`) and text-to-image / image-to-image (`txt2img` / `img2img`)
//! with equal first-class presets for Krea2 Turbo (`krea2`) and MOSS-Image SFT
//! (`moss_image`) — (upload attached image when needed, submit a node graph to
//! `/prompt`, poll `/history/{id}` until it finishes, download the output to
//! the configured image output directory, and report the saved image path or
//! `/view` URL) so callers no longer need the manual `curl`-based ComfyUI skill.

pub use super::comfyui::LoraSpec;
pub(crate) use super::comfyui::resolve_image_output_dir;
#[cfg(test)]
use super::comfyui::{
    build_comfy_headers, canonical_if_under_image_dirs, canonical_if_under_root,
    comfy_status_error_detail, dest_path, extract_outputs, resolve_server_url, same_origin,
};
use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        AspectMismatchMode, ComfyTimeouts, InputImageSource, ModelScope, ModelsListRequest,
        ResolvedLora, SavedMedia, SubmitSpec, append_lora_triggers, build_client, chain_loras,
        compute_resize_plan, format_list_models_label, format_prompt_label,
        format_prompt_label_str, format_saved_media, insert_lanczos_center_scale,
        list_models_for_scope, parse_aspect_ratio, probe_input_image_dims, random_seed,
        resolve_input_image, resolve_lora_specs, snap_dim, str_or_default, submit_with_bg_support,
        upload_source,
    },
};
#[cfg(test)]
use crate::config::ComfyUiSettings;
use anyhow::{Result, bail};
use reqwest::Url;
#[cfg(test)]
use reqwest::header;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
#[cfg(test)]
use std::path::{Path, PathBuf};

/// Default predetermined portrait canvas (3:4, ~1.92 MP; divisible by 8 and 16).
const DEFAULT_WIDTH: u32 = 1200;
const DEFAULT_HEIGHT: u32 = 1600;
const IMAGE_OUTPUT_KEYS: &[&str] = &["images"];

// ── Qwen Image 2.1 edit defaults ─────────────────────────────────────────────
const EDIT_DEFAULT_UNET: &str = "qwen_image/qwen_image_2.1_int8_convrot.safetensors";
const EDIT_DEFAULT_CLIP: &str = "qwen_image/qwen3vl_8b_int8_convrot.safetensors";
const EDIT_DEFAULT_VAE: &str = "qwen_image/qwen_image_2.1_vae_bf16.safetensors";
const EDIT_DEFAULT_STEPS: u32 = 25;
const EDIT_DEFAULT_CFG: f64 = 1.0;
const EDIT_DEFAULT_SAMPLER: &str = "euler";
const EDIT_DEFAULT_SCHEDULER: &str = "simple";
const EDIT_DEFAULT_DENOISE: f64 = 1.0;

// ── Krea2 Turbo preset defaults ──────────────────────────────────────────────
const KREA2_DEFAULT_UNET: &str = "krea2/krea2_turbo_fp8_scaled.safetensors";
const KREA2_DEFAULT_CLIP: &str = "krea2/qwen3vl_4b_fp8_scaled.safetensors";
const KREA2_DEFAULT_VAE: &str = "krea2/qwen_image_vae.safetensors";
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

// ── MOSS-Image SFT preset defaults ───────────────────────────────────────────
const MOSS_DEFAULT_UNET: &str = "moss_image/moss_image_sft_int8_convrot.safetensors";
const MOSS_DEFAULT_CLIP: &str = "moss_image/qwen3.5_9b_w4a8_gptq.safetensors";
const MOSS_DEFAULT_VAE: &str = "moss_image/flux2-vae_small.safetensors";
const MOSS_DEFAULT_NEGATIVE_PROMPT: &str =
    "nsfw, worst quality, bad anatomy, watermark, jpeg artifact";
const MOSS_DEFAULT_STEPS: u32 = 25;
const MOSS_DEFAULT_CFG: f64 = 2.5;
const MOSS_DEFAULT_SAMPLER: &str = "er_sde";
const MOSS_DEFAULT_SCHEDULER: &str = "simple";
const MOSS_DEFAULT_DENOISE: f64 = 1.0;
const MOSS_IMG2IMG_DEFAULT_DENOISE: f64 = 0.75;
const MOSS_DEFAULT_FILENAME_PREFIX: &str = "moss_image_t2i";
const SLG_DEFAULT_DOUBLE_LAYERS: &str = "";
const SLG_DEFAULT_SINGLE_LAYERS: &str = "22";
const SLG_DEFAULT_START_PERCENT: f64 = 0.0;
const SLG_DEFAULT_END_PERCENT: f64 = 0.5;

// ── Presets & latent types ───────────────────────────────────────────────────

/// Built-in model preset for `txt2img` and `img2img`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ImagePreset {
    /// Krea2 Turbo — fast 8-step distilled text-to-image / img2img model.
    Krea2,
    /// MOSS-Image SFT — 5B single-stream DiT with FLUX.2 VAE and Qwen 3.5 9B text encoder.
    #[serde(alias = "moss", alias = "moss-image")]
    MossImage,
}

/// Empty-latent node architecture for `txt2img`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum LatentType {
    /// Standard 4-channel, 8× downsampled latent (`EmptyLatentImage`, 8px alignment).
    Standard,
    /// FLUX.2 VAE latent (`EmptyFlux2LatentImage`, 16px alignment).
    Flux2,
}

struct PresetSpec {
    name: &'static str,
    unet_name: &'static str,
    clip_name: &'static str,
    clip_type: &'static str,
    vae_name: &'static str,
    negative_mode: &'static str,
    default_negative_prompt: &'static str,
    latent_type: LatentType,
    steps: u32,
    cfg: f64,
    sampler_name: &'static str,
    scheduler: &'static str,
    denoise: f64,
    img2img_denoise: f64,
    filename_prefix: &'static str,
    default_lora: Option<(&'static str, f64, &'static str)>,
    default_slg: bool,
}

const KREA2_PRESET: PresetSpec = PresetSpec {
    name: "krea2",
    unet_name: KREA2_DEFAULT_UNET,
    clip_name: KREA2_DEFAULT_CLIP,
    clip_type: "krea2",
    vae_name: KREA2_DEFAULT_VAE,
    negative_mode: "zero_out",
    default_negative_prompt: "",
    latent_type: LatentType::Standard,
    steps: KREA2_DEFAULT_STEPS,
    cfg: KREA2_DEFAULT_CFG,
    sampler_name: KREA2_DEFAULT_SAMPLER,
    scheduler: KREA2_DEFAULT_SCHEDULER,
    denoise: KREA2_DEFAULT_DENOISE,
    img2img_denoise: KREA2_IMG2IMG_DEFAULT_DENOISE,
    filename_prefix: KREA2_DEFAULT_FILENAME_PREFIX,
    default_lora: Some((
        KREA2_DEFAULT_LORA,
        KREA2_DEFAULT_LORA_STRENGTH,
        KREA2_DEFAULT_LORA_TRIGGER,
    )),
    default_slg: false,
};

const MOSS_IMAGE_PRESET: PresetSpec = PresetSpec {
    name: "moss_image",
    unet_name: MOSS_DEFAULT_UNET,
    clip_name: MOSS_DEFAULT_CLIP,
    clip_type: "moss_image",
    vae_name: MOSS_DEFAULT_VAE,
    negative_mode: "encode",
    default_negative_prompt: MOSS_DEFAULT_NEGATIVE_PROMPT,
    latent_type: LatentType::Flux2,
    steps: MOSS_DEFAULT_STEPS,
    cfg: MOSS_DEFAULT_CFG,
    sampler_name: MOSS_DEFAULT_SAMPLER,
    scheduler: MOSS_DEFAULT_SCHEDULER,
    denoise: MOSS_DEFAULT_DENOISE,
    img2img_denoise: MOSS_IMG2IMG_DEFAULT_DENOISE,
    filename_prefix: MOSS_DEFAULT_FILENAME_PREFIX,
    default_lora: None,
    default_slg: false,
};

impl ImagePreset {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "krea2" => Ok(Self::Krea2),
            "moss_image" | "moss-image" | "moss" => Ok(Self::MossImage),
            other => {
                bail!("Invalid image_gen preset '{other}'. Expected \"krea2\" or \"moss_image\".")
            }
        }
    }

    fn name(self) -> &'static str {
        self.spec().name
    }

    fn spec(self) -> &'static PresetSpec {
        match self {
            Self::Krea2 => &KREA2_PRESET,
            Self::MossImage => &MOSS_IMAGE_PRESET,
        }
    }
}

fn resolve_preset(arg: Option<ImagePreset>, configured: &str) -> Result<ImagePreset> {
    if let Some(p) = arg {
        return Ok(p);
    }
    let cfg = configured.trim();
    if !cfg.is_empty() {
        return ImagePreset::parse(cfg);
    }
    Ok(ImagePreset::Krea2)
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
    /// List installed image-generation models on ComfyUI (scoped to
    /// `[comfyui.model_prefixes].image` and grouped by model family prefix).
    #[serde(rename = "list_models")]
    ListModels,
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageGenArgs {
    /// The image_gen action to run (`edit`, `txt2img`, `img2img`, or `list_models`).
    action: ImageGenAction,
    /// Model preset for `txt2img` / `img2img`:
    /// - `"krea2"`: Krea2 Turbo (8 steps, cfg 1.0, `euler`/`simple`, `zero_out` negative, standard latent).
    /// - `"moss_image"`: MOSS-Image SFT (25 steps, cfg 2.5, `er_sde`/`simple`, encoded negative prompt, FLUX.2 latent with 16px alignment).
    ///
    /// When omitted, falls back to `[comfyui] image_preset` in config (or `"krea2"` if unset).
    /// Any individual model/sampler field can still be overridden per call. Ignored by `edit`.
    #[serde(default)]
    preset: Option<ImagePreset>,
    /// Text prompt describing the image to generate or edit instruction to apply
    /// (required for `edit`, `txt2img`, and `img2img`).
    #[serde(default)]
    prompt: String,
    /// Negative prompt — things to avoid (passed directly to
    /// `TextEncodeQwenImage21` in `edit`; used with `negative_mode="encode"`
    /// in `txt2img`/`img2img`, ignored when `negative_mode="zero_out"`).
    /// When omitted on `txt2img`/`img2img`, defaults to the active preset's
    /// negative prompt (empty for `krea2`, `"nsfw, worst quality, bad anatomy,
    /// watermark, jpeg artifact"` for `moss_image`). Pass `""` explicitly to clear it.
    #[serde(default)]
    negative_prompt: Option<String>,
    /// Output image width in pixels (default 1200; snapped to a multiple of 16
    /// when using `latent_type="flux2"` / `preset="moss_image"`). Always
    /// controls the final output size across `txt2img`, `img2img`, and `edit`
    /// (input images never dictate output resolution).
    #[serde(default)]
    width: Option<u32>,
    /// Output image height in pixels (default 1600; snapped to a multiple of 16
    /// when using `latent_type="flux2"` / `preset="moss_image"`). Always
    /// controls the final output size across `txt2img`, `img2img`, and `edit`
    /// (input images never dictate output resolution).
    #[serde(default)]
    height: Option<u32>,
    /// Aspect ratio to generate at, e.g. `"3:4"` (1200×1600), `"4:3"` (1600×1200),
    /// `"16:9"`, `"9:16"`, `"1:1"`, or a bare number like `"0.75"`. When set and
    /// no explicit `width`/`height` are given, both dimensions are derived from a
    /// ~1.92 MP (`1200×1600`) base area and snapped to a multiple of 8
    /// (`standard` latent) or 16 (`flux2` latent). Explicit `width`/`height`
    /// always take precedence. Applies to `txt2img`, `img2img`, and `edit`
    /// (`img2img` scales with Lanczos-3 + center-crop without skewing).
    #[serde(default)]
    aspect_ratio: String,
    /// Random seed. Omit to use a fresh random seed on every run.
    #[serde(default)]
    seed: Option<u64>,
    /// Sampling steps (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    steps: Option<u32>,
    /// CFG guidance scale (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    cfg: Option<f64>,
    /// Sampler name (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    sampler_name: String,
    /// Scheduler (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    scheduler: String,
    /// Denoise strength in [0, 1] (default 1.0 for `txt2img`/`edit`, 0.75 for `img2img`).
    #[serde(default)]
    denoise: Option<f64>,
    /// Filename prefix for the saved image (defaults from the active `preset` or `edit` workflow).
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
    /// for staged TUI attachments 1-based oldest-first, or `"last_generated"`
    /// for the latest generated image in this session). For `edit` this is the
    /// **canvas** — the image to be changed (wired as `images.image_1` /
    /// `<image1>`). When omitted, uses the most recent TUI attachment (or the
    /// most recently generated image in this session).
    #[serde(default)]
    image: String,
    /// Additional **reference** image(s) for `edit`, in order: local paths,
    /// ComfyUI server filenames, or session selectors (`"attachment"` for the
    /// latest pasted/attached TUI image, `"attachment:1"` / `"attachment:2"`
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
    /// UNET model filename for `edit` or `txt2img` / `img2img` (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    unet_name: String,
    /// CLIP model filename for `edit` or `txt2img` / `img2img` (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    clip_name: String,
    /// VAE model filename for `edit` or `txt2img` / `img2img` (defaults from the active `preset` or `edit` workflow).
    #[serde(default)]
    vae_name: String,
    /// CLIP architecture type for `txt2img` / `img2img` (e.g. `"krea2"`,
    /// `"moss_image"`, `"sdxl"`, `"sd"`). Defaults from the active `preset`.
    #[serde(default)]
    clip_type: String,
    /// Empty-latent node architecture for `txt2img`:
    /// - `"standard"`: `EmptyLatentImage` (8px alignment; default for `krea2`).
    /// - `"flux2"`: `EmptyFlux2LatentImage` (16px alignment; default for `moss_image`).
    ///
    /// Defaults from the active `preset`. Ignored by `edit` and `img2img`.
    #[serde(default)]
    latent_type: Option<LatentType>,
    /// Negative conditioning strategy for `txt2img` / `img2img`:
    /// - `"zero_out"`: uses `ConditioningZeroOut` (no separate negative encoder,
    ///   negative prompt is ignored; default for `krea2`).
    /// - `"encode"`: uses a second `CLIPTextEncode` node for `negative_prompt`
    ///   (default for `moss_image`; also used by SDXL / SD1.5).
    ///
    /// Defaults from the active `preset`. Ignored by `edit` (which always uses `TextEncodeQwenImage21`).
    #[serde(default)]
    negative_mode: String,
    /// Enable Skip Layer Guidance (`SkipLayerGuidanceDiTSimple`, `single_layers="22"`,
    /// `start_percent=0.0`, `end_percent=0.5`) on the model in `txt2img` / `img2img`.
    /// Defaults to `false`. Useful for MOSS-Image when extra detail guidance is wanted.
    #[serde(default)]
    slg: Option<bool>,
    // ── LoRA fields (txt2img / img2img) ─────────────────────────────────────
    /// Enable the LoRA (`LoraLoaderModelOnly`) in `txt2img` / `img2img`. Defaults to `false`
    /// unless `lora_name` is explicitly set.
    #[serde(default)]
    lora: Option<bool>,
    /// LoRA filename for `txt2img` / `img2img` (for `preset="krea2"`, defaults to
    /// `krea2/krea2_darkbrush.safetensors` when `lora=true`; required when `lora=true`
    /// on presets without a default LoRA such as `moss_image`).
    #[serde(default)]
    lora_name: String,
    /// LoRA model strength for `txt2img` / `img2img` (default `0.8`).
    #[serde(default)]
    lora_strength: Option<f64>,
    /// Trigger phrase appended to the prompt when LoRA is enabled in `txt2img` / `img2img`
    /// (defaults to the preset's default LoRA trigger when using that default LoRA).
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
    /// For `list_models`: restrict listing to a single ComfyUI model folder
    /// (e.g. `"loras"`, `"diffusion_models"`, `"vae"`, `"text_encoders"`).
    #[serde(default)]
    folder: String,
    /// For `list_models`: case-insensitive substring filter applied to model
    /// filenames within the `image` scope.
    #[serde(default)]
    query: String,
    /// For `list_models`: maximum models shown per folder (default `50`, max `500`).
    #[serde(default)]
    limit: Option<usize>,
}

// ── Dimension resolution ─────────────────────────────────────────────────────

/// Resolve output dimensions from explicit `width`/`height`, an `aspect_ratio`,
/// or the 1200×1600 portrait default using standard 8px alignment.
fn resolve_dimensions(
    width: Option<u32>,
    height: Option<u32>,
    aspect_ratio: &str,
) -> Result<(u32, u32)> {
    resolve_dimensions_for_latent(width, height, aspect_ratio, LatentType::Standard)
}

/// Resolve output dimensions for the requested latent architecture.
///
/// Precedence:
/// 1. Any explicit `width`/`height` (omitted side defaults to the corresponding
///    1200×1600 default edge):
///    - `LatentType::Standard`: passed through unchanged.
///    - `LatentType::Flux2`: must be non-zero and snapped to a multiple of 16.
/// 2. Otherwise, if `aspect_ratio` is set → derive from a ~1.92 MP
///    (`1200×1600`) base area so `3:4` yields exact `1200×1600` and `4:3`
///    yields exact `1600×1200`, snapped to 8 (`Standard`) or 16 (`Flux2`).
///    Returns an error if `aspect_ratio` is non-empty but invalid.
/// 3. Otherwise → 1200×1600 (3:4 portrait).
fn resolve_dimensions_for_latent(
    width: Option<u32>,
    height: Option<u32>,
    aspect_ratio: &str,
    latent_type: LatentType,
) -> Result<(u32, u32)> {
    let multiple = match latent_type {
        LatentType::Standard => 8,
        LatentType::Flux2 => 16,
    };
    if width.is_some() || height.is_some() {
        let w = width.unwrap_or(DEFAULT_WIDTH);
        let h = height.unwrap_or(DEFAULT_HEIGHT);
        return match latent_type {
            LatentType::Standard => Ok((w, h)),
            LatentType::Flux2 => {
                if w == 0 || h == 0 {
                    bail!(
                        "Invalid dimensions {w}x{h}: Flux2 latent width and height must be positive multiples of 16."
                    );
                }
                Ok((snap_dim(w as f64, multiple), snap_dim(h as f64, multiple)))
            }
        };
    }
    let raw = aspect_ratio.trim();
    if !raw.is_empty() {
        let ratio = parse_aspect_ratio(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid `aspect_ratio`: '{raw}'. Expected formats like '3:4', '4:3', '16:9', '1:1', or '0.75' (within 1:64..=64:1)."
            )
        })?;
        const BASE_AREA: f64 = (DEFAULT_WIDTH as f64) * (DEFAULT_HEIGHT as f64);
        let h = (BASE_AREA / ratio).sqrt();
        let w = ratio * h;
        return Ok((snap_dim(w, multiple), snap_dim(h, multiple)));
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
    width: u32,
    height: u32,
    /// Optional user-facing note emitted when `<image1>`'s aspect ratio differs
    /// significantly from the predetermined `width`×`height` output canvas.
    crop_note: Option<String>,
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
    Ok(ResolvedEdit {
        unet_name: str_or_default(&args.unet_name, EDIT_DEFAULT_UNET),
        clip_name: str_or_default(&args.clip_name, EDIT_DEFAULT_CLIP),
        vae_name: str_or_default(&args.vae_name, EDIT_DEFAULT_VAE),
        images: Vec::new(), // filled in at runtime after upload
        prompt: args.prompt.trim().to_string(),
        negative_prompt: args
            .negative_prompt
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_string(),
        width,
        height,
        crop_note: None,
        seed: args.seed.unwrap_or_else(random_seed),
        steps: args.steps.unwrap_or(EDIT_DEFAULT_STEPS),
        cfg: args.cfg.unwrap_or(EDIT_DEFAULT_CFG),
        sampler_name: str_or_default(&args.sampler_name, EDIT_DEFAULT_SAMPLER),
        scheduler: str_or_default(&args.scheduler, EDIT_DEFAULT_SCHEDULER),
        denoise: args.denoise.unwrap_or(EDIT_DEFAULT_DENOISE),
        filename_prefix: str_or_default(&args.filename_prefix, "image_edit"),
    })
}

// ── txt2img / img2img action ───────────────────────────────────────────────

/// Fully-resolved parameters for the txt2img / img2img generation action.
#[derive(Debug)]
struct ResolvedTxt2Img {
    preset: ImagePreset,
    unet_name: String,
    clip_name: String,
    /// CLIP architecture type (e.g. `"krea2"`, `"moss_image"`, `"sdxl"`).
    clip_type: String,
    vae_name: String,
    /// Empty-latent node architecture (`Standard` → `EmptyLatentImage`, `Flux2` → `EmptyFlux2LatentImage`).
    latent_type: LatentType,
    prompt: String,
    /// Negative prompt encoded when `negative_mode == "encode"`.
    negative_prompt: String,
    /// Negative conditioning strategy: `"zero_out"` or `"encode"`.
    negative_mode: String,
    /// When `true`, inserts `SkipLayerGuidanceDiTSimple` (`single_layers="22"`, `0.0..0.5`).
    slg: bool,
    /// Ordered list of LoRAs to chain (empty = no LoRA). Multi-LoRA support.
    loras: Vec<ResolvedLora>,
    /// When set (img2img), the ComfyUI server-side filename of the input image;
    /// the graph feeds it through `LoadImage [→ ImageScale(lanczos, center)] → VAEEncode`
    /// instead of an empty latent node. `None` for text-to-image.
    input_image: Option<String>,
    /// For `img2img`: whether the input image must be scaled/center-cropped to
    /// `width`×`height` via `ImageScale` (`lanczos`, `center`). Set to `false`
    /// only when probed input dimensions already match `(width, height)` exactly.
    input_needs_resize: bool,
    /// Optional user-facing note emitted when center-cropping is required to
    /// fit the input image to `width`×`height` without skewing.
    crop_note: Option<String>,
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
fn resolve_loras(args: &ImageGenArgs, spec: &PresetSpec) -> Result<Vec<ResolvedLora>> {
    // Multi-LoRA takes precedence when provided (skip blank names).
    if !args.loras.is_empty() {
        return Ok(resolve_lora_specs(&args.loras, KREA2_DEFAULT_LORA_STRENGTH));
    }

    // Fall back to the single-LoRA fields.
    let requested_lora = args.lora_name.trim();
    let lora_enabled = match args.lora {
        Some(flag) => flag,
        None => !requested_lora.is_empty(),
    };
    if !lora_enabled {
        return Ok(Vec::new());
    }
    let (name, default_strength, default_trigger) = if requested_lora.is_empty() {
        let Some((def_name, def_strength, def_trigger)) = spec.default_lora else {
            bail!(
                "Preset '{}' has no default LoRA; pass `lora_name=...` or `loras=[...]`.",
                spec.name
            );
        };
        (def_name.to_string(), def_strength, def_trigger)
    } else {
        let default_trigger = match spec.default_lora {
            Some((def_name, _, def_trigger)) if requested_lora == def_name => def_trigger,
            _ => "",
        };
        (
            requested_lora.to_string(),
            KREA2_DEFAULT_LORA_STRENGTH,
            default_trigger,
        )
    };
    let trigger = if !args.lora_trigger.trim().is_empty() {
        args.lora_trigger.trim().to_string()
    } else {
        default_trigger.to_string()
    };
    Ok(vec![ResolvedLora {
        name,
        strength: args.lora_strength.unwrap_or(default_strength),
        trigger,
    }])
}

/// Resolve txt2img parameters from args, using an optional default preset name
/// (e.g. from `[comfyui] image_preset` in config).
fn resolve_txt2img_params_with_default(
    args: &ImageGenArgs,
    configured_preset: &str,
) -> Result<ResolvedTxt2Img> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` is required for image_gen (txt2img or img2img).");
    }

    let preset = resolve_preset(args.preset, configured_preset)?;
    let spec = preset.spec();
    let latent_type = args.latent_type.unwrap_or(spec.latent_type);
    let (width, height) =
        resolve_dimensions_for_latent(args.width, args.height, &args.aspect_ratio, latent_type)?;
    let negative_mode = match args.negative_mode.trim().to_ascii_lowercase().as_str() {
        "" => spec.negative_mode.to_string(),
        "zero_out" => "zero_out".to_string(),
        "encode" => "encode".to_string(),
        other => {
            bail!("Invalid `negative_mode` '{other}'. Expected \"zero_out\" or \"encode\".");
        }
    };
    let negative_prompt = match &args.negative_prompt {
        Some(explicit) => explicit.trim().to_string(),
        None => spec.default_negative_prompt.to_string(),
    };
    Ok(ResolvedTxt2Img {
        preset,
        unet_name: str_or_default(&args.unet_name, spec.unet_name),
        clip_name: str_or_default(&args.clip_name, spec.clip_name),
        clip_type: str_or_default(&args.clip_type, spec.clip_type),
        vae_name: str_or_default(&args.vae_name, spec.vae_name),
        latent_type,
        prompt: args.prompt.trim().to_string(),
        negative_prompt,
        negative_mode,
        slg: args.slg.unwrap_or(spec.default_slg),
        loras: resolve_loras(args, spec)?,
        input_image: None,
        input_needs_resize: true,
        crop_note: None,
        width,
        height,
        seed: args.seed.unwrap_or_else(random_seed),
        steps: args.steps.unwrap_or(spec.steps),
        cfg: args.cfg.unwrap_or(spec.cfg),
        sampler_name: str_or_default(&args.sampler_name, spec.sampler_name),
        scheduler: str_or_default(&args.scheduler, spec.scheduler),
        denoise: args.denoise.unwrap_or(spec.denoise),
        filename_prefix: str_or_default(&args.filename_prefix, spec.filename_prefix),
    })
}

/// Resolve txt2img parameters from args with the built-in default preset (`krea2`).
#[cfg(test)]
fn resolve_txt2img_params(args: &ImageGenArgs) -> Result<ResolvedTxt2Img> {
    resolve_txt2img_params_with_default(args, "")
}

/// Resolve img2img parameters from args, using an optional default preset name.
///
/// Reuses [`resolve_txt2img_params_with_default`] (same preset / model / LoRA /
/// prompt / sampler handling) but applies the preset's img2img denoise default
/// when `denoise` is not specified, so the input image's structure is preserved
/// rather than fully re-generated. The input image itself is resolved and
/// uploaded at runtime in [`run_img2img`] (the same way `edit` handles its
/// attachment).
fn resolve_img2img_params_with_default(
    args: &ImageGenArgs,
    configured_preset: &str,
) -> Result<ResolvedTxt2Img> {
    let mut p = resolve_txt2img_params_with_default(args, configured_preset)?;
    if args.denoise.is_none() {
        p.denoise = p.preset.spec().img2img_denoise;
    }
    Ok(p)
}

#[cfg(test)]
fn resolve_img2img_params(args: &ImageGenArgs) -> Result<ResolvedTxt2Img> {
    resolve_img2img_params_with_default(args, "")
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
/// - `KSampler` samples using the encoded conditioning and an `EmptyLatentImage`
///   sized to the predetermined `width`×`height` (input `<image1>` is passed
///   uncropped to `TextEncodeQwenImage21` so Qwen reframes without skewing)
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

    // Fixed tail (IDs 6-10): cache → sampler → empty latent → decode → save.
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
            "class_type": "EmptyLatentImage",
            "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
        }),
    );
    graph.insert(
        "9".to_string(),
        json!({
            "class_type": "VAEDecode",
            "inputs": { "samples": ["7", 0], "vae": ["3", 0] }
        }),
    );
    graph.insert(
        "10".to_string(),
        json!({
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": p.filename_prefix, "images": ["9", 0] }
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

    // LoRA chain: each node feeds the next; optional SLG wraps the final model.
    let lora_pairs: Vec<(String, f64)> = p
        .loras
        .iter()
        .map(|l| (l.name.clone(), l.strength))
        .collect();
    let mut model_out = chain_loras(&mut graph, &mut new_id, json!([unet_id, 0]), &lora_pairs);

    if p.slg {
        let slg_id = new_id();
        graph.insert(
            slg_id.clone(),
            json!({
                "class_type": "SkipLayerGuidanceDiTSimple",
                "inputs": {
                    "double_layers": SLG_DEFAULT_DOUBLE_LAYERS,
                    "single_layers": SLG_DEFAULT_SINGLE_LAYERS,
                    "start_percent": SLG_DEFAULT_START_PERCENT,
                    "end_percent": SLG_DEFAULT_END_PERCENT,
                    "model": model_out
                }
            }),
        );
        model_out = json!([slg_id, 0]);
    }

    // Concatenate any non-empty trigger phrases onto the base prompt.
    let prompt_text = append_lora_triggers(&p.prompt, &p.loras);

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
    // Latent source: image-to-image (LoadImage [→ ImageScale(lanczos, center)] → VAEEncode)
    // when an input image is present, otherwise a fresh empty latent node.
    // Input images never dictate output dimensions; exact-size inputs bypass
    // `ImageScale` completely for zero resampling loss.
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
            let pixels_in = if p.input_needs_resize {
                let scale_id = insert_lanczos_center_scale(
                    &mut graph,
                    &mut new_id,
                    json!([load_id, 0]),
                    p.width,
                    p.height,
                );
                json!([scale_id, 0])
            } else {
                json!([load_id, 0])
            };
            let encode_id = new_id();
            graph.insert(
                encode_id.clone(),
                json!({
                    "class_type": "VAEEncode",
                    "inputs": { "pixels": pixels_in, "vae": [vae_id, 0] }
                }),
            );
            json!([encode_id, 0])
        }
        None => {
            let latent_id = new_id();
            let class_type = match p.latent_type {
                LatentType::Standard => "EmptyLatentImage",
                LatentType::Flux2 => "EmptyFlux2LatentImage",
            };
            graph.insert(
                latent_id.clone(),
                json!({
                    "class_type": class_type,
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

#[cfg(test)]
fn resolve_timeout_secs(args: &ImageGenArgs, settings: &ComfyUiSettings) -> u64 {
    ComfyTimeouts::for_images(args.timeout_secs, settings).poll_secs
}

// ── Actions: edit / txt2img / img2img ───────────────────────────────────────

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

    let parent_image_id = match &sources[0] {
        InputImageSource::LocalUpload(p) => {
            ctx.attachments.as_deref().and_then(|r| r.id_for_path(p))
        }
        InputImageSource::ServerFilename(_) => None,
    };

    let timeouts = ComfyTimeouts::for_images(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    // Probe canvas (<image1>) dimensions solely to notify the user when its
    // aspect ratio differs meaningfully from the predetermined output canvas
    // (the canvas itself is passed uncropped to Qwen Image 2.1).
    let canvas_dims = probe_input_image_dims(&client, &base, &sources[0]).await;
    let plan = compute_resize_plan(
        canvas_dims,
        (params.width, params.height),
        "canvas (<image1>)",
        AspectMismatchMode::Reframe,
    );
    params.crop_note = plan.crop_note;

    // Upload local files (canvas → `images.image_1`, refs → `image_2`, ...).
    for source in sources {
        params
            .images
            .push(upload_source(&client, &base, source, timeouts.request_secs).await?);
    }

    let graph = build_edit_graph(&params)?;
    let label = format_prompt_label_str("edit", &params.prompt);
    let queued_summary = format_edit_queued(&params);
    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "image_gen:edit",
            label,
            queued_header: "Qwen Image 2.1 edit",
            queued_summary,
            completion_notice: "The generated image will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: IMAGE_OUTPUT_KEYS,
            media_noun: "image",
            record_last_image: true,
            parent_image_id,
        },
        move |base, saved| format_edit_result(base, &params, saved),
    )
    .await
}

/// Run the text-to-image action.
///
/// When an engine [`crate::engine::BackgroundTaskSpawner`] is available in
/// `ctx.bg_tasks` (interactive TUI sessions) and `args.wait` is not
/// `Some(true)`, this submits the workflow to ComfyUI synchronously and hands
/// off polling + download to a background Tokio task so the conversation turn
/// finishes immediately. Otherwise it falls back to synchronous execution.
async fn run_txt2img(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_txt2img_params_with_default(args, &ctx.config.comfyui.image_preset)?;
    let graph = build_txt2img_graph(&params);

    let timeouts = ComfyTimeouts::for_images(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let action_tag = format!("txt2img ({})", params.preset.name());
    let label = format_prompt_label_str(&action_tag, &params.prompt);
    let queued_summary = format_txt2img_queued(&params);
    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "image_gen:txt2img",
            label,
            queued_header: "Text-to-image generation",
            queued_summary,
            completion_notice: "The generated image will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: IMAGE_OUTPUT_KEYS,
            media_noun: "image",
            record_last_image: true,
            parent_image_id: None,
        },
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
    let mut params = resolve_img2img_params_with_default(args, &ctx.config.comfyui.image_preset)?;

    // Resolve the input image before connecting to ComfyUI so a missing
    // attachment or invalid local path fails fast with an actionable error
    // instead of an SSRF/DNS failure.
    let source = resolve_input_image(&args.image, ctx).await?;
    let parent_image_id = match &source {
        InputImageSource::LocalUpload(p) => {
            ctx.attachments.as_deref().and_then(|r| r.id_for_path(p))
        }
        InputImageSource::ServerFilename(_) => None,
    };

    let timeouts = ComfyTimeouts::for_images(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    // Probe input dimensions to bypass resizing on exact matches and report
    // any meaningful center-cropping required to fit the predetermined canvas.
    let src_dims = probe_input_image_dims(&client, &base, &source).await;
    let plan = compute_resize_plan(
        src_dims,
        (params.width, params.height),
        "input image",
        AspectMismatchMode::CenterCrop,
    );
    params.input_needs_resize = plan.needs_resize;
    params.crop_note = plan.crop_note;

    params.input_image = Some(upload_source(&client, &base, source, timeouts.request_secs).await?);

    let graph = build_txt2img_graph(&params);
    let action_tag = format!("img2img ({})", params.preset.name());
    let label = format_prompt_label_str(&action_tag, &params.prompt);
    let queued_summary = format_txt2img_queued(&params);
    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "image_gen:img2img",
            label,
            queued_header: "Image-to-image generation",
            queued_summary,
            completion_notice: "The generated image will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: IMAGE_OUTPUT_KEYS,
            media_noun: "image",
            record_last_image: true,
            parent_image_id,
        },
        move |base, saved| format_txt2img_result(base, &params, saved),
    )
    .await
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
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    if let Some(note) = &p.crop_note {
        let _ = writeln!(out, "  note: {note}");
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
    let _ = writeln!(out, "  preset: {}", p.preset.name());
    if let Some(input) = &p.input_image {
        let _ = writeln!(out, "  input_image: {input}");
    }
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    if let Some(note) = &p.crop_note {
        let _ = writeln!(out, "  note: {note}");
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    if p.slg {
        let _ = writeln!(
            out,
            "  slg: on (single_layers={}, {}..{})",
            SLG_DEFAULT_SINGLE_LAYERS, SLG_DEFAULT_START_PERCENT, SLG_DEFAULT_END_PERCENT
        );
    }
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    out.trim_end().to_string()
}

/// Format the result of a txt2img / img2img generation for display.
fn format_txt2img_result(base: &Url, p: &ResolvedTxt2Img, images: &[SavedMedia]) -> String {
    let mut out = String::new();
    if p.input_image.is_some() {
        let _ = writeln!(out, "Re-rendered {} image(s) (img2img).", images.len());
    } else {
        let _ = writeln!(out, "Generated {} image(s).", images.len());
    }
    let _ = writeln!(out, "  preset: {}", p.preset.name());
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
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    if let Some(note) = &p.crop_note {
        let _ = writeln!(out, "  note: {note}");
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    if p.slg {
        let _ = writeln!(
            out,
            "  slg: on (single_layers={}, {}..{})",
            SLG_DEFAULT_SINGLE_LAYERS, SLG_DEFAULT_START_PERCENT, SLG_DEFAULT_END_PERCENT
        );
    }
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    if p.negative_mode == "encode" && !p.negative_prompt.is_empty() {
        let _ = writeln!(out, "  negative: {}", p.negative_prompt);
    }
    let _ = writeln!(out, "  filename_prefix: {}", p.filename_prefix);
    out.push('\n');
    format_saved_media(&mut out, base, images, "image", false);
    out.trim_end().to_string()
}

/// Format the result of an edit operation for display.
fn format_edit_result(base: &Url, p: &ResolvedEdit, images: &[SavedMedia]) -> String {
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
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    if let Some(note) = &p.crop_note {
        let _ = writeln!(out, "  note: {note}");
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
    format_saved_media(&mut out, base, images, "image", false);
    out.trim_end().to_string()
}

#[cfg(test)]
fn extract_images(outputs: &Value) -> Vec<(String, String, String)> {
    extract_outputs(outputs, IMAGE_OUTPUT_KEYS)
        .into_iter()
        .map(|o| (o.filename, o.subfolder, o.typ))
        .collect()
}

async fn run_list_models(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    list_models_for_scope(
        &ModelsListRequest {
            scope: ModelScope::Image,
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
    const NAME: &'static str = "image_gen";
    const DESCRIPTION: &'static str = "Generate or edit images via a local or remote ComfyUI server (configured under `[comfyui]` in config). Output resolution and aspect ratio are always predetermined (default 1200x1600 portrait 3:4; pass `aspect_ratio=\"4:3\"` or `width=1600, height=1200` for landscape) — input images never dictate output dimensions. Actions: `edit` (apply an edit instruction using Qwen Image 2.1; pass `image=` as the canvas `<image1>` and optional `reference_images=[...]` for reference images `<image2>`, `<image3>`, ... — accepts local paths, ComfyUI filenames, or session selectors `attachment`, `attachment:1`, `last_generated`; in multi-image prompts refer to images as `<image1>`, `<image2>`, ...; `<image1>` is passed uncropped while sampling onto the predetermined target canvas), `txt2img` (generate an image from a text prompt using equal first-class `preset` profiles — `\"krea2\"` for Krea2 Turbo (8 steps, cfg 1.0, `euler`/`simple`, `zero_out` negative, standard latent) or `\"moss_image\"` for MOSS-Image SFT (25 steps, cfg 2.5, `er_sde`/`simple`, encoded negative prompt with recommended default, FLUX.2 latent with 16px alignment, optional `slg=true` for Skip Layer Guidance); omit `preset` to use `[comfyui] image_preset` or `\"krea2\"`; supports stacking LoRAs via `loras` and per-call overrides for `unet_name`, `clip_name`, `clip_type`, `vae_name`, `latent_type`, `negative_mode`, `negative_prompt`, and sampler settings), `img2img` (re-render an input image with a text prompt onto the predetermined target canvas using Lanczos-3 + center-crop scaling without skewing when input dimensions differ; uses the same `preset` profiles, LoRA stacking, `slg`, and overrides as `txt2img`; pass `image=` or attach in the TUI, and set `denoise` < 1.0 to preserve structure), `list_models` (list installed image models and LoRAs from ComfyUI, strictly scoped to `[comfyui.model_prefixes].image` and grouped by model family prefix; optionally filter with `folder=` and `query=`). In interactive sessions, generation/editing actions submit immediately and poll/download asynchronously in the background so the image appears in chat automatically when finished (pass `wait=true` to block until completion). Use `/jobs` to inspect or cancel Archon background tasks, or `comfyui` (`queue`, `history`, `interrupt`) to inspect/control ComfyUI directly.";
    const SUBACTIONS: &'static [&'static str] = &["edit", "txt2img", "img2img", "list_models"];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<edit|txt2img|img2img|list_models> [preset=krea2|moss_image] [prompt=...] [image=...] [reference_images=[...]] [folder=loras] [query=...] [width=..] [height=..] [aspect_ratio=16:9] [seed=..] [steps=..] [cfg=..] [denoise=..] [slg=true|false] [negative_prompt=..] [lora=.. | loras=[{name,strength,trigger},...]]";
    const SHORT_SUMMARY: &'static str = "Generate or edit images via ComfyUI (edit, txt2img, img2img, list_models; presets: krea2, moss_image).";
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
            "list_models" => &[],
            _ => &["prompt"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        let preset = args
            .get("preset")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match action {
            "edit" => Some(format_prompt_label("edit", args)),
            "txt2img" | "img2img" => {
                if let Some(p) = preset {
                    Some(format_prompt_label(&format!("{action} ({p})"), args))
                } else {
                    Some(format_prompt_label(action, args))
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
            ImageGenAction::Edit => run_edit(&args, ctx).await,
            ImageGenAction::Txt2Img => run_txt2img(&args, ctx).await,
            ImageGenAction::Img2Img => run_img2img(&args, ctx).await,
            ImageGenAction::ListModels => run_list_models(&args, ctx).await,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::tools::comfyui::view_url;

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

    /*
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
    */
    #[test]
    fn view_url_includes_filename_type_and_subfolder() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let url = view_url(&base, "image_gen_00001_.png", "portraits", "output");
        assert!(url.starts_with("http://localhost:8188/api/view?"));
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
        let img = SavedMedia {
            node_id: String::new(),
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: None,
            download_error: Some(
                "ComfyUI /view returned HTTP 404 for 'Krea2_turbo_00001_.png'".to_string(),
            ),
            metadata: None,
            registry_id: None,
        };
        let mut out = String::new();
        format_saved_media(&mut out, &base, &[img], "image", false);
        assert!(
            out.contains("could not download locally"),
            "unexpected: {out}"
        );
        assert!(
            out.contains("reason: ComfyUI /view returned HTTP 404"),
            "expected the specific failure reason: {out}"
        );
        assert!(
            out.contains("view: http://localhost:8188/api/view?"),
            "fallback /view URL should still be shown: {out}"
        );

        // When no reason is recorded, the generic line appears without a reason line.
        let img_noreason = SavedMedia {
            node_id: String::new(),
            filename: "x.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: None,
            download_error: None,
            metadata: None,
            registry_id: None,
        };
        let mut out2 = String::new();
        format_saved_media(&mut out2, &base, &[img_noreason], "image", false);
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

    /*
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
    */

    #[test]
    fn url_join_appends_correctly_with_path_prefix() {
        // Simulates the normalized base URL (always ends with '/') that
        // `build_client` produces after path normalization.
        let base = Url::parse("http://host:8188/comfyui/").unwrap();
        assert_eq!(
            crate::tools::comfyui::api_url(&base, "prompt")
                .unwrap()
                .as_str(),
            "http://host:8188/comfyui/api/prompt"
        );
        assert_eq!(
            crate::tools::comfyui::api_url(&base, "history/abc123")
                .unwrap()
                .as_str(),
            "http://host:8188/comfyui/api/history/abc123"
        );

        // Without trailing slash, join would replace the last segment — this is
        // why build_client normalizes. Verify the broken case for documentation.
        let no_slash = Url::parse("http://host:8188/comfyui").unwrap();
        assert_eq!(
            crate::tools::comfyui::api_url(&no_slash, "prompt")
                .unwrap()
                .as_str(),
            "http://host:8188/api/prompt", // wrong! last segment replaced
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
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            crop_note: None,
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
        assert_eq!(obj.len(), 10);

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

        // KSampler wiring directly to predetermined EmptyLatentImage (node 8).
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

        // EmptyLatentImage always uses predetermined dimensions (default 1200x1600).
        assert_eq!(obj["8"]["class_type"], "EmptyLatentImage");
        assert_eq!(obj["8"]["inputs"]["width"], 1200);
        assert_eq!(obj["8"]["inputs"]["height"], 1600);

        // VAEDecode uses the VAE loader output.
        assert_eq!(obj["9"]["inputs"]["samples"], json!(["7", 0]));
        assert_eq!(obj["9"]["inputs"]["vae"], json!(["3", 0]));

        // Standard SaveImage writes PNG without SaveImageAdvanced DynamicCombo inputs.
        assert_eq!(obj["10"]["class_type"], "SaveImage");
        assert_eq!(obj["10"]["inputs"]["filename_prefix"], "image_edit");
        assert_eq!(obj["10"]["inputs"]["images"], json!(["9", 0]));

        // Explicit dimensions flow straight into EmptyLatentImage.
        p.width = 1600;
        p.height = 1200;
        let g_custom = build_edit_graph(&p).unwrap();
        assert_eq!(g_custom["8"]["inputs"]["width"], 1600);
        assert_eq!(g_custom["8"]["inputs"]["height"], 1200);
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
        let img = SavedMedia {
            node_id: String::new(),
            filename: "out.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/out.png")),
            download_error: None,
            metadata: None,
            registry_id: None,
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
        // One side only → the other defaults to the 1200×1600 default edge.
        assert_eq!(
            resolve_dimensions(Some(832), None, "").unwrap(),
            (832, 1600)
        );
        assert_eq!(
            resolve_dimensions(None, Some(640), "").unwrap(),
            (1200, 640)
        );
        // Nothing set → 1200×1600 (3:4 portrait).
        assert_eq!(resolve_dimensions(None, None, "").unwrap(), (1200, 1600));
    }

    #[test]
    fn resolve_dimensions_derives_from_aspect_ratio() {
        // 3:4 → exact 1200×1600, 4:3 → exact 1600×1200.
        assert_eq!(resolve_dimensions(None, None, "3:4").unwrap(), (1200, 1600));
        assert_eq!(resolve_dimensions(None, None, "4:3").unwrap(), (1600, 1200));

        // 1:1 → square at ~1.92 MP, snapped to multiple of 8.
        assert_eq!(resolve_dimensions(None, None, "1:1").unwrap(), (1384, 1384));

        // 16:9 → landscape, area ≈ 1.92 MP, both multiples of 8.
        let (w, h) = resolve_dimensions(None, None, "16:9").unwrap();
        assert_eq!((w, h), (1848, 1040));
        assert_eq!(w % 8, 0);
        assert_eq!(h % 8, 0);
        let area = (w as f64) * (h as f64);
        let base = 1200.0 * 1600.0;
        assert!(
            (area - base).abs() / base < 0.05,
            "area {area} should be within 5% of 1.92 MP"
        );

        // 9:16 → portrait (mirror of 16:9).
        let (w, h) = resolve_dimensions(None, None, "9:16").unwrap();
        assert_eq!((w, h), (1040, 1848));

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
    fn resolve_edit_params_aspect_ratio_and_default_size() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it sunset",
            "aspect_ratio": "4:3"
        }))
        .unwrap();
        let p = resolve_edit_params(&args).unwrap();
        assert_eq!((p.width, p.height), (1600, 1200));

        // No aspect ratio and no explicit size → predetermined 1200×1600 default.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "action": "edit",
            "prompt": "make it sunset"
        }))
        .unwrap();
        let p2 = resolve_edit_params(&args2).unwrap();
        assert_eq!((p2.width, p2.height), (1200, 1600));

        // Invalid aspect_ratio fails loudly.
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
    fn format_edit_result_reports_predetermined_size_note_and_negative_prompt() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_edit("input.png", "change shirt to blue");
        let img = SavedMedia {
            node_id: String::new(),
            filename: "image_edit_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/image_edit_00001_.png")),
            download_error: None,
            metadata: None,
            registry_id: None,
        };
        let out_default = format_edit_result(&base, &p, std::slice::from_ref(&img));
        assert!(
            out_default.contains("/tmp/image_edit_00001_.png"),
            "unexpected: {out_default}"
        );
        assert!(
            out_default.contains("Qwen Image 2.1"),
            "unexpected: {out_default}"
        );
        assert!(
            out_default.contains("size: 1200x1600"),
            "expected predetermined size label: {out_default}"
        );
        assert!(
            out_default.contains("change shirt to blue"),
            "unexpected: {out_default}"
        );

        p.width = 1600;
        p.height = 1200;
        p.negative_prompt = "blurry".into();
        p.crop_note = Some("canvas (<image1>) reframed without skewing.".into());
        let out_custom = format_edit_result(&base, &p, &[img]);
        assert!(
            out_custom.contains("size: 1600x1200"),
            "expected custom dimensions: {out_custom}"
        );
        assert!(
            out_custom.contains("note: canvas (<image1>) reframed without skewing."),
            "expected reframe note: {out_custom}"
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

    /*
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
    */

    /*
    #[tokio::test]
    async fn upload_image_streams_multipart_file_and_parses_server_name() {
        use axum::{Router, body::Bytes, http::HeaderMap, routing::post};
        use std::sync::{Arc, Mutex};

        let captured = Arc::new(Mutex::new((String::new(), Vec::<u8>::new())));
        let captured_srv = Arc::clone(&captured);

        let app = Router::new().route(
            "/api/upload/image",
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
    */

    // ── txt2img / img2img action tests ─────────────────────────────────────

    fn resolved_txt2img(prompt: &str) -> ResolvedTxt2Img {
        ResolvedTxt2Img {
            preset: ImagePreset::Krea2,
            unet_name: KREA2_DEFAULT_UNET.to_string(),
            clip_name: KREA2_DEFAULT_CLIP.to_string(),
            clip_type: "krea2".to_string(),
            vae_name: KREA2_DEFAULT_VAE.to_string(),
            latent_type: LatentType::Standard,
            prompt: prompt.into(),
            negative_prompt: String::new(),
            negative_mode: "zero_out".to_string(),
            slg: false,
            loras: Vec::new(),
            input_image: None,
            input_needs_resize: true,
            crop_note: None,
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
        let img = SavedMedia {
            node_id: String::new(),
            filename: "out.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/out.png")),
            download_error: None,
            metadata: None,
            registry_id: None,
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
        assert!(!Tool::SUBACTIONS.contains(&"moss_image"));

        assert!(Tool::DESCRIPTION.contains("`txt2img`"));
        assert!(Tool::DESCRIPTION.contains("`img2img`"));
        assert!(Tool::DESCRIPTION.contains("`preset`"));
        assert!(Tool::DESCRIPTION.contains("\"krea2\""));
        assert!(Tool::DESCRIPTION.contains("\"moss_image\""));
        assert!(Tool::DESCRIPTION.contains("clip_type"));
        assert!(Tool::DESCRIPTION.contains("negative_mode"));
        assert!(Tool::DESCRIPTION.contains("latent_type"));
        assert!(!Tool::DESCRIPTION.contains("`krea2`"));
        assert!(!Tool::DESCRIPTION.contains("krea2_img2img"));

        assert!(Tool::PARAM_HINT.contains("txt2img"));
        assert!(Tool::PARAM_HINT.contains("img2img"));
        assert!(Tool::PARAM_HINT.contains("preset=krea2|moss_image"));
        assert!(!Tool::PARAM_HINT.contains("krea2_img2img"));

        assert!(Tool::SHORT_SUMMARY.contains("txt2img"));
        assert!(Tool::SHORT_SUMMARY.contains("img2img"));
        assert!(Tool::SHORT_SUMMARY.contains("krea2"));
        assert!(Tool::SHORT_SUMMARY.contains("moss_image"));
    }

    // ── preset (krea2 / moss_image), flux2 latent & SLG tests ────────────────

    #[test]
    fn resolve_txt2img_params_moss_image_preset_defaults() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "a cinema marquee spelling \"MOSS\" at night"
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        assert_eq!(p.preset, ImagePreset::MossImage);
        assert_eq!(p.unet_name, MOSS_DEFAULT_UNET);
        assert_eq!(p.clip_name, MOSS_DEFAULT_CLIP);
        assert_eq!(p.clip_type, "moss_image");
        assert_eq!(p.vae_name, MOSS_DEFAULT_VAE);
        assert_eq!(p.latent_type, LatentType::Flux2);
        assert_eq!(p.negative_mode, "encode");
        assert_eq!(p.negative_prompt, MOSS_DEFAULT_NEGATIVE_PROMPT);
        assert!(!p.slg);
        assert!(p.loras.is_empty());
        assert_eq!((p.width, p.height), (1200, 1600));
        assert_eq!(p.steps, MOSS_DEFAULT_STEPS);
        assert_eq!(p.cfg, MOSS_DEFAULT_CFG);
        assert_eq!(p.sampler_name, MOSS_DEFAULT_SAMPLER);
        assert_eq!(p.scheduler, MOSS_DEFAULT_SCHEDULER);
        assert_eq!(p.denoise, MOSS_DEFAULT_DENOISE);
        assert_eq!(p.filename_prefix, MOSS_DEFAULT_FILENAME_PREFIX);
    }

    #[test]
    fn resolve_txt2img_params_moss_image_negative_prompt_override_and_clear() {
        // Explicit empty string clears the preset's default negative prompt.
        let cleared: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "a quiet cafe",
            "negative_prompt": ""
        }))
        .unwrap();
        assert_eq!(
            resolve_txt2img_params(&cleared).unwrap().negative_prompt,
            ""
        );

        // Explicit custom string overrides the preset's default negative prompt.
        let custom: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "a quiet cafe",
            "negative_prompt": "  blurry, text  "
        }))
        .unwrap();
        assert_eq!(
            resolve_txt2img_params(&custom).unwrap().negative_prompt,
            "blurry, text"
        );
    }

    #[test]
    fn resolve_txt2img_params_preset_aliases_and_config_default() {
        for alias in ["moss", "moss-image", "moss_image"] {
            let args: ImageGenArgs = serde_json::from_value(json!({
                "action": "txt2img",
                "preset": alias,
                "prompt": "lantern in rain"
            }))
            .unwrap();
            assert_eq!(
                resolve_txt2img_params(&args).unwrap().preset,
                ImagePreset::MossImage,
                "alias '{alias}' should resolve to MossImage"
            );
        }

        // Configured default preset is used when per-call `preset` is omitted.
        let no_preset: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "prompt": "lantern in rain"
        }))
        .unwrap();
        let p_cfg = resolve_txt2img_params_with_default(&no_preset, "moss_image").unwrap();
        assert_eq!(p_cfg.preset, ImagePreset::MossImage);
        assert_eq!(p_cfg.unet_name, MOSS_DEFAULT_UNET);

        // Explicit per-call `preset` overrides configured default.
        let explicit_krea: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "krea2",
            "prompt": "lantern in rain"
        }))
        .unwrap();
        let p_override = resolve_txt2img_params_with_default(&explicit_krea, "moss_image").unwrap();
        assert_eq!(p_override.preset, ImagePreset::Krea2);
        assert_eq!(p_override.unet_name, KREA2_DEFAULT_UNET);

        // Invalid configured default preset fails loudly.
        let err = resolve_txt2img_params_with_default(&no_preset, "unknown_model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown_model"), "unexpected: {err}");
    }

    #[test]
    fn resolve_dimensions_for_flux2_enforces_multiple_of_16() {
        // 3:4 and 4:3 under Flux2 produce exact 1200×1600 and 1600×1200.
        let p_3_4 = resolve_txt2img_params(
            &serde_json::from_value(json!({
                "action": "txt2img",
                "preset": "moss_image",
                "prompt": "portrait",
                "aspect_ratio": "3:4"
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!((p_3_4.width, p_3_4.height), (1200, 1600));
        let p_4_3 = resolve_txt2img_params(
            &serde_json::from_value(json!({
                "action": "txt2img",
                "preset": "moss_image",
                "prompt": "landscape",
                "aspect_ratio": "4:3"
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!((p_4_3.width, p_4_3.height), (1600, 1200));

        // 16:9 under Flux2 snaps to multiples of 16 (1840×1040 rather than 1848×1040).
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "wide street",
            "aspect_ratio": "16:9"
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        assert_eq!((p.width, p.height), (1840, 1040));
        assert_eq!(p.width % 16, 0);
        assert_eq!(p.height % 16, 0);

        // 9:16 mirrors 16:9.
        let portrait: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "tall tower",
            "aspect_ratio": "9:16"
        }))
        .unwrap();
        let pp = resolve_txt2img_params(&portrait).unwrap();
        assert_eq!((pp.width, pp.height), (1040, 1840));

        // Explicit non-multiple-of-16 dimensions snap cleanly to 16 for Flux2.
        let explicit: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "square test",
            "width": 1368,
            "height": 1000
        }))
        .unwrap();
        let pe = resolve_txt2img_params(&explicit).unwrap();
        assert_eq!(pe.width % 16, 0);
        assert_eq!(pe.height % 16, 0);
        assert_eq!((pe.width, pe.height), (1376, 1008));

        // Zero dimension is rejected for Flux2.
        let zero: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "bad size",
            "width": 0
        }))
        .unwrap();
        let err = resolve_txt2img_params(&zero).unwrap_err().to_string();
        assert!(err.contains("16"), "unexpected: {err}");
    }

    #[test]
    fn build_txt2img_graph_moss_image_uses_empty_flux2_latent_and_encoded_negative() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "cinematic neon alley",
            "seed": 166322442139145_u64
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // 9 nodes: UNET, CLIP, VAE, pos CLIPTextEncode, neg CLIPTextEncode,
        // EmptyFlux2LatentImage, KSampler, VAEDecode, SaveImage (no SLG).
        assert_eq!(obj.len(), 9);
        assert_eq!(obj["1"]["class_type"], "UNETLoader");
        assert_eq!(obj["1"]["inputs"]["unet_name"], MOSS_DEFAULT_UNET);
        assert_eq!(obj["2"]["class_type"], "CLIPLoader");
        assert_eq!(obj["2"]["inputs"]["clip_name"], MOSS_DEFAULT_CLIP);
        assert_eq!(obj["2"]["inputs"]["type"], "moss_image");
        assert_eq!(obj["3"]["class_type"], "VAELoader");
        assert_eq!(obj["3"]["inputs"]["vae_name"], MOSS_DEFAULT_VAE);
        assert_eq!(obj["4"]["class_type"], "CLIPTextEncode");
        assert_eq!(obj["4"]["inputs"]["text"], "cinematic neon alley");
        assert_eq!(obj["5"]["class_type"], "CLIPTextEncode");
        assert_eq!(obj["5"]["inputs"]["text"], MOSS_DEFAULT_NEGATIVE_PROMPT);
        assert_eq!(obj["6"]["class_type"], "EmptyFlux2LatentImage");
        assert_eq!(obj["6"]["inputs"]["width"], 1200);
        assert_eq!(obj["6"]["inputs"]["height"], 1600);
        assert_eq!(obj["6"]["inputs"]["batch_size"], 1);
        assert_eq!(obj["7"]["class_type"], "KSampler");
        assert_eq!(obj["7"]["inputs"]["model"], json!(["1", 0]));
        assert_eq!(obj["7"]["inputs"]["positive"], json!(["4", 0]));
        assert_eq!(obj["7"]["inputs"]["negative"], json!(["5", 0]));
        assert_eq!(obj["7"]["inputs"]["latent_image"], json!(["6", 0]));
        assert_eq!(obj["7"]["inputs"]["steps"], 25);
        assert_eq!(obj["7"]["inputs"]["cfg"], 2.5);
        assert_eq!(obj["7"]["inputs"]["sampler_name"], "er_sde");
        assert_eq!(obj["7"]["inputs"]["scheduler"], "simple");
        assert_eq!(obj["8"]["class_type"], "VAEDecode");
        assert_eq!(obj["9"]["class_type"], "SaveImage");
        assert_eq!(obj["9"]["inputs"]["filename_prefix"], "moss_image_t2i");
    }

    #[test]
    fn build_txt2img_graph_slg_wires_skip_layer_guidance_after_loras() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "editorial portrait",
            "slg": true,
            "loras": [{ "name": "moss_detail.safetensors", "strength": 0.6 }]
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        assert!(p.slg);
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // 11 nodes: 3 loaders + 1 LoRA + 1 SLG + pos + neg + flux2 latent + sampler + decode + save.
        assert_eq!(obj.len(), 11);
        assert_eq!(obj["4"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(obj["4"]["inputs"]["model"], json!(["1", 0]));
        assert_eq!(obj["5"]["class_type"], "SkipLayerGuidanceDiTSimple");
        assert_eq!(obj["5"]["inputs"]["model"], json!(["4", 0]));
        assert_eq!(obj["5"]["inputs"]["double_layers"], "");
        assert_eq!(obj["5"]["inputs"]["single_layers"], "22");
        assert_eq!(obj["5"]["inputs"]["start_percent"], 0.0);
        assert_eq!(obj["5"]["inputs"]["end_percent"], 0.5);
        assert_eq!(obj["9"]["class_type"], "KSampler");
        assert_eq!(obj["9"]["inputs"]["model"], json!(["5", 0]));
    }

    #[test]
    fn build_txt2img_graph_latent_type_override_works_on_both_presets() {
        let krea_flux2: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "krea2",
            "latent_type": "flux2",
            "prompt": "custom flux2 model"
        }))
        .unwrap();
        let g1 = build_txt2img_graph(&resolve_txt2img_params(&krea_flux2).unwrap());
        assert_eq!(g1["6"]["class_type"], "EmptyFlux2LatentImage");

        let moss_std: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "latent_type": "standard",
            "prompt": "custom standard latent"
        }))
        .unwrap();
        let g2 = build_txt2img_graph(&resolve_txt2img_params(&moss_std).unwrap());
        assert_eq!(g2["6"]["class_type"], "EmptyLatentImage");
    }

    #[test]
    fn resolve_img2img_params_moss_image_uses_moss_defaults_and_img2img_denoise() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "img2img",
            "preset": "moss_image",
            "prompt": "convert to evening tungsten lighting"
        }))
        .unwrap();
        let mut p = resolve_img2img_params(&args).unwrap();
        assert_eq!(p.preset, ImagePreset::MossImage);
        assert_eq!(p.denoise, MOSS_IMG2IMG_DEFAULT_DENOISE);
        assert_eq!(p.unet_name, MOSS_DEFAULT_UNET);
        assert_eq!(p.vae_name, MOSS_DEFAULT_VAE);
        assert_eq!(p.negative_mode, "encode");
        assert_eq!(p.negative_prompt, MOSS_DEFAULT_NEGATIVE_PROMPT);

        p.input_image = Some("photo.png".to_string());
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();
        assert_eq!(obj["6"]["class_type"], "LoadImage");
        assert_eq!(obj["7"]["class_type"], "ImageScale");
        assert_eq!(obj["7"]["inputs"]["upscale_method"], "lanczos");
        assert_eq!(obj["7"]["inputs"]["crop"], "center");
        assert_eq!(obj["7"]["inputs"]["width"], 1200);
        assert_eq!(obj["7"]["inputs"]["height"], 1600);
        assert_eq!(obj["8"]["class_type"], "VAEEncode");
        assert_eq!(obj["8"]["inputs"]["pixels"], json!(["7", 0]));
        assert_eq!(obj["8"]["inputs"]["vae"], json!(["3", 0]));
        assert_eq!(obj["9"]["class_type"], "KSampler");
        assert_eq!(obj["9"]["inputs"]["latent_image"], json!(["8", 0]));
        assert_eq!(obj["9"]["inputs"]["denoise"], MOSS_IMG2IMG_DEFAULT_DENOISE);
    }

    #[test]
    fn resolve_loras_moss_image_requires_explicit_lora_name_when_lora_true() {
        let bad: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "test",
            "lora": true
        }))
        .unwrap();
        let err = resolve_txt2img_params(&bad).unwrap_err().to_string();
        assert!(err.contains("moss_image"), "unexpected: {err}");
        assert!(err.contains("lora_name"), "unexpected: {err}");

        let ok: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "test",
            "lora_name": "moss_custom.safetensors",
            "lora_strength": 0.65
        }))
        .unwrap();
        let p = resolve_txt2img_params(&ok).unwrap();
        assert_eq!(p.loras.len(), 1);
        assert_eq!(p.loras[0].name, "moss_custom.safetensors");
        assert_eq!(p.loras[0].strength, 0.65);
    }

    #[test]
    fn format_txt2img_output_and_header_label_include_preset_and_slg() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "txt2img",
            "preset": "moss_image",
            "prompt": "rainy theatre marquee",
            "slg": true
        }))
        .unwrap();
        let p = resolve_txt2img_params(&args).unwrap();
        let queued = format_txt2img_queued(&p);
        assert!(queued.contains("  preset: moss_image"), "got: {queued}");
        assert!(queued.contains("  slg: on"), "got: {queued}");

        let base = Url::parse("http://localhost:8188").unwrap();
        let img = SavedMedia {
            node_id: String::new(),
            filename: "moss_image_t2i_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/moss_image_t2i_00001_.png")),
            download_error: None,
            metadata: None,
            registry_id: None,
        };
        let result = format_txt2img_result(&base, &p, &[img]);
        assert!(result.contains("  preset: moss_image"), "got: {result}");
        assert!(result.contains("  slg: on"), "got: {result}");
        assert!(
            result.contains(MOSS_DEFAULT_NEGATIVE_PROMPT),
            "got: {result}"
        );

        assert_eq!(
            Tool::header_label(&json!({
                "action": "txt2img",
                "preset": "moss_image",
                "prompt": "rainy theatre marquee"
            }))
            .as_deref(),
            Some("txt2img (moss_image) [rainy theatre marquee]")
        );
        assert_eq!(
            Tool::header_label(&json!({
                "action": "img2img",
                "preset": "krea2",
                "prompt": "make it sunny"
            }))
            .as_deref(),
            Some("img2img (krea2) [make it sunny]")
        );
    }

    // ── image-to-image (img2img) tests ───────────────────────────────────────

    #[test]
    fn build_txt2img_graph_img2img_uses_loadimage_lanczos_scale_and_vaeencode() {
        let mut p = resolved_txt2img("a woman with green eyes");
        p.input_image = Some("input.png".to_string());
        p.input_needs_resize = true;
        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        // No LoRA + resize → 11 nodes (loaders + text/zero + LoadImage/ImageScale/VAEEncode + sampler/decode/save).
        assert_eq!(obj.len(), 11);

        // LoadImage references the uploaded filename.
        assert_eq!(obj["6"]["class_type"], "LoadImage");
        assert_eq!(obj["6"]["inputs"]["image"], "input.png");

        // ImageScale scales with Lanczos-3 + center crop to target dimensions.
        assert_eq!(obj["7"]["class_type"], "ImageScale");
        assert_eq!(obj["7"]["inputs"]["image"], json!(["6", 0]));
        assert_eq!(obj["7"]["inputs"]["upscale_method"], "lanczos");
        assert_eq!(obj["7"]["inputs"]["crop"], "center");
        assert_eq!(obj["7"]["inputs"]["width"], 1200);
        assert_eq!(obj["7"]["inputs"]["height"], 1600);

        // VAEEncode feeds off ImageScale and the VAE loader.
        assert_eq!(obj["8"]["class_type"], "VAEEncode");
        assert_eq!(obj["8"]["inputs"]["pixels"], json!(["7", 0]));
        assert_eq!(obj["8"]["inputs"]["vae"], json!(["3", 0]));

        // KSampler reads the encoded latent (not an EmptyLatentImage).
        assert_eq!(obj["9"]["class_type"], "KSampler");
        assert_eq!(obj["9"]["inputs"]["latent_image"], json!(["8", 0]));

        // No EmptyLatentImage anywhere in the img2img graph.
        for node in obj.values() {
            assert_ne!(node["class_type"], "EmptyLatentImage");
        }

        // Exact-size input bypasses ImageScale completely for zero resampling loss.
        p.input_needs_resize = false;
        let g_exact = build_txt2img_graph(&p);
        let obj_exact = g_exact.as_object().unwrap();
        assert_eq!(obj_exact.len(), 10);
        assert_eq!(obj_exact["6"]["class_type"], "LoadImage");
        assert_eq!(obj_exact["7"]["class_type"], "VAEEncode");
        assert_eq!(obj_exact["7"]["inputs"]["pixels"], json!(["6", 0]));
        for node in obj_exact.values() {
            assert_ne!(node["class_type"], "ImageScale");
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

        // One LoRA + ImageScale → 12 nodes; LoRA at id "4" between UNET and CLIPTextEncode.
        assert_eq!(obj.len(), 12);
        assert_eq!(obj["4"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(obj["4"]["inputs"]["model"], json!(["1", 0]));

        // KSampler (id "10") reads the LoRA output and the encoded latent (id "9").
        assert_eq!(obj["10"]["inputs"]["model"], json!(["4", 0]));
        assert_eq!(obj["10"]["inputs"]["latent_image"], json!(["9", 0]));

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

    /*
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
    */

    #[test]
    fn format_txt2img_result_includes_details_and_lora_when_enabled() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_txt2img("a quiet alley");
        p.loras = vec![ResolvedLora {
            name: KREA2_DEFAULT_LORA.to_string(),
            strength: 0.8,
            trigger: KREA2_DEFAULT_LORA_TRIGGER.to_string(),
        }];
        let img = SavedMedia {
            node_id: String::new(),
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/Krea2_turbo_00001_.png")),
            download_error: None,
            metadata: None,
            registry_id: None,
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
        let img = SavedMedia {
            node_id: String::new(),
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/Krea2_turbo_00001_.png")),
            download_error: None,
            metadata: None,
            registry_id: None,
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

    /*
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
                "/api/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "krea2-prompt-1" })) }),
            )
            .route(
                "/api/history/krea2-prompt-1",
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
                "/api/view",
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
    */

    /*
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
                "/api/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "krea2-sync-1" })) }),
            )
            .route(
                "/api/history/krea2-sync-1",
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
                "/api/view",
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
    */

    /*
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
            "/api/prompt",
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
                "/api/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "krea2-fail-1" })) }),
            )
            .route(
                "/api/history/krea2-fail-1",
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
    */

    /*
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
                "/api/queue",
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
                "/api/interrupt",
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
    */

    /*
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
                "/api/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "edit-prompt-1" })) }),
            )
            .route(
                "/api/history/edit-prompt-1",
                get(|| async {
                    // Stay pending so the edit stays active until cancelled.
                    std::future::pending::<axum::Json<Value>>().await
                }),
            )
            .route(
                "/api/queue",
                post(|| async { axum::http::StatusCode::OK }).get(|| async {
                    axum::Json(json!({
                        "queue_running": [[0, "edit-prompt-1", {}, {}, []]],
                        "queue_pending": []
                    }))
                }),
            )
            .route(
                "/api/interrupt",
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
    */

    /*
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
    */

    /*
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
            &[SavedMedia {
                node_id: String::new(),
                filename: tmp_name.clone(),
                subfolder: String::new(),
                typ: "output".into(),
                local_path: Some(tmp_img.clone()),
                download_error: None,
                metadata: None,
            registry_id: None,
            }],
        );
        let got_last = resolve_input_image("", &ctx).await.unwrap();
        assert_eq!(got_last, InputImageSource::LocalUpload(tmp_img.clone()));

        let _ = std::fs::remove_file(&tmp_img);
        let _ = std::fs::remove_file(&tmp_txt);
    }
    */

    /*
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
                "/api/upload/image",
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
                "/api/prompt",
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
                "/api/history/pid-auto-1",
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
                "/api/view",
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
    */

    /*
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
            &[SavedMedia {
                node_id: String::new(),
                filename: "gen.png".into(),
                subfolder: String::new(),
                typ: "output".into(),
                local_path: Some(src_png.clone()),
                download_error: None,
                metadata: None,
            registry_id: None,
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
    */

    /*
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
    */

    /*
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
                "/api/upload/image",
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
                "/api/prompt",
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
                "/api/history/pid-multi-1",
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
                "/api/view",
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
    */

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

    /*
    #[tokio::test]
    async fn build_client_uses_comfyui_allow_private_and_sends_headers_only_to_configured_origin() {
        use crate::config::Config;
        use crate::tools::SessionToolState;
        use axum::{Router, http::HeaderMap, routing::get};
        use std::sync::{Arc, Mutex};

        let captured = Arc::new(Mutex::new((String::new(), String::new())));
        let captured_srv = Arc::clone(&captured);

        let app = Router::new().route(
            "/api/history/test",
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
            .get(crate::tools::comfyui::api_url(&base, "history/test").unwrap())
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
            "/api/history/test",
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
            .get(crate::tools::comfyui::api_url(&other_base, "history/test").unwrap())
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
    */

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

    #[tokio::test]
    async fn list_models_metadata_and_image_scope_isolation() {
        use axum::{Json, Router, extract::Path as AxumPath, routing::get};

        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("list_models", &map), &["action"]);
        map.insert("action".into(), json!("list_models"));
        assert_eq!(Tool::positional_keys("anything", &map), &[] as &[&str]);
        assert_eq!(
            Tool::header_label(&json!({ "action": "list_models" })).as_deref(),
            Some("list_models")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "list_models", "folder": "loras" })).as_deref(),
            Some("list_models [loras]")
        );

        let app = Router::new()
            .route(
                "/api/models",
                get(|| async { Json(json!(["diffusion_models", "loras", "checkpoints"])) }),
            )
            .route(
                "/api/models/{folder}",
                get(|AxumPath(folder): AxumPath<String>| async move {
                    match folder.as_str() {
                        "diffusion_models" => Json(json!([
                            "krea2/krea2_turbo_fp8_scaled.safetensors",
                            "moss_image/moss_image_sft_int8_convrot.safetensors",
                            "qwen_image/qwen_image_2.1_int8_convrot.safetensors",
                            "minimax_h3/minimax_h3_fl2va.safetensors"
                        ])),
                        "loras" => Json(json!([
                            "krea2/krea2_darkbrush.safetensors",
                            "minimax_h3/turbo.safetensors",
                            "yue2/ar_lora_inst_v3abc.safetensors"
                        ])),
                        "checkpoints" => Json(json!(["yue2/yue2_3b_int8_convrot.safetensors"])),
                        _ => Json(json!([])),
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = crate::config::Config::default();
        cfg.comfyui.server_url = format!("http://{addr}");
        cfg.comfyui.allow_private = true;
        let ctx = ToolContext {
            root: std::env::temp_dir(),
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 16_384,
        };

        let args: ImageGenArgs = crate::tools::parse_args(
            &json!({ "action": "list_models", "server_url": format!("http://{addr}") }),
            Tool::NAME,
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### krea2/ (2)"), "got:\n{out}");
        assert!(out.contains("### qwen_image/ (1)"), "got:\n{out}");
        assert!(out.contains("### moss_image/ (1)"), "got:\n{out}");
        assert!(!out.contains("minimax_h3/"), "video leaked:\n{out}");
        assert!(!out.contains("yue2/"), "audio leaked:\n{out}");

        handle.abort();
    }

    #[tokio::test]
    async fn run_img2img_and_edit_honor_predetermined_size_and_emit_crop_notes() {
        use axum::{
            Json, Router,
            routing::{get, post},
        };
        use std::sync::{Arc, Mutex};

        let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_post = captured.clone();

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(|_body: axum::body::Bytes| async {
                    Json(json!({ "name": "uploaded.png", "subfolder": "", "type": "input" }))
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: axum::body::Bytes| {
                    let cap = cap_post.clone();
                    async move {
                        let parsed: Value = serde_json::from_slice(&body).unwrap();
                        cap.lock().unwrap().push(parsed["prompt"].clone());
                        Json(json!({ "prompt_id": "p-img-1" }))
                    }
                }),
            )
            .route(
                "/api/history/p-img-1",
                get(|| async {
                    Json(json!({
                        "p-img-1": {
                            "status": { "completed": true, "status_str": "success" },
                            "outputs": {
                                "10": { "images": [{ "filename": "out.png", "subfolder": "", "type": "output" }] }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/view",
                get(|| async {
                    let mut buf = std::io::Cursor::new(Vec::new());
                    image::RgbImage::new(2, 2)
                        .write_to(&mut buf, image::ImageFormat::Png)
                        .unwrap();
                    ([(axum::http::header::CONTENT_TYPE, "image/png")], buf.into_inner())
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let ws = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let wide_png = ws.path().join("wide.png");
        image::RgbImage::new(1600, 900).save(&wide_png).unwrap();
        let exact_png = ws.path().join("exact.png");
        image::RgbImage::new(1200, 1600).save(&exact_png).unwrap();

        let mut cfg = crate::config::Config::default();
        cfg.comfyui.server_url = format!("http://{addr}");
        cfg.comfyui.allow_private = true;
        cfg.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        let ctx = ToolContext {
            root: ws.path().to_path_buf(),
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 16_384,
        };

        // 1. img2img with 16:9 input onto default 1200x1600 -> ImageScale(lanczos, center) + crop note.
        let args_crop: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "img2img",
                "prompt": "editorial portrait",
                "image": "wide.png"
            }),
            Tool::NAME,
        )
        .unwrap();
        let out_crop = Tool::execute(args_crop, &ctx).await.unwrap();
        assert!(out_crop.contains("size: 1200x1600"), "got:\n{out_crop}");
        assert!(out_crop.contains("center-cropping"), "got:\n{out_crop}");
        let g0 = captured.lock().unwrap()[0].clone();
        let scale_node = g0
            .as_object()
            .unwrap()
            .values()
            .find(|v| v["class_type"] == "ImageScale")
            .expect("expected ImageScale node for mismatched img2img");
        assert_eq!(scale_node["inputs"]["upscale_method"], "lanczos");
        assert_eq!(scale_node["inputs"]["crop"], "center");
        assert_eq!(scale_node["inputs"]["width"], 1200);
        assert_eq!(scale_node["inputs"]["height"], 1600);

        // 2. img2img with exact 1200x1600 input -> bypasses ImageScale, no crop note.
        let args_exact: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "img2img",
                "prompt": "editorial portrait",
                "image": "exact.png"
            }),
            Tool::NAME,
        )
        .unwrap();
        let out_exact = Tool::execute(args_exact, &ctx).await.unwrap();
        assert!(out_exact.contains("size: 1200x1600"), "got:\n{out_exact}");
        assert!(
            !out_exact.contains("note:"),
            "unexpected note:\n{out_exact}"
        );
        let g1 = captured.lock().unwrap()[1].clone();
        assert!(
            !g1.as_object()
                .unwrap()
                .values()
                .any(|v| v["class_type"] == "ImageScale"),
            "exact-size img2img must bypass ImageScale"
        );

        // 3. edit with 16:9 canvas onto default 1200x1600 -> uncropped canvas + EmptyLatentImage(1200x1600) + reframe note.
        let args_edit: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "edit",
                "prompt": "change lighting to golden hour",
                "image": "wide.png"
            }),
            Tool::NAME,
        )
        .unwrap();
        let out_edit = Tool::execute(args_edit, &ctx).await.unwrap();
        assert!(out_edit.contains("size: 1200x1600"), "got:\n{out_edit}");
        assert!(
            out_edit.contains("uncropped to Qwen Image 2.1"),
            "got:\n{out_edit}"
        );
        let g2 = captured.lock().unwrap()[2].clone();
        assert!(
            !g2.as_object()
                .unwrap()
                .values()
                .any(|v| v["class_type"] == "ImageScale"),
            "edit Option A must pass canvas uncropped"
        );
        assert_eq!(g2["8"]["class_type"], "EmptyLatentImage");
        assert_eq!(g2["8"]["inputs"]["width"], 1200);
        assert_eq!(g2["8"]["inputs"]["height"], 1600);

        handle.abort();
    }
}
