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
        check_comfy_node_exists, compute_resize_plan, download_server_input_image_bytes,
        format_list_models_label, format_prompt_label, format_prompt_label_str, format_saved_media,
        insert_lanczos_center_scale, list_models_for_scope, parse_aspect_ratio,
        probe_input_image_dims, random_seed, resolve_input_image, resolve_lora_specs, snap_dim,
        str_or_default, submit_with_bg_support, submit_with_bg_support_post_process,
        upload_image_png_bytes, upload_source,
    },
    segment::ops::{MaskStats, compute_mask_stats, refine_mask},
};
#[cfg(test)]
use crate::config::ComfyUiSettings;
use anyhow::{Context, Result, bail};
use image::{
    DynamicImage, GrayImage, ImageFormat, Luma, Rgb, RgbImage, RgbaImage,
    imageops::{self, FilterType},
};
use reqwest::Url;
#[cfg(test)]
use reqwest::header;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::io::Cursor;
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
/// Default denoise for the `inpaint` action. Higher than `img2img` because
/// `SetLatentNoiseMask` and pixel-exact compositing already isolate unmasked
/// regions; override with `denoise=` (`1.0` = full replacement inside the mask).
const KREA2_INPAINT_DEFAULT_DENOISE: f64 = 0.85;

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
const MOSS_INPAINT_DEFAULT_DENOISE: f64 = 0.85;
const MOSS_DEFAULT_FILENAME_PREFIX: &str = "moss_image_t2i";
const SLG_DEFAULT_DOUBLE_LAYERS: &str = "";
const SLG_DEFAULT_SINGLE_LAYERS: &str = "22";
const SLG_DEFAULT_START_PERCENT: f64 = 0.0;
const SLG_DEFAULT_END_PERCENT: f64 = 0.5;

// ── Inpaint defaults ─────────────────────────────────────────────────────────
/// Default morphological dilation (px) applied to the inpaint mask so the
/// diffusion model has a clean transition margin around tight segmentation edges.
const INPAINT_DEFAULT_MASK_DILATE: i32 = 8;
/// Default Gaussian feather sigma (px) applied to the inpaint mask for seamless
/// DifferentialDiffusion + pixel-space alpha compositing.
const INPAINT_DEFAULT_MASK_FEATHER: f32 = 6.0;
/// Default context expansion multiplier around the mask's tight bounding box in
/// `crop` mode so the diffusion model sees surrounding lighting and anatomy.
const INPAINT_DEFAULT_CONTEXT_PADDING: f32 = 2.0;
/// Minimum crop side length (px, clamped to input image bounds) so tiny masks
/// still carry enough surrounding visual context.
const INPAINT_MIN_CROP_SIDE: u32 = 256;
/// Target working pixel area (~1.05 MP) when upscaling localized crops so small
/// targets (e.g. eyes on 16×-downsampled FLUX.2 latents) receive rich detail.
const INPAINT_CROP_TARGET_AREA: f64 = 1024.0 * 1024.0;
/// Maximum automatic working pixel area (~1.92 MP, matching 1200×1600) so large
/// images do not OOM ComfyUI VRAM unless the caller requests larger explicit dims.
const INPAINT_MAX_WORK_AREA: f64 = (DEFAULT_WIDTH as f64) * (DEFAULT_HEIGHT as f64);
/// In `inpaint_mode="auto"`, switch to crop-and-stitch whenever the context-padded
/// crop covers less than 60% of the full image area.
const INPAINT_AUTO_CROP_MAX_AREA_RATIO: f64 = 0.60;

// ── Outpaint defaults ────────────────────────────────────────────────────────
/// Default denoise for `outpaint`: `1.0` so `SetLatentNoiseMask` generates the
/// newly padded border from full noise (the padded region is blurred edge fill,
/// not real image content to preserve).
const OUTPAINT_DEFAULT_DENOISE: f64 = 1.0;
/// Default inward feather band width (px) along expanded seams for seamless
/// `DifferentialDiffusion` + pixel-space alpha compositing.
const OUTPAINT_DEFAULT_MASK_FEATHER: f32 = 32.0;
/// Maximum allowed outpainted canvas side length (px).
const OUTPAINT_MAX_CANVAS_DIM: u32 = 8192;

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
    inpaint_denoise: f64,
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
    inpaint_denoise: KREA2_INPAINT_DEFAULT_DENOISE,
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
    inpaint_denoise: MOSS_INPAINT_DEFAULT_DENOISE,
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

/// Spatial strategy for the `inpaint` action.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum InpaintMode {
    /// Automatically choose `crop` when the context-padded mask crop covers
    /// less than 60% of the image area (giving small regions like eyes high
    /// latent resolution) and `full` for larger masks.
    #[default]
    Auto,
    /// Crop around the mask bounding box with `context_padding`, upscale to
    /// ~1 MP working resolution, inpaint, and stitch back onto the original.
    Crop,
    /// Inpaint across the full image frame (preserving the input aspect ratio)
    /// and composite masked pixels back onto the original image.
    Full,
}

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
    /// Mask-guided inpainting on an existing image: refines the mask locally,
    /// auto-crops localized regions for full latent resolution, runs ComfyUI
    /// `LoadImageMask(red) → SetLatentNoiseMask` (plus `DifferentialDiffusion`
    /// when soft), and composites masked pixels back onto the untouched
    /// original image so unmasked pixels remain bit-identical.
    #[serde(rename = "inpaint")]
    Inpaint,
    /// Outpaint (expand) an existing image's canvas outward by explicit pixel
    /// margins (`pad_left`/`pad_right`/`pad_top`/`pad_bottom`) or to a wider/
    /// taller `aspect_ratio` / `width`×`height`, using mirror+blurred border
    /// pre-fill, inward seam feathering on expanded edges only, ComfyUI
    /// `LoadImageMask(red) → SetLatentNoiseMask` + `DifferentialDiffusion`, and
    /// bit-exact stitching of the untouched original interior.
    #[serde(rename = "outpaint")]
    Outpaint,
    /// List installed image-generation models on ComfyUI (scoped to
    /// `[comfyui.model_prefixes].image` and grouped by model family prefix).
    #[serde(rename = "list_models")]
    ListModels,
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageGenArgs {
    /// The image_gen action to run (`edit`, `txt2img`, `img2img`, `inpaint`, `outpaint`, or `list_models`).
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
    // ── Inpaint-specific fields ─────────────────────────────────────────────
    /// Mask image for `inpaint` (required for `action="inpaint"`): accepts a
    /// session handle such as `"i#3"` (e.g. from `segment mask`), a local path,
    /// or a ComfyUI server filename. For grayscale/RGB masks, white (`255`) is
    /// the region to inpaint and black (`0`) is preserved untouched; for RGBA
    /// cutouts with transparency, the alpha channel is used automatically.
    #[serde(default)]
    mask: String,
    /// Morphological mask dilation in pixels for `inpaint` (positive expands
    /// the inpaint region outward for cleaner seams, negative erodes, `0`
    /// disables). Defaults to `8`.
    #[serde(default)]
    mask_dilate: Option<i32>,
    /// Gaussian feathering sigma in pixels for `inpaint` (smooths the mask
    /// boundary for `DifferentialDiffusion` and pixel-space alpha compositing;
    /// `0.0` disables for a hard edge). Defaults to `6.0`.
    #[serde(default)]
    mask_feather: Option<f32>,
    /// Invert the `inpaint` mask before dilation/feathering (e.g. turn a
    /// foreground subject mask into a background-inpaint mask). Defaults to `false`.
    #[serde(default)]
    invert_mask: Option<bool>,
    /// Spatial mode for `inpaint`: `"auto"` (default — crops localized masks
    /// for higher latent resolution, full-frame for large masks), `"crop"`, or
    /// `"full"`. Unmasked pixels outside the mask are always preserved
    /// bit-identically via pixel-space compositing onto the original image.
    #[serde(default)]
    inpaint_mode: Option<InpaintMode>,
    /// Context expansion multiplier around the mask's bounding box in `crop`
    /// mode so the model sees surrounding lighting, skin tone, and anatomy
    /// (clamped to `1.1..=6.0`, default `2.0`).
    #[serde(default)]
    context_padding: Option<f32>,
    // ── Outpaint-specific fields ────────────────────────────────────────────
    /// Pixels to expand the canvas on the left edge for `outpaint` (default `0`).
    /// Combine any of `pad_left`/`pad_right`/`pad_top`/`pad_bottom`, or omit
    /// them and pass a wider/taller `aspect_ratio` or `width`/`height`.
    #[serde(default)]
    pad_left: Option<u32>,
    /// Pixels to expand the canvas on the right edge for `outpaint` (default `0`).
    #[serde(default)]
    pad_right: Option<u32>,
    /// Pixels to expand the canvas on the top edge for `outpaint` (default `0`).
    #[serde(default)]
    pad_top: Option<u32>,
    /// Pixels to expand the canvas on the bottom edge for `outpaint` (default `0`).
    #[serde(default)]
    pad_bottom: Option<u32>,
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
    /// When set (`inpaint`), the ComfyUI server-side filename of the uploaded
    /// 3-channel RGB mask PNG, wired through `LoadImageMask(channel="red") →
    /// SetLatentNoiseMask`.
    mask_image: Option<String>,
    /// When `true` (`inpaint` with a soft/feathered mask on a server that
    /// provides `DifferentialDiffusion`), wraps `model_out` with
    /// `DifferentialDiffusion` before `KSampler` for seamless soft-mask blending.
    use_differential_diffusion: bool,
    /// Human-readable summary of the inpaint/outpaint strategy (crop/full/pad,
    /// work dims, feather, DifferentialDiffusion status) for display.
    inpaint_detail: Option<String>,
    /// Whether this masked workflow is `outpaint` (changes display headers/labels).
    is_outpaint: bool,
    /// Final stitched output dimensions (`(orig_w, orig_h)` or `(out_w, out_h)`)
    /// for `inpaint`/`outpaint`, where `width`×`height` holds ComfyUI's internal
    /// working resolution.
    output_dims: Option<(u32, u32)>,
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
        mask_image: None,
        use_differential_diffusion: false,
        inpaint_detail: None,
        is_outpaint: false,
        output_dims: None,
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

/// Resolve inpaint parameters from args, using an optional default preset name.
///
/// Validates that `mask` is provided and applies the preset's `inpaint_denoise`
/// default (`0.85`) when `denoise` is omitted. Working resolution, crop/full
/// mode, and uploaded filenames are populated at runtime in [`run_inpaint`].
fn resolve_inpaint_params_with_default(
    args: &ImageGenArgs,
    configured_preset: &str,
) -> Result<ResolvedTxt2Img> {
    if args.mask.trim().is_empty() {
        bail!(
            "A non-empty `mask` is required for `image_gen inpaint` (pass an `i#N` handle from `segment mask`, a local image path, or a ComfyUI filename)."
        );
    }
    let mut p = resolve_txt2img_params_with_default(args, configured_preset)?;
    if args.denoise.is_none() {
        p.denoise = p.preset.spec().inpaint_denoise;
    }
    p.input_needs_resize = false;
    Ok(p)
}

#[cfg(test)]
fn resolve_inpaint_params(args: &ImageGenArgs) -> Result<ResolvedTxt2Img> {
    resolve_inpaint_params_with_default(args, "")
}

/// Resolve outpaint parameters from args, using an optional default preset name.
///
/// Applies `OUTPAINT_DEFAULT_DENOISE` (`1.0`) when `denoise` is omitted so the
/// padded border generates from pure noise while unmasked pixels stay untouched.
fn resolve_outpaint_params_with_default(
    args: &ImageGenArgs,
    configured_preset: &str,
) -> Result<ResolvedTxt2Img> {
    let mut p = resolve_txt2img_params_with_default(args, configured_preset)?;
    if args.denoise.is_none() {
        p.denoise = OUTPAINT_DEFAULT_DENOISE;
    }
    p.input_needs_resize = false;
    p.is_outpaint = true;
    Ok(p)
}

#[cfg(test)]
fn resolve_outpaint_params(args: &ImageGenArgs) -> Result<ResolvedTxt2Img> {
    resolve_outpaint_params_with_default(args, "")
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

    if p.use_differential_diffusion {
        let diff_id = new_id();
        graph.insert(
            diff_id.clone(),
            json!({
                "class_type": "DifferentialDiffusion",
                "inputs": {
                    "model": model_out
                }
            }),
        );
        model_out = json!([diff_id, 0]);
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
            if let Some(mask_filename) = &p.mask_image {
                let load_mask_id = new_id();
                graph.insert(
                    load_mask_id.clone(),
                    json!({
                        "class_type": "LoadImageMask",
                        "inputs": {
                            "image": mask_filename,
                            "channel": "red"
                        }
                    }),
                );
                let noise_mask_id = new_id();
                graph.insert(
                    noise_mask_id.clone(),
                    json!({
                        "class_type": "SetLatentNoiseMask",
                        "inputs": {
                            "samples": [encode_id, 0],
                            "mask": [load_mask_id, 0]
                        }
                    }),
                );
                json!([noise_mask_id, 0])
            } else {
                json!([encode_id, 0])
            }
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

// ── Inpaint preparation, crop-and-stitch, and execution ──────────────────────

/// Pixel rectangle within the original input image sent to ComfyUI for inpainting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CropRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// Prepared local image/mask buffers and crop geometry for an `inpaint` run.
struct PreparedInpaint {
    orig_image: RgbaImage,
    stitch_mask: GrayImage,
    crop_rect: CropRect,
    used_crop: bool,
    work_dims: (u32, u32),
    work_image_png: Vec<u8>,
    work_mask_soft: GrayImage,
    is_soft_mask: bool,
    coverage_pct: f32,
    dilate: i32,
    feather: f32,
    inverted: bool,
}

/// Extract a single-channel grayscale mask from an uploaded mask image:
/// - If the image carries a non-opaque alpha channel (e.g. an RGBA cutout from
///   `image_ops background` or `segment cutout`), use its alpha channel.
/// - Otherwise (opaque grayscale/RGB PNG such as `segment mask` output), use
///   luma (`255` = white = inpaint region, `0` = black = preserve).
fn extract_mask_gray(img: &DynamicImage) -> GrayImage {
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        if rgba.pixels().any(|p| p[3] < 255) {
            let (w, h) = rgba.dimensions();
            let raw: Vec<u8> = rgba.pixels().map(|p| p[3]).collect();
            return GrayImage::from_raw(w, h, raw).unwrap_or_else(|| GrayImage::new(w, h));
        }
    }
    img.to_luma8()
}

/// Normalize, resize to `(target_w, target_h)`, optionally invert, dilate, and
/// feather a raw mask image. Returns the refined full-resolution mask and its
/// statistics, failing fast when the resulting mask is completely empty.
fn build_inpaint_mask(
    raw_mask: &DynamicImage,
    target_w: u32,
    target_h: u32,
    dilate: i32,
    feather: f32,
    invert: bool,
) -> Result<(GrayImage, MaskStats)> {
    let mut gray = extract_mask_gray(raw_mask);
    if gray.width() != target_w || gray.height() != target_h {
        gray = imageops::resize(&gray, target_w, target_h, FilterType::Triangle);
    }
    // Invert BEFORE dilation/feathering so `mask_dilate > 0` always expands the
    // inpaint region outward regardless of `invert_mask`.
    if invert {
        for px in gray.as_flat_samples_mut().samples {
            *px = 255u8.saturating_sub(*px);
        }
    }
    let refined = refine_mask(&gray, dilate, feather, false);
    let stats = compute_mask_stats(&refined);
    if stats.tight_bbox.is_none() {
        bail!(
            "Inpaint mask is completely empty (0 pixels selected after refinement). Check the mask image or `invert_mask`."
        );
    }
    Ok((refined, stats))
}

/// Compute the crop rectangle (full frame or context-padded mask crop) and
/// aligned ComfyUI working resolution `(work_w, work_h)`.
#[allow(clippy::too_many_arguments)]
fn plan_inpaint_geometry(
    img_w: u32,
    img_h: u32,
    tight_bbox: [u32; 4],
    mode: InpaintMode,
    context_padding: f32,
    latent_type: LatentType,
    explicit_width: Option<u32>,
    explicit_height: Option<u32>,
) -> Result<(CropRect, bool, (u32, u32))> {
    if img_w == 0 || img_h == 0 {
        bail!("Input image has zero dimensions ({img_w}x{img_h}).");
    }
    let align = match latent_type {
        LatentType::Standard => 8,
        LatentType::Flux2 => 16,
    };

    let [x1, y1, x2, y2] = tight_bbox;
    let bw = x2.saturating_sub(x1).max(1);
    let bh = y2.saturating_sub(y1).max(1);
    let pad_factor = if context_padding.is_finite() {
        context_padding.clamp(1.1, 6.0)
    } else {
        INPAINT_DEFAULT_CONTEXT_PADDING
    };

    let crop_w = ((bw as f32 * pad_factor).round() as u32)
        .max(bw.saturating_add(128))
        .max(INPAINT_MIN_CROP_SIDE)
        .min(img_w);
    let crop_h = ((bh as f32 * pad_factor).round() as u32)
        .max(bh.saturating_add(128))
        .max(INPAINT_MIN_CROP_SIDE)
        .min(img_h);

    let cx = x1 + bw / 2;
    let cy = y1 + bh / 2;
    let crop_x = cx.saturating_sub(crop_w / 2).min(img_w - crop_w);
    let crop_y = cy.saturating_sub(crop_h / 2).min(img_h - crop_h);
    let candidate = CropRect {
        x: crop_x,
        y: crop_y,
        width: crop_w,
        height: crop_h,
    };

    let used_crop = match mode {
        InpaintMode::Crop => true,
        InpaintMode::Full => false,
        InpaintMode::Auto => {
            let cand_area = (candidate.width as f64) * (candidate.height as f64);
            let img_area = (img_w as f64) * (img_h as f64);
            cand_area < img_area * INPAINT_AUTO_CROP_MAX_AREA_RATIO
        }
    };

    let crop_rect = if used_crop {
        candidate
    } else {
        CropRect {
            x: 0,
            y: 0,
            width: img_w,
            height: img_h,
        }
    };

    let work_dims = match (explicit_width, explicit_height) {
        (Some(w), Some(h)) => {
            if !(64..=4096).contains(&w) || !(64..=4096).contains(&h) {
                bail!("Invalid inpaint working dimensions {w}x{h} (expected 64..=4096).");
            }
            (snap_dim(f64::from(w), align), snap_dim(f64::from(h), align))
        }
        (Some(w), None) => {
            if !(64..=4096).contains(&w) {
                bail!("Invalid inpaint working width {w} (expected 64..=4096).");
            }
            let ratio = f64::from(crop_rect.height) / f64::from(crop_rect.width);
            let h = (f64::from(w) * ratio).clamp(64.0, 4096.0);
            (snap_dim(f64::from(w), align), snap_dim(h, align))
        }
        (None, Some(h)) => {
            if !(64..=4096).contains(&h) {
                bail!("Invalid inpaint working height {h} (expected 64..=4096).");
            }
            let ratio = f64::from(crop_rect.width) / f64::from(crop_rect.height);
            let w = (f64::from(h) * ratio).clamp(64.0, 4096.0);
            (snap_dim(w, align), snap_dim(f64::from(h), align))
        }
        (None, None) => {
            let crop_area = f64::from(crop_rect.width) * f64::from(crop_rect.height);
            if used_crop {
                let target_area = crop_area.clamp(INPAINT_CROP_TARGET_AREA, INPAINT_MAX_WORK_AREA);
                let scale = (target_area / crop_area).sqrt();
                let w = (f64::from(crop_rect.width) * scale).clamp(64.0, 4096.0);
                let h = (f64::from(crop_rect.height) * scale).clamp(64.0, 4096.0);
                (snap_dim(w, align), snap_dim(h, align))
            } else if crop_area <= INPAINT_MAX_WORK_AREA {
                (
                    snap_dim(f64::from(crop_rect.width.clamp(64, 4096)), align),
                    snap_dim(f64::from(crop_rect.height.clamp(64, 4096)), align),
                )
            } else {
                let scale = (INPAINT_MAX_WORK_AREA / crop_area).sqrt();
                let w = (f64::from(crop_rect.width) * scale).clamp(64.0, 4096.0);
                let h = (f64::from(crop_rect.height) * scale).clamp(64.0, 4096.0);
                (snap_dim(w, align), snap_dim(h, align))
            }
        }
    };

    Ok((crop_rect, used_crop, work_dims))
}

/// Encode an RGB image buffer as in-memory PNG bytes for ComfyUI upload.
fn encode_rgb_png(img: &RgbImage) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .context("Failed to encode PNG bytes for ComfyUI upload")?;
    Ok(buf.into_inner())
}

/// Encode a grayscale mask as a 3-channel RGB PNG (`R == G == B == mask`) so
/// ComfyUI's `LoadImageMask(channel="red")` always finds `'R'` in PIL bands
/// (1-channel `L` PNGs lack an `'R'` band and silently yield an all-zero mask).
fn encode_mask_as_rgb_png(mask: &GrayImage, binarize: bool) -> Result<Vec<u8>> {
    let (w, h) = mask.dimensions();
    let mut rgb = RgbImage::new(w, h);
    for (x, y, Luma([v])) in mask.enumerate_pixels() {
        let out = if binarize {
            if *v > 0 { 255 } else { 0 }
        } else {
            *v
        };
        rgb.put_pixel(x, y, Rgb([out, out, out]));
    }
    encode_rgb_png(&rgb)
}

/// Prepare original image, refined full-res stitch mask, crop/full working PNG
/// bytes, and working mask for an `inpaint` run.
#[allow(clippy::too_many_arguments)]
fn prepare_inpaint_inputs(
    image_bytes: &[u8],
    mask_bytes: &[u8],
    dilate: i32,
    feather: f32,
    invert: bool,
    mode: InpaintMode,
    context_padding: f32,
    latent_type: LatentType,
    explicit_width: Option<u32>,
    explicit_height: Option<u32>,
) -> Result<PreparedInpaint> {
    let orig_dyn = image::load_from_memory(image_bytes)
        .context("Failed to decode input image for `image_gen inpaint`")?;
    let mask_dyn = image::load_from_memory(mask_bytes)
        .context("Failed to decode mask image for `image_gen inpaint`")?;
    let orig_image = orig_dyn.to_rgba8();
    let (img_w, img_h) = orig_image.dimensions();

    let (stitch_mask, stats) =
        build_inpaint_mask(&mask_dyn, img_w, img_h, dilate, feather, invert)?;
    let tight_bbox = stats
        .tight_bbox
        .ok_or_else(|| anyhow::anyhow!("Inpaint mask is empty."))?;

    let (crop_rect, used_crop, work_dims) = plan_inpaint_geometry(
        img_w,
        img_h,
        tight_bbox,
        mode,
        context_padding,
        latent_type,
        explicit_width,
        explicit_height,
    )?;

    let cropped_rgba = imageops::crop_imm(
        &orig_image,
        crop_rect.x,
        crop_rect.y,
        crop_rect.width,
        crop_rect.height,
    )
    .to_image();
    let cropped_rgb = DynamicImage::ImageRgba8(cropped_rgba).to_rgb8();
    let work_rgb = if cropped_rgb.dimensions() == work_dims {
        cropped_rgb
    } else {
        imageops::resize(&cropped_rgb, work_dims.0, work_dims.1, FilterType::Lanczos3)
    };
    let work_image_png = encode_rgb_png(&work_rgb)?;

    let cropped_mask = imageops::crop_imm(
        &stitch_mask,
        crop_rect.x,
        crop_rect.y,
        crop_rect.width,
        crop_rect.height,
    )
    .to_image();
    let work_mask_soft = if cropped_mask.dimensions() == work_dims {
        cropped_mask
    } else {
        imageops::resize(
            &cropped_mask,
            work_dims.0,
            work_dims.1,
            FilterType::Triangle,
        )
    };
    let is_soft_mask = work_mask_soft.as_raw().iter().any(|&v| v > 0 && v < 255);

    Ok(PreparedInpaint {
        orig_image,
        stitch_mask,
        crop_rect,
        used_crop,
        work_dims,
        work_image_png,
        work_mask_soft,
        is_soft_mask,
        coverage_pct: stats.coverage_pct,
        dilate,
        feather,
        inverted: invert,
    })
}

/// Composite an inpainted patch back onto `orig` using `stitch_mask` over
/// `crop_rect`. Every pixel outside `crop_rect` or where `stitch_mask == 0` is
/// preserved bit-identically from `orig` (zero VAE round-trip drift).
fn stitch_inpaint_image(
    orig: &RgbaImage,
    inpainted: &DynamicImage,
    crop_rect: CropRect,
    stitch_mask: &GrayImage,
) -> Result<RgbaImage> {
    if stitch_mask.dimensions() != orig.dimensions() {
        bail!(
            "Stitch mask dimensions ({}x{}) do not match original image ({}x{}).",
            stitch_mask.width(),
            stitch_mask.height(),
            orig.width(),
            orig.height()
        );
    }
    let patch_rgba = inpainted.to_rgba8();
    let patch = if patch_rgba.dimensions() == (crop_rect.width, crop_rect.height) {
        patch_rgba
    } else {
        imageops::resize(
            &patch_rgba,
            crop_rect.width,
            crop_rect.height,
            FilterType::Lanczos3,
        )
    };

    let mut out = orig.clone();
    for ly in 0..crop_rect.height {
        let gy = crop_rect.y + ly;
        for lx in 0..crop_rect.width {
            let gx = crop_rect.x + lx;
            let m = stitch_mask.get_pixel(gx, gy)[0];
            if m == 0 {
                continue;
            }
            let inp = patch.get_pixel(lx, ly);
            let dst = out.get_pixel_mut(gx, gy);
            if m == 255 {
                dst[0] = inp[0];
                dst[1] = inp[1];
                dst[2] = inp[2];
                dst[3] = 255;
            } else {
                let a = f32::from(m) / 255.0;
                let inv = 1.0 - a;
                for c in 0..3 {
                    dst[c] = (f32::from(inp[c]) * a + f32::from(dst[c]) * inv)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                dst[3] = (255.0 * a + f32::from(dst[3]) * inv)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(out)
}

/// Save a stitched inpaint output as RGB PNG when fully opaque (matching
/// ComfyUI's PNG output) or RGBA PNG if the original contained transparency.
fn save_stitched_png(img: &RgbaImage, dest: &std::path::Path) -> Result<()> {
    let is_opaque = img.pixels().all(|p| p[3] == 255);
    if is_opaque {
        let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        DynamicImage::ImageRgb8(rgb)
            .save_with_format(dest, ImageFormat::Png)
            .with_context(|| format!("Failed to write stitched PNG to {}", dest.display()))?;
    } else {
        DynamicImage::ImageRgba8(img.clone())
            .save_with_format(dest, ImageFormat::Png)
            .with_context(|| format!("Failed to write stitched RGBA PNG to {}", dest.display()))?;
    }
    Ok(())
}

/// Load raw image bytes from an [`InputImageSource`] (either reading a local
/// file or fetching from ComfyUI's `input/` folder).
async fn load_source_bytes(
    client: &reqwest::Client,
    base: &Url,
    source: &InputImageSource,
    timeout_secs: u64,
) -> Result<Vec<u8>> {
    match source {
        InputImageSource::LocalUpload(path) => tokio::fs::read(path)
            .await
            .with_context(|| format!("Failed to read local image '{}'", path.display())),
        InputImageSource::ServerFilename(name) => {
            download_server_input_image_bytes(client, base, name, timeout_secs).await
        }
    }
}

/// Run the mask-guided `inpaint` action.
///
/// Refines the mask locally (invert/dilate/feather), selects crop-and-stitch
/// or full-frame mode, uploads aligned RGB PNGs for both image and mask, wires
/// `LoadImageMask(channel="red") → SetLatentNoiseMask` (plus
/// `DifferentialDiffusion` for soft masks when supported), and stitches the
/// downloaded output back onto the original image pixel-identically outside
/// the mask before registering/displaying the result.
async fn run_inpaint(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut params = resolve_inpaint_params_with_default(args, &ctx.config.comfyui.image_preset)?;

    // Resolve both image and mask before connecting to ComfyUI so invalid
    // selectors or missing files fail fast.
    let img_source = resolve_input_image(&args.image, ctx).await?;
    let mask_source = resolve_input_image(&args.mask, ctx).await?;
    let parent_image_id = match &img_source {
        InputImageSource::LocalUpload(p) => {
            ctx.attachments.as_deref().and_then(|r| r.id_for_path(p))
        }
        InputImageSource::ServerFilename(_) => None,
    };
    let display_input = match &img_source {
        InputImageSource::LocalUpload(p) => p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string(),
        InputImageSource::ServerFilename(s) => s.clone(),
    };
    let display_mask = match &mask_source {
        InputImageSource::LocalUpload(p) => p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mask")
            .to_string(),
        InputImageSource::ServerFilename(s) => s.clone(),
    };

    let timeouts = ComfyTimeouts::for_images(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    let image_bytes = load_source_bytes(&client, &base, &img_source, timeouts.request_secs).await?;
    let mask_bytes = load_source_bytes(&client, &base, &mask_source, timeouts.request_secs).await?;

    let dilate = args.mask_dilate.unwrap_or(INPAINT_DEFAULT_MASK_DILATE);
    let feather = args.mask_feather.unwrap_or(INPAINT_DEFAULT_MASK_FEATHER);
    let invert = args.invert_mask.unwrap_or(false);
    let mode = args.inpaint_mode.unwrap_or_default();
    let context_padding = args
        .context_padding
        .unwrap_or(INPAINT_DEFAULT_CONTEXT_PADDING);
    let latent_type = params.latent_type;
    let explicit_width = args.width;
    let explicit_height = args.height;

    let prepared = tokio::task::spawn_blocking(move || {
        prepare_inpaint_inputs(
            &image_bytes,
            &mask_bytes,
            dilate,
            feather,
            invert,
            mode,
            context_padding,
            latent_type,
            explicit_width,
            explicit_height,
        )
    })
    .await
    .map_err(|e| anyhow::anyhow!("Inpaint preparation task panicked: {e}"))??;

    // Probe DifferentialDiffusion when the mask has soft/feathered edges so
    // ComfyUI blends smoothly instead of linear-blending ghosted halos. When
    // absent, upload a binary mask to SetLatentNoiseMask while still using the
    // soft feathered mask for pixel-space compositing.
    let use_diff_diff = if prepared.is_soft_mask {
        check_comfy_node_exists(
            &client,
            &base,
            "DifferentialDiffusion",
            timeouts.request_secs,
        )
        .await
    } else {
        false
    };

    let work_mask_for_upload = prepared.work_mask_soft.clone();
    let binarize_for_comfy = prepared.is_soft_mask && !use_diff_diff;
    let work_mask_png = tokio::task::spawn_blocking(move || {
        encode_mask_as_rgb_png(&work_mask_for_upload, binarize_for_comfy)
    })
    .await
    .map_err(|e| anyhow::anyhow!("Inpaint mask encoding task panicked: {e}"))??;

    let upload_img_name = format!("archon_inpaint_img_{}.png", params.seed);
    let upload_mask_name = format!("archon_inpaint_mask_{}.png", params.seed);
    let server_img = upload_image_png_bytes(
        &client,
        &base,
        &upload_img_name,
        prepared.work_image_png,
        timeouts.request_secs,
    )
    .await?;
    let server_mask = upload_image_png_bytes(
        &client,
        &base,
        &upload_mask_name,
        work_mask_png,
        timeouts.request_secs,
    )
    .await?;

    let (orig_w, orig_h) = prepared.orig_image.dimensions();
    params.width = prepared.work_dims.0;
    params.height = prepared.work_dims.1;
    params.output_dims = Some((orig_w, orig_h));
    params.input_image = Some(server_img);
    params.mask_image = Some(server_mask);
    params.input_needs_resize = false;
    params.use_differential_diffusion = use_diff_diff;

    let mode_str = if prepared.used_crop {
        format!(
            "crop ({}x{} @ ({},{}) -> work {}x{})",
            prepared.crop_rect.width,
            prepared.crop_rect.height,
            prepared.crop_rect.x,
            prepared.crop_rect.y,
            prepared.work_dims.0,
            prepared.work_dims.1
        )
    } else {
        format!(
            "full ({orig_w}x{orig_h} -> work {}x{})",
            prepared.work_dims.0, prepared.work_dims.1
        )
    };
    let mut detail = format!(
        "{mode_str}, mask={display_mask} ({:.2}% cov, dilate={}px, feather={:.1}px",
        prepared.coverage_pct, prepared.dilate, prepared.feather
    );
    if prepared.inverted {
        detail.push_str(", inverted");
    }
    if use_diff_diff {
        detail.push_str(", diff_diff=on");
    }
    detail.push(')');
    params.inpaint_detail = Some(detail);

    // Build graph while `params.input_image` / `params.mask_image` hold the
    // uploaded server filenames, then display friendly input names in summary.
    let graph = build_txt2img_graph(&params);
    params.input_image = Some(display_input);

    let action_tag = format!("inpaint ({})", params.preset.name());
    let label = format_prompt_label_str(&action_tag, &params.prompt);
    let queued_summary = format_txt2img_queued(&params);
    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);

    let orig_for_stitch = prepared.orig_image;
    let mask_for_stitch = prepared.stitch_mask;
    let crop_rect = prepared.crop_rect;

    submit_with_bg_support_post_process(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "image_gen:inpaint",
            label,
            queued_header: "Inpaint generation",
            queued_summary,
            completion_notice: "The inpainted image will appear in chat automatically once rendering and compositing finish.",
            output_dir,
            output_keys: IMAGE_OUTPUT_KEYS,
            media_noun: "image",
            record_last_image: true,
            parent_image_id,
        },
        Some(move |media: &mut [SavedMedia]| -> Result<()> {
            for item in media.iter() {
                if let Some(local_path) = &item.local_path {
                    let rendered = image::open(local_path).with_context(|| {
                        format!(
                            "Failed to open downloaded inpaint output '{}' for stitching",
                            local_path.display()
                        )
                    })?;
                    let stitched = stitch_inpaint_image(
                        &orig_for_stitch,
                        &rendered,
                        crop_rect,
                        &mask_for_stitch,
                    )?;
                    save_stitched_png(&stitched, local_path)?;
                }
            }
            Ok(())
        }),
        move |base, poll| Ok(format_txt2img_result(base, &params, &poll.media)),
    )
    .await
}

// ── Outpaint preparation and execution ───────────────────────────────────────

/// Directional pixel margins added around an input image during `outpaint`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutpaintPadding {
    left: u32,
    right: u32,
    top: u32,
    bottom: u32,
}

impl OutpaintPadding {
    fn is_empty(self) -> bool {
        self.left == 0 && self.right == 0 && self.top == 0 && self.bottom == 0
    }
}

/// Prepared local buffers and geometry for an `outpaint` run.
struct PreparedOutpaint {
    /// Padded canvas holding the untouched original image at `(pad.left, pad.top)`
    /// and mirror+blurred border filler outside (used as base for stitching).
    canvas_rgba: RgbaImage,
    /// Full-resolution `(out_w, out_h)` stitch mask (`255` outside original,
    /// smoothstep inward ramp on expanded edges only, `0` in original interior).
    stitch_mask: GrayImage,
    padding: OutpaintPadding,
    out_dims: (u32, u32),
    work_dims: (u32, u32),
    work_image_png: Vec<u8>,
    work_mask_soft: GrayImage,
    is_soft_mask: bool,
    feather_px: u32,
}

/// Resolved outpaint canvas geometry and aligned ComfyUI working dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutpaintGeometry {
    padding: OutpaintPadding,
    out_dims: (u32, u32),
    work_dims: (u32, u32),
}

/// Resolve outward padding margins and aligned ComfyUI working dimensions for
/// `outpaint` from explicit `pad_*` margins, a target `aspect_ratio`, or target
/// `width`/`height` dimensions.
#[allow(clippy::too_many_arguments)]
fn plan_outpaint_geometry(
    img_w: u32,
    img_h: u32,
    pad_left: Option<u32>,
    pad_right: Option<u32>,
    pad_top: Option<u32>,
    pad_bottom: Option<u32>,
    aspect_ratio: &str,
    target_width: Option<u32>,
    target_height: Option<u32>,
    latent_type: LatentType,
) -> Result<OutpaintGeometry> {
    if img_w == 0 || img_h == 0 {
        bail!("Input image has zero dimensions ({img_w}x{img_h}).");
    }
    let align = match latent_type {
        LatentType::Standard => 8,
        LatentType::Flux2 => 16,
    };

    let explicit_pad = OutpaintPadding {
        left: pad_left.unwrap_or(0),
        right: pad_right.unwrap_or(0),
        top: pad_top.unwrap_or(0),
        bottom: pad_bottom.unwrap_or(0),
    };

    let padding = if !explicit_pad.is_empty() {
        explicit_pad
    } else if !aspect_ratio.trim().is_empty() {
        let target_ratio = parse_aspect_ratio(aspect_ratio).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid `aspect_ratio` '{aspect_ratio}'. Expected e.g. \"16:9\", \"4:3\", \"1:1\", or a positive number."
            )
        })?;
        let cur_ratio = f64::from(img_w) / f64::from(img_h);
        if (target_ratio - cur_ratio).abs() / cur_ratio < 0.002 {
            bail!(
                "Input image ({img_w}x{img_h}) already matches aspect_ratio '{aspect_ratio}'. Pass explicit `pad_left`/`pad_right`/`pad_top`/`pad_bottom` or a different `aspect_ratio` to expand the canvas."
            );
        }
        if target_ratio > cur_ratio {
            let out_w = (f64::from(img_h) * target_ratio)
                .round()
                .max(f64::from(img_w)) as u32;
            let extra = out_w.saturating_sub(img_w);
            OutpaintPadding {
                left: extra / 2,
                right: extra - extra / 2,
                top: 0,
                bottom: 0,
            }
        } else {
            let out_h = (f64::from(img_w) / target_ratio)
                .round()
                .max(f64::from(img_h)) as u32;
            let extra = out_h.saturating_sub(img_h);
            OutpaintPadding {
                left: 0,
                right: 0,
                top: extra / 2,
                bottom: extra - extra / 2,
            }
        }
    } else if target_width.is_some() || target_height.is_some() {
        let tw = target_width.unwrap_or(img_w);
        let th = target_height.unwrap_or(img_h);
        if tw < img_w || th < img_h {
            bail!(
                "image_gen outpaint only expands the canvas: target {tw}x{th} must be >= input {img_w}x{img_h}."
            );
        }
        let extra_w = tw - img_w;
        let extra_h = th - img_h;
        OutpaintPadding {
            left: extra_w / 2,
            right: extra_w - extra_w / 2,
            top: extra_h / 2,
            bottom: extra_h - extra_h / 2,
        }
    } else {
        bail!(
            "image_gen outpaint requires an expansion target: pass `pad_left`/`pad_right`/`pad_top`/`pad_bottom`, a wider/taller `aspect_ratio`, or target `width`/`height` larger than the input ({img_w}x{img_h})."
        );
    };

    if padding.is_empty() {
        bail!(
            "image_gen outpaint expansion is 0 pixels (input is already {img_w}x{img_h}). Increase padding, `aspect_ratio`, or `width`/`height`."
        );
    }

    let out_w = img_w
        .checked_add(padding.left)
        .and_then(|v| v.checked_add(padding.right))
        .ok_or_else(|| anyhow::anyhow!("Outpaint canvas width overflow"))?;
    let out_h = img_h
        .checked_add(padding.top)
        .and_then(|v| v.checked_add(padding.bottom))
        .ok_or_else(|| anyhow::anyhow!("Outpaint canvas height overflow"))?;

    if out_w > OUTPAINT_MAX_CANVAS_DIM || out_h > OUTPAINT_MAX_CANVAS_DIM {
        bail!(
            "Outpaint canvas {out_w}x{out_h} exceeds maximum supported dimension ({OUTPAINT_MAX_CANVAS_DIM}px)."
        );
    }

    let out_area = f64::from(out_w) * f64::from(out_h);
    let work_dims = if out_area <= INPAINT_MAX_WORK_AREA {
        (
            snap_dim(f64::from(out_w.clamp(64, 4096)), align),
            snap_dim(f64::from(out_h.clamp(64, 4096)), align),
        )
    } else {
        let scale = (INPAINT_MAX_WORK_AREA / out_area).sqrt();
        let w = (f64::from(out_w) * scale).clamp(64.0, 4096.0);
        let h = (f64::from(out_h) * scale).clamp(64.0, 4096.0);
        (snap_dim(w, align), snap_dim(h, align))
    };

    Ok(OutpaintGeometry {
        padding,
        out_dims: (out_w, out_h),
        work_dims,
    })
}

/// Mirror-reflect a signed coordinate into `[0, len - 1]` (safe for padding
/// wider than the source dimension).
fn reflect_coord(i: i64, len: u32) -> u32 {
    if len <= 1 {
        return 0;
    }
    let max = i64::from(len - 1);
    let period = 2 * max;
    let m = i.rem_euclid(period);
    if m <= max {
        m as u32
    } else {
        (period - m) as u32
    }
}

/// Build an expanded `(out_w, out_h)` canvas where the padded exterior is
/// pre-filled with a smoothly blurred mirror-reflection of `orig` (avoiding
/// black/white VAE boundary halos) and the original pixels sit crisply at
/// `(pad.left, pad.top)`.
fn build_outpaint_canvas(orig: &RgbaImage, pad: OutpaintPadding) -> RgbaImage {
    let (img_w, img_h) = orig.dimensions();
    let out_w = img_w + pad.left + pad.right;
    let out_h = img_h + pad.top + pad.bottom;

    let mut reflected = RgbaImage::new(out_w, out_h);
    let pl = i64::from(pad.left);
    let pt = i64::from(pad.top);
    for y in 0..out_h {
        let sy = reflect_coord(i64::from(y) - pt, img_h);
        for x in 0..out_w {
            let sx = reflect_coord(i64::from(x) - pl, img_w);
            reflected.put_pixel(x, y, *orig.get_pixel(sx, sy));
        }
    }

    // Fast 4x-downscaled Gaussian blur (~sigma 16 at full res) for the border
    // backdrop so the VAE sees smooth color/luminance continuity without
    // mirrored structure or sharp black/white discontinuities.
    let small_w = (out_w / 4).max(1);
    let small_h = (out_h / 4).max(1);
    let small = imageops::resize(&reflected, small_w, small_h, FilterType::Triangle);
    let blurred_small = imageops::blur(&small, 4.0);
    let mut canvas = imageops::resize(&blurred_small, out_w, out_h, FilterType::Triangle);

    // Paste crisp untouched original pixels back into the interior.
    imageops::replace(&mut canvas, orig, pl, pt);
    canvas
}

/// Build the full-resolution outpaint mask:
/// - Newly padded exterior pixels = `255` (100% generated).
/// - Original interior beyond `feather_px` from any *expanded* edge = `0`
///   (preserved bit-identically).
/// - Within `feather_px` inward from any expanded edge (`pad > 0`), C1-smooth
///   smoothstep ramp from `255` at the seam to `0` inside. Unexpanded edges
///   stay `0` all the way to the border.
fn build_outpaint_mask(img_w: u32, img_h: u32, pad: OutpaintPadding, feather_px: u32) -> GrayImage {
    let out_w = img_w + pad.left + pad.right;
    let out_h = img_h + pad.top + pad.bottom;
    let mut mask = GrayImage::new(out_w, out_h);

    let smoothstep = |dist: u32| -> f32 {
        if feather_px == 0 || dist >= feather_px {
            return 0.0;
        }
        let t = 1.0 - (dist as f32 / feather_px as f32);
        t * t * (3.0 - 2.0 * t)
    };

    let x_end = pad.left + img_w;
    let y_end = pad.top + img_h;
    for y in 0..out_h {
        let in_y = y >= pad.top && y < y_end;
        for x in 0..out_w {
            let in_x = x >= pad.left && x < x_end;
            if !in_x || !in_y {
                mask.put_pixel(x, y, Luma([255]));
                continue;
            }
            let mut w = 0.0f32;
            if feather_px > 0 {
                if pad.left > 0 {
                    w = w.max(smoothstep(x - pad.left));
                }
                if pad.right > 0 {
                    w = w.max(smoothstep((x_end - 1) - x));
                }
                if pad.top > 0 {
                    w = w.max(smoothstep(y - pad.top));
                }
                if pad.bottom > 0 {
                    w = w.max(smoothstep((y_end - 1) - y));
                }
            }
            let v = (w * 255.0).round().clamp(0.0, 255.0) as u8;
            mask.put_pixel(x, y, Luma([v]));
        }
    }
    mask
}

/// Prepare padded canvas, inward-feathered mask, and aligned working PNG bytes
/// for an `outpaint` run.
#[allow(clippy::too_many_arguments)]
fn prepare_outpaint_inputs(
    image_bytes: &[u8],
    pad_left: Option<u32>,
    pad_right: Option<u32>,
    pad_top: Option<u32>,
    pad_bottom: Option<u32>,
    aspect_ratio: &str,
    target_width: Option<u32>,
    target_height: Option<u32>,
    feather: f32,
    latent_type: LatentType,
) -> Result<PreparedOutpaint> {
    let orig_dyn = image::load_from_memory(image_bytes)
        .context("Failed to decode input image for `image_gen outpaint`")?;
    let orig_rgba = orig_dyn.to_rgba8();
    let (img_w, img_h) = orig_rgba.dimensions();

    let OutpaintGeometry {
        padding,
        out_dims,
        work_dims,
    } = plan_outpaint_geometry(
        img_w,
        img_h,
        pad_left,
        pad_right,
        pad_top,
        pad_bottom,
        aspect_ratio,
        target_width,
        target_height,
        latent_type,
    )?;

    let max_feather = (img_w.min(img_h) / 2) as f32;
    let feather_px = if feather.is_finite() {
        feather.clamp(0.0, max_feather).round() as u32
    } else {
        OUTPAINT_DEFAULT_MASK_FEATHER.min(max_feather).round() as u32
    };

    let canvas_rgba = build_outpaint_canvas(&orig_rgba, padding);
    let stitch_mask = build_outpaint_mask(img_w, img_h, padding, feather_px);

    let canvas_rgb = DynamicImage::ImageRgba8(canvas_rgba.clone()).to_rgb8();
    let work_rgb = if canvas_rgb.dimensions() == work_dims {
        canvas_rgb
    } else {
        imageops::resize(&canvas_rgb, work_dims.0, work_dims.1, FilterType::Lanczos3)
    };
    let work_image_png = encode_rgb_png(&work_rgb)?;

    let work_mask_soft = if stitch_mask.dimensions() == work_dims {
        stitch_mask.clone()
    } else {
        imageops::resize(&stitch_mask, work_dims.0, work_dims.1, FilterType::Triangle)
    };
    let is_soft_mask = work_mask_soft.as_raw().iter().any(|&v| v > 0 && v < 255);

    Ok(PreparedOutpaint {
        canvas_rgba,
        stitch_mask,
        padding,
        out_dims,
        work_dims,
        work_image_png,
        work_mask_soft,
        is_soft_mask,
        feather_px,
    })
}

/// Run the canvas-expanding `outpaint` action.
///
/// Expands the input image by explicit `pad_*` margins or to a target
/// `aspect_ratio`/`width`×`height`, pre-fills the padded border with a
/// mirror+blurred continuation, feathers inward along expanded seams only,
/// runs ComfyUI `LoadImageMask(red) → SetLatentNoiseMask` (+ `DifferentialDiffusion`
/// when available), and stitches the result back onto the padded canvas so the
/// original interior stays bit-identical.
async fn run_outpaint(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut params = resolve_outpaint_params_with_default(args, &ctx.config.comfyui.image_preset)?;

    let img_source = resolve_input_image(&args.image, ctx).await?;
    let parent_image_id = match &img_source {
        InputImageSource::LocalUpload(p) => {
            ctx.attachments.as_deref().and_then(|r| r.id_for_path(p))
        }
        InputImageSource::ServerFilename(_) => None,
    };
    let display_input = match &img_source {
        InputImageSource::LocalUpload(p) => p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string(),
        InputImageSource::ServerFilename(s) => s.clone(),
    };

    let timeouts = ComfyTimeouts::for_images(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let image_bytes = load_source_bytes(&client, &base, &img_source, timeouts.request_secs).await?;

    let pad_left = args.pad_left;
    let pad_right = args.pad_right;
    let pad_top = args.pad_top;
    let pad_bottom = args.pad_bottom;
    let aspect_ratio = args.aspect_ratio.clone();
    let target_width = args.width;
    let target_height = args.height;
    let feather = args.mask_feather.unwrap_or(OUTPAINT_DEFAULT_MASK_FEATHER);
    let latent_type = params.latent_type;

    let prepared = tokio::task::spawn_blocking(move || {
        prepare_outpaint_inputs(
            &image_bytes,
            pad_left,
            pad_right,
            pad_top,
            pad_bottom,
            &aspect_ratio,
            target_width,
            target_height,
            feather,
            latent_type,
        )
    })
    .await
    .map_err(|e| anyhow::anyhow!("Outpaint preparation task panicked: {e}"))??;

    let use_diff_diff = if prepared.is_soft_mask {
        check_comfy_node_exists(
            &client,
            &base,
            "DifferentialDiffusion",
            timeouts.request_secs,
        )
        .await
    } else {
        false
    };

    let work_mask_for_upload = prepared.work_mask_soft.clone();
    let binarize_for_comfy = prepared.is_soft_mask && !use_diff_diff;
    let work_mask_png = tokio::task::spawn_blocking(move || {
        encode_mask_as_rgb_png(&work_mask_for_upload, binarize_for_comfy)
    })
    .await
    .map_err(|e| anyhow::anyhow!("Outpaint mask encoding task panicked: {e}"))??;

    let upload_img_name = format!("archon_outpaint_img_{}.png", params.seed);
    let upload_mask_name = format!("archon_outpaint_mask_{}.png", params.seed);
    let server_img = upload_image_png_bytes(
        &client,
        &base,
        &upload_img_name,
        prepared.work_image_png,
        timeouts.request_secs,
    )
    .await?;
    let server_mask = upload_image_png_bytes(
        &client,
        &base,
        &upload_mask_name,
        work_mask_png,
        timeouts.request_secs,
    )
    .await?;

    let (out_w, out_h) = prepared.out_dims;
    let orig_w = out_w - prepared.padding.left - prepared.padding.right;
    let orig_h = out_h - prepared.padding.top - prepared.padding.bottom;
    params.width = prepared.work_dims.0;
    params.height = prepared.work_dims.1;
    params.output_dims = Some((out_w, out_h));
    params.input_image = Some(server_img);
    params.mask_image = Some(server_mask);
    params.input_needs_resize = false;
    params.use_differential_diffusion = use_diff_diff;

    let mut detail = format!(
        "{orig_w}x{orig_h} -> {out_w}x{out_h} (pad L={} R={} T={} B={}, work {}x{}, feather={}px",
        prepared.padding.left,
        prepared.padding.right,
        prepared.padding.top,
        prepared.padding.bottom,
        prepared.work_dims.0,
        prepared.work_dims.1,
        prepared.feather_px
    );
    if use_diff_diff {
        detail.push_str(", diff_diff=on");
    }
    detail.push(')');
    params.inpaint_detail = Some(detail);

    let graph = build_txt2img_graph(&params);
    params.input_image = Some(display_input);

    let action_tag = format!("outpaint ({})", params.preset.name());
    let label = format_prompt_label_str(&action_tag, &params.prompt);
    let queued_summary = format_txt2img_queued(&params);
    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);

    let canvas_for_stitch = prepared.canvas_rgba;
    let mask_for_stitch = prepared.stitch_mask;
    let full_rect = CropRect {
        x: 0,
        y: 0,
        width: out_w,
        height: out_h,
    };

    submit_with_bg_support_post_process(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "image_gen:outpaint",
            label,
            queued_header: "Outpaint generation",
            queued_summary,
            completion_notice: "The outpainted image will appear in chat automatically once rendering and compositing finish.",
            output_dir,
            output_keys: IMAGE_OUTPUT_KEYS,
            media_noun: "image",
            record_last_image: true,
            parent_image_id,
        },
        Some(move |media: &mut [SavedMedia]| -> Result<()> {
            for item in media.iter() {
                if let Some(local_path) = &item.local_path {
                    let rendered = image::open(local_path).with_context(|| {
                        format!(
                            "Failed to open downloaded outpaint output '{}' for stitching",
                            local_path.display()
                        )
                    })?;
                    let stitched = stitch_inpaint_image(
                        &canvas_for_stitch,
                        &rendered,
                        full_rect,
                        &mask_for_stitch,
                    )?;
                    save_stitched_png(&stitched, local_path)?;
                }
            }
            Ok(())
        }),
        move |base, poll| Ok(format_txt2img_result(base, &params, &poll.media)),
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
    if let Some(detail) = &p.inpaint_detail {
        let key = if p.is_outpaint { "outpaint" } else { "inpaint" };
        let _ = writeln!(out, "  {key}: {detail}");
    }
    let (disp_w, disp_h) = p.output_dims.unwrap_or((p.width, p.height));
    let _ = writeln!(out, "  size: {disp_w}x{disp_h}  seed: {}", p.seed);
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

/// Format the result of a txt2img / img2img / inpaint / outpaint generation for display.
fn format_txt2img_result(base: &Url, p: &ResolvedTxt2Img, images: &[SavedMedia]) -> String {
    let mut out = String::new();
    if p.is_outpaint {
        let _ = writeln!(out, "Outpainted {} image(s).", images.len());
    } else if p.mask_image.is_some() {
        let _ = writeln!(out, "Inpainted {} image(s).", images.len());
    } else if p.input_image.is_some() {
        let _ = writeln!(out, "Re-rendered {} image(s) (img2img).", images.len());
    } else {
        let _ = writeln!(out, "Generated {} image(s).", images.len());
    }
    let _ = writeln!(out, "  preset: {}", p.preset.name());
    if let Some(input) = &p.input_image {
        let _ = writeln!(out, "  input_image: {input}");
    }
    if let Some(detail) = &p.inpaint_detail {
        let key = if p.is_outpaint { "outpaint" } else { "inpaint" };
        let _ = writeln!(out, "  {key}: {detail}");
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
    let (disp_w, disp_h) = p.output_dims.unwrap_or((p.width, p.height));
    let _ = writeln!(out, "  size: {disp_w}x{disp_h}  seed: {}", p.seed);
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
    const DESCRIPTION: &'static str = "Generate, edit, inpaint, or outpaint images via a local or remote ComfyUI server (configured under `[comfyui]` in config). For `txt2img`, `img2img`, and `edit`, output resolution and aspect ratio are predetermined (default 1200x1600 portrait 3:4; pass `aspect_ratio=\"4:3\"` or `width=1600, height=1200` for landscape); for `inpaint`, the original image's exact dimensions and unmasked pixels are preserved bit-identically; for `outpaint`, the canvas expands outward while preserving the original interior bit-identically. Actions: `edit` (apply an edit instruction using Qwen Image 2.1; pass `image=` as the canvas `<image1>` and optional `reference_images=[...]` for reference images `<image2>`, `<image3>`, ... — accepts local paths, ComfyUI filenames, or session selectors `attachment`, `attachment:1`, `last_generated`; in multi-image prompts refer to images as `<image1>`, `<image2>`, ...; `<image1>` is passed uncropped while sampling onto the predetermined target canvas), `txt2img` (generate an image from a text prompt using equal first-class `preset` profiles — `\"krea2\"` for Krea2 Turbo (8 steps, cfg 1.0, `euler`/`simple`, `zero_out` negative, standard latent) or `\"moss_image\"` for MOSS-Image SFT (25 steps, cfg 2.5, `er_sde`/`simple`, encoded negative prompt with recommended default, FLUX.2 latent with 16px alignment, optional `slg=true` for Skip Layer Guidance); omit `preset` to use `[comfyui] image_preset` or `\"krea2\"`; supports stacking LoRAs via `loras` and per-call overrides for `unet_name`, `clip_name`, `clip_type`, `vae_name`, `latent_type`, `negative_mode`, `negative_prompt`, and sampler settings), `img2img` (re-render an input image with a text prompt onto the predetermined target canvas using Lanczos-3 + center-crop scaling without skewing when input dimensions differ; uses the same `preset` profiles, LoRA stacking, `slg`, and overrides as `txt2img`; pass `image=` or attach in the TUI, and set `denoise` < 1.0 to preserve structure), `inpaint` (mask-guided inpainting using the same `preset` profiles, LoRA stacking, `slg`, and overrides; pass `image=` + `mask=` — e.g. an `i#N` mask from `segment mask` — plus optional `mask_dilate` (default 8px), `mask_feather` (default 6px), `invert_mask`, `inpaint_mode=\"auto\"|\"crop\"|\"full\"`, `context_padding` (default 2.0), and `denoise` (default 0.85); automatically crops and upscales localized masks for high latent detail, wires `LoadImageMask(red) → SetLatentNoiseMask` + `DifferentialDiffusion`, and stitches masked pixels back onto the untouched original image so unmasked pixels remain bit-identical), `outpaint` (expand an existing image's canvas outward using the same `preset` profiles, LoRA stacking, `slg`, and overrides; pass `image=` + `prompt=` describing the full scene plus explicit `pad_left`/`pad_right`/`pad_top`/`pad_bottom` pixels OR a wider/taller `aspect_ratio` / `width`×`height`, and optional `mask_feather` (default 32px inward seam blend on expanded edges only) and `denoise` (default 1.0); pre-fills borders with mirror+blurred edge color before `VAEEncode`, wires `LoadImageMask(red) → SetLatentNoiseMask` + `DifferentialDiffusion`, and stitches the untouched original interior back bit-identically), `list_models` (list installed image models and LoRAs from ComfyUI, strictly scoped to `[comfyui.model_prefixes].image` and grouped by model family prefix; optionally filter with `folder=` and `query=`). In interactive sessions, generation/editing/inpainting/outpainting actions submit immediately and poll/download asynchronously in the background so the image appears in chat automatically when finished (pass `wait=true` to block until completion). Use `/jobs` to inspect or cancel Archon background tasks, or `comfyui` (`queue`, `history`, `interrupt`) to inspect/control ComfyUI directly.";
    const SUBACTIONS: &'static [&'static str] = &[
        "edit",
        "txt2img",
        "img2img",
        "inpaint",
        "outpaint",
        "list_models",
    ];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<edit|txt2img|img2img|inpaint|outpaint|list_models> [preset=krea2|moss_image] [prompt=...] [image=...] [mask=i#N] [inpaint_mode=auto|crop|full] [mask_dilate=8] [mask_feather=6] [invert_mask=false] [pad_left=..] [pad_right=..] [pad_top=..] [pad_bottom=..] [reference_images=[...]] [folder=loras] [query=...] [width=..] [height=..] [aspect_ratio=16:9] [seed=..] [steps=..] [cfg=..] [denoise=..] [slg=true|false] [negative_prompt=..] [lora=.. | loras=[{name,strength,trigger},...]]";
    const SHORT_SUMMARY: &'static str = "Generate, edit, inpaint, or outpaint images via ComfyUI (edit, txt2img, img2img, inpaint, outpaint, list_models; presets: krea2, moss_image).";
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
            "inpaint" => &["prompt", "image", "mask"],
            "outpaint" => &["prompt", "image"],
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
            "txt2img" | "img2img" | "inpaint" | "outpaint" => {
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
            ImageGenAction::Inpaint => run_inpaint(&args, ctx).await,
            ImageGenAction::Outpaint => run_outpaint(&args, ctx).await,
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
            mask_image: None,
            use_differential_diffusion: false,
            inpaint_detail: None,
            is_outpaint: false,
            output_dims: None,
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

    // ── inpaint action tests ───────────────────────────────────────────────

    #[test]
    fn inpaint_action_deserializes_and_resolves_defaults_and_requires_mask() {
        let missing_mask: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "inpaint",
                "prompt": "glowing cat eyes",
                "image": "portrait.png"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(missing_mask.action, ImageGenAction::Inpaint);
        let err = resolve_inpaint_params(&missing_mask).unwrap_err();
        assert!(
            format!("{err:#}").contains("mask"),
            "expected missing mask error, got: {err:#}"
        );

        let args: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "inpaint",
                "preset": "moss_image",
                "prompt": "glowing amber cat eyes",
                "image": "i#1",
                "mask": "i#3",
                "mask_dilate": "10",
                "mask_feather": "4.5",
                "invert_mask": false,
                "inpaint_mode": "crop",
                "context_padding": "2.5"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Inpaint);
        assert_eq!(args.mask, "i#3");
        assert_eq!(args.mask_dilate, Some(10));
        assert_eq!(args.mask_feather, Some(4.5));
        assert_eq!(args.invert_mask, Some(false));
        assert_eq!(args.inpaint_mode, Some(InpaintMode::Crop));
        assert_eq!(args.context_padding, Some(2.5));

        let resolved = resolve_inpaint_params(&args).unwrap();
        assert_eq!(resolved.preset, ImagePreset::MossImage);
        assert_eq!(resolved.denoise, MOSS_INPAINT_DEFAULT_DENOISE);
        assert!(!resolved.input_needs_resize);
    }

    #[test]
    fn tool_meta_header_label_and_positional_keys_support_inpaint() {
        assert!(Tool::SUBACTIONS.contains(&"inpaint"));
        assert!(Tool::DESCRIPTION.contains("`inpaint`"));
        assert!(Tool::PARAM_HINT.contains("inpaint"));
        assert!(Tool::SHORT_SUMMARY.contains("inpaint"));

        let empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("inpaint", &empty), &["action"]);

        let mut inpaint_map = serde_json::Map::new();
        inpaint_map.insert("action".into(), json!("inpaint"));
        assert_eq!(
            Tool::positional_keys("cat eyes", &inpaint_map),
            &["prompt", "image", "mask"]
        );

        assert_eq!(
            Tool::header_label(&json!({
                "action": "inpaint",
                "preset": "moss_image",
                "prompt": "cat eyes"
            })),
            Some("inpaint (moss_image) [cat eyes]".to_string())
        );
        assert_eq!(
            Tool::header_label(&json!({
                "action": "inpaint",
                "prompt": "cat eyes"
            })),
            Some("inpaint [cat eyes]".to_string())
        );
    }

    #[test]
    fn build_txt2img_graph_inpaint_wires_load_image_mask_red_set_latent_noise_mask_and_diff_diff() {
        let mut p = resolved_txt2img("glowing cat eyes");
        p.preset = ImagePreset::MossImage;
        p.latent_type = LatentType::Flux2;
        p.input_image = Some("archon_inpaint_img.png".into());
        p.mask_image = Some("archon_inpaint_mask.png".into());
        p.input_needs_resize = false;
        p.use_differential_diffusion = true;
        p.denoise = 0.85;

        let g = build_txt2img_graph(&p);
        let obj = g.as_object().unwrap();

        let (diff_id, diff_node) = obj
            .iter()
            .find(|(_, v)| v["class_type"] == "DifferentialDiffusion")
            .expect("expected DifferentialDiffusion node");
        assert!(diff_node["inputs"]["model"].is_array());

        let (load_mask_id, load_mask_node) = obj
            .iter()
            .find(|(_, v)| v["class_type"] == "LoadImageMask")
            .expect("expected LoadImageMask node");
        assert_eq!(load_mask_node["inputs"]["image"], "archon_inpaint_mask.png");
        assert_eq!(load_mask_node["inputs"]["channel"], "red");

        let (encode_id, _) = obj
            .iter()
            .find(|(_, v)| v["class_type"] == "VAEEncode")
            .expect("expected VAEEncode node");

        let (noise_mask_id, noise_mask_node) = obj
            .iter()
            .find(|(_, v)| v["class_type"] == "SetLatentNoiseMask")
            .expect("expected SetLatentNoiseMask node");
        assert_eq!(noise_mask_node["inputs"]["samples"], json!([encode_id, 0]));
        assert_eq!(noise_mask_node["inputs"]["mask"], json!([load_mask_id, 0]));

        let (_, sampler) = obj
            .iter()
            .find(|(_, v)| v["class_type"] == "KSampler")
            .expect("expected KSampler node");
        assert_eq!(sampler["inputs"]["model"], json!([diff_id, 0]));
        assert_eq!(sampler["inputs"]["latent_image"], json!([noise_mask_id, 0]));
        assert_eq!(sampler["inputs"]["denoise"], 0.85);

        // When DifferentialDiffusion is disabled, no DifferentialDiffusion node is emitted.
        p.use_differential_diffusion = false;
        let g2 = build_txt2img_graph(&p);
        assert!(
            !g2.as_object()
                .unwrap()
                .values()
                .any(|v| v["class_type"] == "DifferentialDiffusion")
        );
    }

    #[test]
    fn extract_mask_gray_handles_opaque_luma_and_rgba_alpha() {
        // 1. Opaque grayscale mask (segment mask output) -> luma preserved.
        let gray = GrayImage::from_raw(2, 1, vec![0, 255]).unwrap();
        let out_gray = extract_mask_gray(&DynamicImage::ImageLuma8(gray));
        assert_eq!(out_gray.as_raw(), &[0, 255]);

        // 2. Opaque RGBA grayscale mask -> luma preserved (not all-255 alpha).
        let mut opaque_rgba = RgbaImage::new(2, 1);
        opaque_rgba.put_pixel(0, 0, image::Rgba([0, 0, 0, 255]));
        opaque_rgba.put_pixel(1, 0, image::Rgba([255, 255, 255, 255]));
        let out_opaque = extract_mask_gray(&DynamicImage::ImageRgba8(opaque_rgba));
        assert_eq!(out_opaque.as_raw(), &[0, 255]);

        // 3. RGBA cutout with transparency (image_ops background) -> alpha extracted.
        let mut cutout = RgbaImage::new(2, 1);
        cutout.put_pixel(0, 0, image::Rgba([250, 10, 10, 0]));
        cutout.put_pixel(1, 0, image::Rgba([10, 10, 10, 200]));
        let out_cutout = extract_mask_gray(&DynamicImage::ImageRgba8(cutout));
        assert_eq!(out_cutout.as_raw(), &[0, 200]);
    }

    #[test]
    fn build_inpaint_mask_rejects_empty_and_inverts_before_dilate() {
        let empty = DynamicImage::ImageLuma8(GrayImage::new(32, 32));
        let err = build_inpaint_mask(&empty, 32, 32, 4, 0.0, false).unwrap_err();
        assert!(format!("{err:#}").contains("empty"));

        // White center square on black background; with invert=true + dilate=2,
        // the inverted (outer) region expands INWARD over the center square.
        let mut raw = GrayImage::new(32, 32);
        for y in 12..20 {
            for x in 12..20 {
                raw.put_pixel(x, y, Luma([255]));
            }
        }
        let (inv_dilated, stats) =
            build_inpaint_mask(&DynamicImage::ImageLuma8(raw), 32, 32, 2, 0.0, true).unwrap();
        assert!(stats.tight_bbox.is_some());
        // Corner (originally black) is now 255 (inpainted).
        assert_eq!(inv_dilated.get_pixel(0, 0)[0], 255);
        // Border of original square (12, 12) was eaten by dilate=2 -> 255.
        assert_eq!(inv_dilated.get_pixel(12, 12)[0], 255);
        // Deep center (16, 16) stays 0 (preserved).
        assert_eq!(inv_dilated.get_pixel(16, 16)[0], 0);
    }

    #[test]
    fn encode_mask_as_rgb_png_produces_three_channel_rgb_for_load_image_mask() {
        let mask = GrayImage::from_raw(3, 1, vec![0, 120, 255]).unwrap();

        let soft_bytes = encode_mask_as_rgb_png(&mask, false).unwrap();
        let soft_img = image::load_from_memory(&soft_bytes).unwrap();
        assert_eq!(soft_img.color(), image::ColorType::Rgb8);
        let soft_rgb = soft_img.to_rgb8();
        assert_eq!(soft_rgb.get_pixel(0, 0), &Rgb([0, 0, 0]));
        assert_eq!(soft_rgb.get_pixel(1, 0), &Rgb([120, 120, 120]));
        assert_eq!(soft_rgb.get_pixel(2, 0), &Rgb([255, 255, 255]));

        let bin_bytes = encode_mask_as_rgb_png(&mask, true).unwrap();
        let bin_rgb = image::load_from_memory(&bin_bytes).unwrap().to_rgb8();
        assert_eq!(bin_rgb.get_pixel(0, 0), &Rgb([0, 0, 0]));
        assert_eq!(bin_rgb.get_pixel(1, 0), &Rgb([255, 255, 255]));
        assert_eq!(bin_rgb.get_pixel(2, 0), &Rgb([255, 255, 255]));
    }

    #[test]
    fn plan_inpaint_geometry_auto_crops_small_mask_and_uses_full_for_large_mask() {
        // Small eye mask on 1200x1600 with Flux2 (16px alignment) -> auto crop + upscale ~1 MP.
        let (crop, used_crop, (ww, wh)) = plan_inpaint_geometry(
            1200,
            1600,
            [500, 359, 690, 432],
            InpaintMode::Auto,
            2.0,
            LatentType::Flux2,
            None,
            None,
        )
        .unwrap();
        assert!(used_crop);
        assert!(crop.x + crop.width <= 1200);
        assert!(crop.y + crop.height <= 1600);
        assert!(crop.x <= 500 && crop.x + crop.width >= 690);
        assert!(crop.y <= 359 && crop.y + crop.height >= 432);
        assert_eq!(ww % 16, 0);
        assert_eq!(wh % 16, 0);
        // Upscaled well above crop's raw dims so Flux2 latent gets high detail.
        assert!(ww > crop.width && wh > crop.height);

        // Large mask on 1600x1200 landscape -> auto full, preserves landscape dims!
        let (full_rect, used_crop_large, (fw, fh)) = plan_inpaint_geometry(
            1600,
            1200,
            [100, 100, 1500, 1100],
            InpaintMode::Auto,
            2.0,
            LatentType::Flux2,
            None,
            None,
        )
        .unwrap();
        assert!(!used_crop_large);
        assert_eq!(
            full_rect,
            CropRect {
                x: 0,
                y: 0,
                width: 1600,
                height: 1200
            }
        );
        assert_eq!((fw, fh), (1600, 1200));
    }

    #[test]
    fn stitch_inpaint_image_preserves_unmasked_pixels_bit_identically() {
        let mut orig = RgbaImage::new(20, 16);
        for y in 0..16 {
            for x in 0..20 {
                orig.put_pixel(
                    x,
                    y,
                    image::Rgba([(x * 10) as u8, (y * 12) as u8, ((x + y) * 5) as u8, 255]),
                );
            }
        }
        let mut mask = GrayImage::new(20, 16);
        mask.put_pixel(8, 6, Luma([255]));
        mask.put_pixel(9, 6, Luma([128])); // soft edge

        // Inpainted patch is solid bright green at 2x scale (verifies Lanczos downscale + blend).
        let patch = DynamicImage::ImageRgb8(RgbImage::from_pixel(20, 16, Rgb([0, 255, 0])));
        let crop_rect = CropRect {
            x: 4,
            y: 2,
            width: 10,
            height: 8,
        };
        let stitched = stitch_inpaint_image(&orig, &patch, crop_rect, &mask).unwrap();
        assert_eq!(stitched.dimensions(), orig.dimensions());

        for y in 0..16 {
            for x in 0..20 {
                if (x, y) == (8, 6) {
                    assert_eq!(stitched.get_pixel(x, y), &image::Rgba([0, 255, 0, 255]));
                } else if (x, y) == (9, 6) {
                    let p = stitched.get_pixel(x, y);
                    let o = orig.get_pixel(x, y);
                    // ~50% blend between orig and green [0, 255, 0].
                    assert!(p[1] > o[1] && p[1] < 255, "expected blended green: {p:?}");
                    assert!(p[0] < o[0], "expected blended red: {p:?}");
                } else {
                    // Every single unmasked pixel (inside AND outside crop_rect) is bit-identical.
                    assert_eq!(
                        stitched.get_pixel(x, y),
                        orig.get_pixel(x, y),
                        "unmasked pixel ({x},{y}) drifted"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn run_inpaint_end_to_end_uploads_rgb_mask_probes_diff_diff_and_stitches_bit_exact() {
        use axum::{
            Json, Router,
            http::StatusCode,
            routing::{get, post},
        };
        use image::GenericImageView;
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        /// Extract the embedded PNG file bytes from a raw multipart HTTP body
        /// (axum's `multipart` feature is not enabled in dev-dependencies).
        fn extract_png_from_multipart(body: &[u8]) -> Vec<u8> {
            const PNG_SIG: &[u8] = b"\x89PNG\r\n\x1a\n";
            const IEND_TAG: &[u8] = b"IEND";
            let start = body
                .windows(PNG_SIG.len())
                .position(|w| w == PNG_SIG)
                .expect("PNG signature in multipart upload");
            let iend = body[start..]
                .windows(IEND_TAG.len())
                .position(|w| w == IEND_TAG)
                .expect("IEND chunk in PNG");
            // IEND chunk payload is empty; 4 bytes after "IEND" is its CRC.
            body[start..start + iend + IEND_TAG.len() + 4].to_vec()
        }

        let uploaded_pngs: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let diff_diff_available = Arc::new(AtomicBool::new(true));
        let upload_counter = Arc::new(AtomicUsize::new(0));

        let up_store = uploaded_pngs.clone();
        let up_cnt = upload_counter.clone();
        let cap_post = captured_graphs.clone();
        let dd_flag = diff_diff_available.clone();

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(move |body: axum::body::Bytes| {
                    let store = up_store.clone();
                    let cnt = up_cnt.clone();
                    async move {
                        let png = extract_png_from_multipart(&body);
                        let n = cnt.fetch_add(1, Ordering::SeqCst);
                        store.lock().unwrap().push(png);
                        Json(json!({ "name": format!("srv_{n}.png"), "subfolder": "", "type": "input" }))
                    }
                }),
            )
            .route(
                "/api/object_info/DifferentialDiffusion",
                get(move || {
                    let flag = dd_flag.clone();
                    async move {
                        if flag.load(Ordering::SeqCst) {
                            (
                                StatusCode::OK,
                                Json(json!({ "DifferentialDiffusion": { "input": { "required": { "model": ["MODEL"] } } } })),
                            )
                        } else {
                            (StatusCode::NOT_FOUND, Json(json!({})))
                        }
                    }
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: axum::body::Bytes| {
                    let cap = cap_post.clone();
                    async move {
                        let parsed: Value = serde_json::from_slice(&body).unwrap();
                        cap.lock().unwrap().push(parsed["prompt"].clone());
                        Json(json!({ "prompt_id": "p-inpaint-1" }))
                    }
                }),
            )
            .route(
                "/api/history/p-inpaint-1",
                get(|| async {
                    Json(json!({
                        "p-inpaint-1": {
                            "status": { "completed": true, "status_str": "success" },
                            "outputs": {
                                "99": { "images": [{ "filename": "inpainted_crop.png", "subfolder": "", "type": "output" }] }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/view",
                get(|| async {
                    // Mock ComfyUI returns a solid magenta patch [255, 0, 255].
                    let mut buf = Cursor::new(Vec::new());
                    RgbImage::from_pixel(64, 64, Rgb([255, 0, 255]))
                        .write_to(&mut buf, ImageFormat::Png)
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

        // Create a 400x300 landscape original image (solid navy [10, 20, 80])
        // and a localized 40x30 grayscale mask in the center.
        let orig_path = ws.path().join("scene.png");
        let orig_rgb = RgbImage::from_pixel(400, 300, Rgb([10, 20, 80]));
        orig_rgb.save(&orig_path).unwrap();

        let mask_path = ws.path().join("mask.png");
        let mut mask_gray = GrayImage::new(400, 300);
        for y in 135..165 {
            for x in 180..220 {
                mask_gray.put_pixel(x, y, Luma([255]));
            }
        }
        mask_gray.save(&mask_path).unwrap();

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

        // Run 1: DifferentialDiffusion available, soft mask (feather=4.0), auto crop mode.
        let args1: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "inpaint",
                "preset": "moss_image",
                "prompt": "glowing cat eyes",
                "image": "scene.png",
                "mask": "mask.png",
                "mask_dilate": 4,
                "mask_feather": 4.0,
                "seed": 42
            }),
            Tool::NAME,
        )
        .unwrap();
        let out1 = Tool::execute(args1, &ctx).await.unwrap();
        assert!(out1.contains("Inpainted 1 image(s)."), "got:\n{out1}");
        assert!(out1.contains("size: 400x300"), "got:\n{out1}");
        assert!(out1.contains("diff_diff=on"), "got:\n{out1}");
        assert!(out1.contains("crop ("), "got:\n{out1}");

        // Verify both uploaded PNGs are 3-channel RGB of identical 16px-aligned dims.
        {
            let ups = uploaded_pngs.lock().unwrap();
            assert_eq!(ups.len(), 2);
            let up_img = image::load_from_memory(&ups[0]).unwrap();
            let up_mask = image::load_from_memory(&ups[1]).unwrap();
            assert_eq!(up_img.color(), image::ColorType::Rgb8);
            assert_eq!(up_mask.color(), image::ColorType::Rgb8);
            assert_eq!(up_img.dimensions(), up_mask.dimensions());
            assert_eq!(up_img.width() % 16, 0);
            assert_eq!(up_img.height() % 16, 0);
            // Soft mask preserved when DifferentialDiffusion is available.
            assert!(
                up_mask.to_rgb8().pixels().any(|p| p[0] > 0 && p[0] < 255),
                "expected soft mask values with DifferentialDiffusion"
            );
        }

        // Verify graph wiring.
        {
            let g = captured_graphs.lock().unwrap()[0].clone();
            let obj = g.as_object().unwrap();
            assert!(
                obj.values()
                    .any(|v| v["class_type"] == "DifferentialDiffusion")
            );
            let load_mask = obj
                .values()
                .find(|v| v["class_type"] == "LoadImageMask")
                .expect("LoadImageMask node");
            assert_eq!(load_mask["inputs"]["channel"], "red");
            assert!(
                obj.values()
                    .any(|v| v["class_type"] == "SetLatentNoiseMask")
            );
        }

        // Verify final stitched PNG on disk has exact 400x300 dims and bit-exact preservation!
        let saved_path = out_dir.path().join("inpainted_crop.png");
        let final_img = image::open(&saved_path).unwrap().to_rgb8();
        assert_eq!(final_img.dimensions(), (400, 300));
        // Corners (far outside mask) must be bit-identical navy [10, 20, 80].
        assert_eq!(final_img.get_pixel(0, 0), &Rgb([10, 20, 80]));
        assert_eq!(final_img.get_pixel(399, 299), &Rgb([10, 20, 80]));
        // Mask center (200, 150) must be magenta [255, 0, 255].
        assert_eq!(final_img.get_pixel(200, 150), &Rgb([255, 0, 255]));

        // Run 2: DifferentialDiffusion unavailable (404) -> omits node & binarizes uploaded mask.
        diff_diff_available.store(false, Ordering::SeqCst);
        let args2: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "inpaint",
                "preset": "krea2",
                "prompt": "glowing cat eyes",
                "image": "scene.png",
                "mask": "mask.png",
                "mask_dilate": 0,
                "mask_feather": 4.0,
                "seed": 43
            }),
            Tool::NAME,
        )
        .unwrap();
        let out2 = Tool::execute(args2, &ctx).await.unwrap();
        assert!(!out2.contains("diff_diff=on"), "got:\n{out2}");
        {
            let ups = uploaded_pngs.lock().unwrap();
            assert_eq!(ups.len(), 4);
            let up_mask2 = image::load_from_memory(&ups[3]).unwrap().to_rgb8();
            // Uploaded mask was binarized for ComfyUI because DifferentialDiffusion is absent.
            assert!(
                up_mask2.pixels().all(|p| p[0] == 0 || p[0] == 255),
                "expected binarized ComfyUI mask when DifferentialDiffusion is absent"
            );
            let g2 = captured_graphs.lock().unwrap()[1].clone();
            assert!(
                !g2.as_object()
                    .unwrap()
                    .values()
                    .any(|v| v["class_type"] == "DifferentialDiffusion")
            );
        }

        handle.abort();
    }

    // ── outpaint action tests ──────────────────────────────────────────────

    #[test]
    fn outpaint_action_deserializes_resolves_defaults_and_supports_tool_meta() {
        assert!(Tool::SUBACTIONS.contains(&"outpaint"));
        assert!(Tool::DESCRIPTION.contains("`outpaint`"));
        assert!(Tool::PARAM_HINT.contains("outpaint"));
        assert!(Tool::SHORT_SUMMARY.contains("outpaint"));

        let empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("outpaint", &empty), &["action"]);

        let mut map = serde_json::Map::new();
        map.insert("action".into(), json!("outpaint"));
        assert_eq!(
            Tool::positional_keys("neon alley", &map),
            &["prompt", "image"]
        );

        assert_eq!(
            Tool::header_label(&json!({
                "action": "outpaint",
                "preset": "moss_image",
                "prompt": "wide neon street"
            })),
            Some("outpaint (moss_image) [wide neon street]".to_string())
        );

        let args: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "outpaint",
                "preset": "moss_image",
                "prompt": "wide neon street",
                "image": "i#1",
                "pad_left": "200",
                "pad_right": "200",
                "mask_feather": "24"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Outpaint);
        assert_eq!(args.pad_left, Some(200));
        assert_eq!(args.pad_right, Some(200));
        assert_eq!(args.pad_top, None);
        assert_eq!(args.pad_bottom, None);
        assert_eq!(args.mask_feather, Some(24.0));

        let resolved = resolve_outpaint_params(&args).unwrap();
        assert_eq!(resolved.preset, ImagePreset::MossImage);
        assert_eq!(resolved.denoise, OUTPAINT_DEFAULT_DENOISE);
        assert!(resolved.is_outpaint);
        assert!(!resolved.input_needs_resize);
    }

    #[test]
    fn plan_outpaint_geometry_supports_explicit_padding_aspect_ratio_and_target_dims() {
        // 1. Explicit directional padding on 1200x1600 -> 1600x1600, work capped/aligned to 16px.
        let OutpaintGeometry {
            padding: pad,
            out_dims,
            work_dims: (ww, wh),
        } = plan_outpaint_geometry(
            1200,
            1600,
            Some(200),
            Some(200),
            None,
            None,
            "",
            None,
            None,
            LatentType::Flux2,
        )
        .unwrap();
        assert_eq!(
            pad,
            OutpaintPadding {
                left: 200,
                right: 200,
                top: 0,
                bottom: 0
            }
        );
        assert_eq!(out_dims, (1600, 1600));
        assert_eq!(ww % 16, 0);
        assert_eq!(wh % 16, 0);
        assert!(f64::from(ww) * f64::from(wh) <= INPAINT_MAX_WORK_AREA + 65_536.0);

        // 2. Aspect ratio expansion: 3:4 portrait (1200x1600) -> 4:3 landscape expands left+right only.
        let OutpaintGeometry {
            padding: pad_ar,
            out_dims: out_ar,
            ..
        } = plan_outpaint_geometry(
            1200,
            1600,
            None,
            None,
            None,
            None,
            "4:3",
            None,
            None,
            LatentType::Flux2,
        )
        .unwrap();
        assert_eq!(pad_ar.top, 0);
        assert_eq!(pad_ar.bottom, 0);
        assert!(pad_ar.left > 0 && pad_ar.right > 0);
        assert_eq!(out_ar.1, 1600);
        assert!((f64::from(out_ar.0) / f64::from(out_ar.1) - 4.0 / 3.0).abs() < 0.01);

        // 3. Target width/height expansion: 800x600 -> 1000x800 splits evenly.
        let OutpaintGeometry {
            padding: pad_wh,
            out_dims: out_wh,
            work_dims: work_wh,
        } = plan_outpaint_geometry(
            800,
            600,
            None,
            None,
            None,
            None,
            "",
            Some(1000),
            Some(800),
            LatentType::Standard,
        )
        .unwrap();
        assert_eq!(
            pad_wh,
            OutpaintPadding {
                left: 100,
                right: 100,
                top: 100,
                bottom: 100
            }
        );
        assert_eq!(out_wh, (1000, 800));
        assert_eq!(work_wh, (1000, 800));

        // 4. Rejects missing expansion, shrinking target, and matching aspect ratio.
        assert!(
            plan_outpaint_geometry(
                800,
                600,
                None,
                None,
                None,
                None,
                "",
                None,
                None,
                LatentType::Standard
            )
            .is_err()
        );
        assert!(
            plan_outpaint_geometry(
                800,
                600,
                None,
                None,
                None,
                None,
                "",
                Some(600),
                Some(600),
                LatentType::Standard
            )
            .is_err()
        );
        assert!(
            plan_outpaint_geometry(
                1200,
                1600,
                None,
                None,
                None,
                None,
                "3:4",
                None,
                None,
                LatentType::Flux2
            )
            .is_err()
        );
    }

    #[test]
    fn build_outpaint_mask_feathers_inward_only_on_expanded_sides() {
        // Expand ONLY the left side by 20px on a 60x40 image with 10px inward feather.
        let pad = OutpaintPadding {
            left: 20,
            right: 0,
            top: 0,
            bottom: 0,
        };
        let mask = build_outpaint_mask(60, 40, pad, 10);
        assert_eq!(mask.dimensions(), (80, 40));

        // Padded left exterior (x < 20) is 255.
        assert_eq!(mask.get_pixel(0, 20)[0], 255);
        assert_eq!(mask.get_pixel(19, 20)[0], 255);

        // Inward feather band on expanded left seam (x in 20..30) ramps smoothly down.
        let at_seam = mask.get_pixel(20, 20)[0];
        let mid_ramp = mask.get_pixel(25, 20)[0];
        let past_ramp = mask.get_pixel(30, 20)[0];
        assert_eq!(at_seam, 255);
        assert!(mid_ramp > 0 && mid_ramp < 255, "mid_ramp={mid_ramp}");
        assert_eq!(past_ramp, 0);

        // Unexpanded edges (right x=79, top y=0, bottom y=39 inside x>=30) stay strictly 0!
        assert_eq!(mask.get_pixel(79, 20)[0], 0);
        assert_eq!(mask.get_pixel(50, 0)[0], 0);
        assert_eq!(mask.get_pixel(50, 39)[0], 0);

        // Zero feather produces a strict binary mask (all original pixels 0).
        let hard = build_outpaint_mask(60, 40, pad, 0);
        assert_eq!(hard.get_pixel(19, 20)[0], 255);
        assert_eq!(hard.get_pixel(20, 20)[0], 0);
    }

    #[test]
    fn build_outpaint_canvas_preserves_original_interior_and_prefills_borders() {
        let mut orig = RgbaImage::new(32, 24);
        for y in 0..24 {
            for x in 0..32 {
                orig.put_pixel(x, y, image::Rgba([200, 100, 50, 255]));
            }
        }
        orig.put_pixel(5, 7, image::Rgba([12, 34, 56, 255]));

        // Padding larger than source width exercises multi-period reflect_coord safely.
        let pad = OutpaintPadding {
            left: 48,
            right: 16,
            top: 12,
            bottom: 12,
        };
        let canvas = build_outpaint_canvas(&orig, pad);
        assert_eq!(canvas.dimensions(), (96, 48));

        // Original interior pixel at (5, 7) sits bit-identically at (48+5, 12+7).
        assert_eq!(canvas.get_pixel(53, 19), &image::Rgba([12, 34, 56, 255]));

        // Padded exterior is color-matched warm tone (NOT black [0,0,0] or white [255,255,255]).
        let border = canvas.get_pixel(4, 4);
        assert!(
            border[0] > 150 && border[1] > 70 && border[2] > 30,
            "got {border:?}"
        );
    }

    #[tokio::test]
    async fn run_outpaint_end_to_end_expands_canvas_and_preserves_interior_bit_exact() {
        use axum::{
            Json, Router,
            http::StatusCode,
            routing::{get, post},
        };
        use image::GenericImageView;
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        fn extract_png_from_multipart(body: &[u8]) -> Vec<u8> {
            const PNG_SIG: &[u8] = b"\x89PNG\r\n\x1a\n";
            const IEND_TAG: &[u8] = b"IEND";
            let start = body
                .windows(PNG_SIG.len())
                .position(|w| w == PNG_SIG)
                .expect("PNG signature in multipart upload");
            let iend = body[start..]
                .windows(IEND_TAG.len())
                .position(|w| w == IEND_TAG)
                .expect("IEND chunk in PNG");
            body[start..start + iend + IEND_TAG.len() + 4].to_vec()
        }

        let uploaded_pngs: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let upload_counter = Arc::new(AtomicUsize::new(0));

        let up_store = uploaded_pngs.clone();
        let up_cnt = upload_counter.clone();
        let cap_post = captured_graphs.clone();

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(move |body: axum::body::Bytes| {
                    let store = up_store.clone();
                    let cnt = up_cnt.clone();
                    async move {
                        let png = extract_png_from_multipart(&body);
                        let n = cnt.fetch_add(1, Ordering::SeqCst);
                        store.lock().unwrap().push(png);
                        Json(json!({ "name": format!("out_srv_{n}.png"), "subfolder": "", "type": "input" }))
                    }
                }),
            )
            .route(
                "/api/object_info/DifferentialDiffusion",
                get(|| async {
                    (
                        StatusCode::OK,
                        Json(json!({ "DifferentialDiffusion": { "input": { "required": { "model": ["MODEL"] } } } })),
                    )
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: axum::body::Bytes| {
                    let cap = cap_post.clone();
                    async move {
                        let parsed: Value = serde_json::from_slice(&body).unwrap();
                        cap.lock().unwrap().push(parsed["prompt"].clone());
                        Json(json!({ "prompt_id": "p-outpaint-1" }))
                    }
                }),
            )
            .route(
                "/api/history/p-outpaint-1",
                get(|| async {
                    Json(json!({
                        "p-outpaint-1": {
                            "status": { "completed": true, "status_str": "success" },
                            "outputs": {
                                "99": { "images": [{ "filename": "outpainted.png", "subfolder": "", "type": "output" }] }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/view",
                get(|| async {
                    // Mock ComfyUI renders solid cyan [0, 220, 240].
                    let mut buf = Cursor::new(Vec::new());
                    RgbImage::from_pixel(64, 64, Rgb([0, 220, 240]))
                        .write_to(&mut buf, ImageFormat::Png)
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

        // 300x300 square navy image -> outpaint to 4:3 (400x300: pad_left=50, pad_right=50).
        let orig_path = ws.path().join("square.png");
        RgbImage::from_pixel(300, 300, Rgb([30, 40, 90]))
            .save(&orig_path)
            .unwrap();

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

        let args: ImageGenArgs = crate::tools::parse_args(
            &json!({
                "action": "outpaint",
                "preset": "moss_image",
                "prompt": "wide cyberpunk street scene",
                "image": "square.png",
                "aspect_ratio": "4:3",
                "mask_feather": 20,
                "seed": 77
            }),
            Tool::NAME,
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("Outpainted 1 image(s)."), "got:\n{out}");
        assert!(out.contains("size: 400x300"), "got:\n{out}");
        assert!(out.contains("outpaint: 300x300 -> 400x300"), "got:\n{out}");
        assert!(out.contains("diff_diff=on"), "got:\n{out}");
        assert!(out.contains("denoise=1"), "got:\n{out}");

        // Verify uploaded RGB image + RGB soft mask have identical 16px-aligned dims.
        {
            let ups = uploaded_pngs.lock().unwrap();
            assert_eq!(ups.len(), 2);
            let up_img = image::load_from_memory(&ups[0]).unwrap();
            let up_mask = image::load_from_memory(&ups[1]).unwrap();
            assert_eq!(up_img.color(), image::ColorType::Rgb8);
            assert_eq!(up_mask.color(), image::ColorType::Rgb8);
            assert_eq!(up_img.dimensions(), up_mask.dimensions());
            assert_eq!(up_img.width() % 16, 0);
            assert_eq!(up_img.height() % 16, 0);
        }

        // Verify graph wiring & denoise=1.0.
        {
            let g = captured_graphs.lock().unwrap()[0].clone();
            let obj = g.as_object().unwrap();
            assert!(
                obj.values()
                    .any(|v| v["class_type"] == "DifferentialDiffusion")
            );
            let load_mask = obj
                .values()
                .find(|v| v["class_type"] == "LoadImageMask")
                .expect("LoadImageMask node");
            assert_eq!(load_mask["inputs"]["channel"], "red");
            let sampler = obj
                .values()
                .find(|v| v["class_type"] == "KSampler")
                .expect("KSampler node");
            assert_eq!(sampler["inputs"]["denoise"], 1.0);
        }

        // Verify final stitched PNG on disk: 400x300, exterior is cyan, interior is bit-exact navy!
        let saved = image::open(out_dir.path().join("outpainted.png"))
            .unwrap()
            .to_rgb8();
        assert_eq!(saved.dimensions(), (400, 300));
        // Left/right padded borders -> cyan [0, 220, 240].
        assert_eq!(saved.get_pixel(10, 150), &Rgb([0, 220, 240]));
        assert_eq!(saved.get_pixel(390, 150), &Rgb([0, 220, 240]));
        // Original interior (including unexpanded top & bottom edges at x=200) -> bit-exact navy [30, 40, 90]!
        assert_eq!(saved.get_pixel(200, 150), &Rgb([30, 40, 90]));
        assert_eq!(saved.get_pixel(200, 0), &Rgb([30, 40, 90]));
        assert_eq!(saved.get_pixel(200, 299), &Rgb([30, 40, 90]));

        handle.abort();
    }
}
