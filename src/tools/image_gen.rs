//! `image_gen` — generate and edit images via a local ComfyUI server.
//!
//! This tool encapsulates ComfyUI image workflows — standard text-to-image
//! (`generate`), Qwen Image 2.1 image editing (`edit`), and Krea2 Turbo
//! text-to-image (`krea2`) — (upload attached image when needed, submit a node
//! graph to `/prompt`, poll `/history/{id}` until it finishes, download the
//! output to the system temp dir, and report the saved image path or `/view`
//! URL) so callers no longer need the manual `curl`-based ComfyUI skill. It
//! supports selecting among multiple models (checkpoints) and a set of built-in
//! style presets, each of which supplies prompt modifiers plus sampling defaults
//! that explicit args can override.

use super::{
    AsyncTool, ToolContext, ToolMeta,
    executor::utils::http::{SsrfPolicy, build_pinned_client, validate_public_url},
};
use anyhow::{Context, Result, bail};
use reqwest::{Client, Url};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_SERVER_URL: &str = "http://localhost:8188";
const CLIENT_ID: &str = "archon";
/// Per-request timeout for the ComfyUI HTTP calls (submit + each poll). The
/// actual generation runs server-side; we only submit and poll, so this stays short.
const REQUEST_TIMEOUT_SECS: u64 = 30;
/// How long to keep polling `/history/{id}` before giving up on a generation.
const GENERATE_POLL_TIMEOUT_SECS: u64 = 180;
const GENERATE_POLL_INTERVAL_MS: u64 = 1000;
const DEFAULT_WIDTH: u32 = 1024;
const DEFAULT_HEIGHT: u32 = 1024;
const DEFAULT_FILENAME_PREFIX: &str = "image_gen";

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
const KREA2_DEFAULT_LORA: &str = "krea/krea2_darkbrush.safetensors";
const KREA2_DEFAULT_LORA_STRENGTH: f64 = 0.8;
const KREA2_DEFAULT_LORA_TRIGGER: &str = "muted minimalist sketch style";
const KREA2_DEFAULT_STEPS: u32 = 8;
const KREA2_DEFAULT_CFG: f64 = 1.0;
const KREA2_DEFAULT_SAMPLER: &str = "euler";
const KREA2_DEFAULT_SCHEDULER: &str = "simple";
const KREA2_DEFAULT_DENOISE: f64 = 1.0;
const KREA2_DEFAULT_FILENAME_PREFIX: &str = "Krea2_turbo";
const KREA2_DEFAULT_REFINE_PROMPT: bool = true;
const KREA2_SYSTEM_PROMPT: &str = "You are an expert prompt engineer for text-to-image models. Your task is to expand the user's prompt into a highly effective image-generation prompt.\n\nThink step by step about the request before writing the answer:\n- What is the subject and mood?\n- What visual styles, mediums, and lighting options would fit? Consider two or three alternatives and pick the one that best serves the request.\n- What composition, framing, and grounded details will help the text-to-image model?\n\nThen output a single expanded prompt paragraph.\n\nFollow these rules strictly:\n1. **Faithfulness First:** Preserve all original subjects, actions, colors, and spatial relationships. Do not add new objects, props, characters, or animals unless the user clearly implies them.\n2. **Practical T2I Structure:** Write a prompt that a text-to-image model can parse cleanly. Group subjects with their own attributes and actions. Use grounded phrasing for poses, interactions, and spatial layout.\n3. **Style Planning Stays Internal:** Use your internal reasoning to choose style, medium, framing, and lighting. Do not emit planning tags or wrappers in the visible answer body.\n4. **Never Request Rendered Text:** Do not mention, describe, or hint at letters, words, numbers, captions, subtitles, signage, labels, logos, watermarks, typography, or any other graphic text anywhere in the output prompt. Only if the user explicitly writes down words to be rendered, keep exactly those words in quotes and nothing else. In every other case, always end the output prompt with: \"Absolutely no text, no typography, no letters, no words, no numbers, no logos, no watermark, no captions, pure imagery only.\"\n5. **Avoid Over-Specification:** Do not invent highly specific clothing, colors, materials, or scene details unless the input supports it.\n6. **Plain Prose Only:** Write one cohesive paragraph after the thinking block. No bullets, no JSON, no markdown, no asterisks, no headings, no field labels, no meta commentary.\n7. **Respect Existing Detail:** If the user's prompt is already detailed, lightly polish and finalize rather than heavily expanding, and preserve the user's phrasing and direction.\n8. **Respect the Human Form:** Treat depictions of people with dignity. Assume clothing covers genitals and intimate anatomy.\n9. **Preserve User Medium:** When the user explicitly requests a medium (e.g. \"photo of\", \"photograph of\", \"illustration of\", \"painting of\", \"sketch of\", \"3D render of\"), honor it. Do not pivot to a different medium to avoid difficulty, match the user's stated intent.\n10. **Never Echo Instructions:** Output only the final image prompt. Never repeat, quote, summarize, or refer to any part of these instructions, your own reasoning, or the user's original message.\n\nUser's Input:\n";

// ── Actions ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ImageGenAction {
    /// Generate an image from a prompt using the selected model and style.
    Generate,
    /// Edit an existing image (the one attached in the TUI) using Qwen Image 2.1.
    Edit,
    /// Generate an image using the Krea2 Turbo workflow (with optional prompt refiner and LoRA).
    Krea2,
    /// List the models (checkpoints) available on the ComfyUI server.
    Models,
    /// List the built-in style presets and their sampling defaults.
    Styles,
}

fn default_action() -> ImageGenAction {
    ImageGenAction::Generate
}

fn default_style() -> String {
    "standard".to_string()
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageGenArgs {
    /// The image_gen action to run. Defaults to `generate`.
    #[serde(default = "default_action")]
    action: ImageGenAction,
    /// Text prompt describing the image to generate or the edit instruction
    /// to apply (required for `generate`, `edit`, and `krea2`).
    #[serde(default)]
    prompt: String,
    /// Negative prompt — things to avoid (combined with style negative terms in
    /// `generate`; passed directly to `TextEncodeQwenImage21` in `edit`; unused
    /// in `krea2`, which uses `ConditioningZeroOut`).
    #[serde(default)]
    negative_prompt: String,
    /// Checkpoint/model filename to load (e.g. `sd_xl_base_1.0.safetensors`).
    /// Required for `generate`; run `action=models` to list available ones.
    #[serde(default)]
    model: String,
    /// Style preset name (e.g. `standard`, `anime`, `photo`, `illustration`, `oil_painting`).
    /// Defaults to `standard`. Run `action=styles` to list them.
    #[serde(default = "default_style")]
    style: String,
    /// Output image width in pixels (default 1024).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    width: Option<u32>,
    /// Output image height in pixels (default 1024).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    height: Option<u32>,
    /// Random seed. Omit to use a fresh random seed on every run.
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u64"
    )]
    seed: Option<u64>,
    /// Sampling steps (default from the style preset, else 20).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_u32"
    )]
    steps: Option<u32>,
    /// CFG guidance scale (default from the style preset, else 7.0).
    #[serde(default)]
    cfg: Option<f64>,
    /// Sampler name (default from the style preset, else `euler`).
    #[serde(default)]
    sampler_name: String,
    /// Scheduler (default from the style preset, else `normal`).
    #[serde(default)]
    scheduler: String,
    /// Denoise strength in [0, 1] (default 1.0).
    #[serde(default)]
    denoise: Option<f64>,
    /// Filename prefix for the saved image (default `image_gen`).
    #[serde(default)]
    filename_prefix: String,
    /// ComfyUI server base URL (default http://localhost:8188).
    #[serde(default)]
    server_url: String,
    // ── Edit-specific fields ────────────────────────────────────────────────
    /// Input image filename on the ComfyUI server. When omitted, the most
    /// recent TUI attachment is uploaded automatically.
    #[serde(default)]
    image: String,
    /// UNET model filename for `edit` or `krea2` (defaults from the action's workflow).
    #[serde(default)]
    unet_name: String,
    /// CLIP model filename for `edit` or `krea2` (defaults from the action's workflow).
    #[serde(default)]
    clip_name: String,
    /// VAE model filename for `edit` or `krea2` (defaults from the action's workflow).
    #[serde(default)]
    vae_name: String,
    // ── Krea2-specific fields ───────────────────────────────────────────────
    /// Expand/refine the prompt via `TextGenerateV2` in `krea2` (default `true`).
    #[serde(default)]
    refine_prompt: Option<bool>,
    /// Enable the LoRA (`LoraLoaderModelOnly`) in `krea2`. Defaults to `false`
    /// unless `lora_name` is explicitly set.
    #[serde(default)]
    lora: Option<bool>,
    /// LoRA filename for `krea2` (default `krea/krea2_darkbrush.safetensors` when `lora=true`).
    #[serde(default)]
    lora_name: String,
    /// LoRA model strength for `krea2` (default `0.8`).
    #[serde(default)]
    lora_strength: Option<f64>,
    /// Trigger phrase appended to the prompt when LoRA is enabled in `krea2`
    /// (defaults to `"muted minimalist sketch style"` for the default LoRA).
    #[serde(default)]
    lora_trigger: String,
}

// ── Style presets ────────────────────────────────────────────────────────────

/// A named style preset: prompt modifiers plus sampling defaults. Explicit
/// `steps`/`cfg`/`sampler_name`/`scheduler` args always override these.
struct StylePreset {
    name: &'static str,
    description: &'static str,
    /// Positive-prompt modifiers appended to the user's prompt.
    positive: &'static str,
    /// Negative-prompt terms appended to the user's negative prompt.
    negative: &'static str,
    cfg: f64,
    steps: u32,
    sampler_name: &'static str,
    scheduler: &'static str,
}

const STYLES: &[StylePreset] = &[
    StylePreset {
        name: "standard",
        description: "Neutral baseline with no style modifiers.",
        positive: "",
        negative: "lowres, blurry, watermark, text, signature",
        cfg: 7.0,
        steps: 20,
        sampler_name: "euler",
        scheduler: "normal",
    },
    StylePreset {
        name: "anime",
        description: "Anime / illustration look with vibrant colors and clean lines.",
        positive: "anime style, vibrant colors, clean line art, detailed illustration",
        negative: "photorealistic, 3d render, realistic skin, photo",
        cfg: 6.5,
        steps: 25,
        sampler_name: "dpmpp_2m",
        scheduler: "karras",
    },
    StylePreset {
        name: "photo",
        description: "Photorealistic with natural lighting and sharp focus.",
        positive: "photorealistic, high detail, natural lighting, sharp focus, 8k uhd",
        negative: "anime, cartoon, illustration, painting, lowres",
        cfg: 4.5,
        steps: 30,
        sampler_name: "dpmpp_2m_sde_gpu",
        scheduler: "karras",
    },
    StylePreset {
        name: "illustration",
        description: "Clean digital illustration / concept art.",
        positive: "digital illustration, clean lines, detailed, professional concept art",
        negative: "photorealistic, 3d render, blurry",
        cfg: 6.0,
        steps: 25,
        sampler_name: "dpmpp_2m",
        scheduler: "karras",
    },
    StylePreset {
        name: "oil_painting",
        description: "Classical oil painting with textured brushstrokes.",
        positive: "oil painting, textured brushstrokes, classical fine art, rich colors",
        negative: "photorealistic, digital, 3d render, photo",
        cfg: 7.0,
        steps: 30,
        sampler_name: "euler",
        scheduler: "normal",
    },
];

fn find_style(name: &str) -> Option<&'static StylePreset> {
    let norm = name.trim().to_ascii_lowercase();
    STYLES.iter().find(|s| s.name == norm)
}

fn style_names() -> Vec<String> {
    STYLES.iter().map(|s| s.name.to_string()).collect()
}

// ── Resolved parameters ──────────────────────────────────────────────────────

/// Fully-resolved generation parameters after applying style defaults and
/// explicit overrides. Bundled into a struct to keep signatures small and the
/// resolution logic unit-testable without a live server.
#[derive(Debug)]
struct Resolved {
    model: String,
    positive: String,
    negative: String,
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

/// A single generated image plus where (if anywhere) it was saved locally.
#[derive(Debug)]
struct SavedImage {
    filename: String,
    subfolder: String,
    typ: String,
    /// Absolute path in the system temp dir if the bytes were downloaded and
    /// written; `None` when the download failed (fall back to the ComfyUI `/view` URL).
    local_path: Option<PathBuf>,
}

fn resolve_params(args: &ImageGenArgs) -> Result<Resolved> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` is required for image_gen generate.");
    }
    let model = args.model.trim();
    if model.is_empty() {
        bail!(
            "A `model` (checkpoint filename) is required. Run image_gen with action=models to list the checkpoints available on your ComfyUI server."
        );
    }
    let style = find_style(&args.style).ok_or_else(|| {
        anyhow::anyhow!(
            "Unknown style '{}'. Available styles: {}.",
            args.style,
            style_names().join(", ")
        )
    })?;

    let positive = if style.positive.is_empty() {
        args.prompt.trim().to_string()
    } else {
        format!("{} {}", args.prompt.trim(), style.positive)
    };
    let mut neg_parts: Vec<&str> = Vec::new();
    if !args.negative_prompt.trim().is_empty() {
        neg_parts.push(args.negative_prompt.trim());
    }
    if !style.negative.is_empty() {
        neg_parts.push(style.negative);
    }
    let negative = neg_parts.join(", ");

    Ok(Resolved {
        model: model.to_string(),
        positive,
        negative,
        width: args.width.unwrap_or(DEFAULT_WIDTH),
        height: args.height.unwrap_or(DEFAULT_HEIGHT),
        seed: args.seed.unwrap_or_else(random_seed),
        steps: args.steps.unwrap_or(style.steps),
        cfg: args.cfg.unwrap_or(style.cfg),
        sampler_name: if args.sampler_name.trim().is_empty() {
            style.sampler_name.to_string()
        } else {
            args.sampler_name.trim().to_string()
        },
        scheduler: if args.scheduler.trim().is_empty() {
            style.scheduler.to_string()
        } else {
            args.scheduler.trim().to_string()
        },
        denoise: args.denoise.unwrap_or(1.0),
        filename_prefix: if args.filename_prefix.trim().is_empty() {
            DEFAULT_FILENAME_PREFIX.to_string()
        } else {
            args.filename_prefix.trim().to_string()
        },
    })
}

// ── Edit action ─────────────────────────────────────────────────────────────

/// Fully-resolved parameters for the Qwen Image 2.1 edit action.
#[derive(Debug)]
struct ResolvedEdit {
    unet_name: String,
    clip_name: String,
    vae_name: String,
    /// The ComfyUI server-side filename of the input image (after upload).
    input_image: String,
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
    let use_custom_size = args.width.is_some() || args.height.is_some();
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
        input_image: String::new(), // filled in at runtime after upload
        prompt: args.prompt.trim().to_string(),
        negative_prompt: args.negative_prompt.trim().to_string(),
        use_custom_size,
        width: args.width.unwrap_or(DEFAULT_WIDTH),
        height: args.height.unwrap_or(DEFAULT_HEIGHT),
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

// ── Krea2 Turbo action ───────────────────────────────────────────────────────

/// Fully-resolved parameters for the Krea2 Turbo generation action.
#[derive(Debug)]
struct ResolvedKrea2 {
    unet_name: String,
    clip_name: String,
    vae_name: String,
    prompt: String,
    refine_prompt: bool,
    lora_name: Option<String>,
    lora_strength: f64,
    lora_trigger: String,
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

/// Resolve Krea2 Turbo parameters from args, applying defaults from `krea2.json`.
fn resolve_krea2_params(args: &ImageGenArgs) -> Result<ResolvedKrea2> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` is required for image_gen krea2.");
    }

    let requested_lora = args.lora_name.trim();
    let lora_enabled = match args.lora {
        Some(flag) => flag,
        None => !requested_lora.is_empty(),
    };
    let (lora_name, lora_trigger) = if lora_enabled {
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
        (Some(name), trigger)
    } else {
        (None, String::new())
    };

    Ok(ResolvedKrea2 {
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
        vae_name: if args.vae_name.trim().is_empty() {
            KREA2_DEFAULT_VAE.to_string()
        } else {
            args.vae_name.trim().to_string()
        },
        prompt: args.prompt.trim().to_string(),
        refine_prompt: args.refine_prompt.unwrap_or(KREA2_DEFAULT_REFINE_PROMPT),
        lora_name,
        lora_strength: args.lora_strength.unwrap_or(KREA2_DEFAULT_LORA_STRENGTH),
        lora_trigger,
        width: args.width.unwrap_or(DEFAULT_WIDTH),
        height: args.height.unwrap_or(DEFAULT_HEIGHT),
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

// ── ComfyUI node graph ───────────────────────────────────────────────────────

/// Build a standard txt2img ComfyUI node graph.
///
/// Node wiring (per ComfyUI conventions):
/// - `CheckpointLoaderSimple` outputs `[0]=model`, `[1]=clip`, `[2]=vae`
/// - `KSampler` consumes model / positive / negative / latent_image
/// - `VAEDecode` decodes samples using the checkpoint's vae
/// - `SaveImage` writes the result with the given filename prefix
fn build_prompt_graph(p: &Resolved) -> Value {
    json!({
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": p.model }
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": p.positive, "clip": ["1", 1] }
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": p.negative, "clip": ["1", 1] }
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": p.seed,
                "steps": p.steps,
                "cfg": p.cfg,
                "sampler_name": p.sampler_name,
                "scheduler": p.scheduler,
                "denoise": p.denoise,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0]
            }
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["5", 0], "vae": ["1", 2] }
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": { "images": ["6", 0], "filename_prefix": p.filename_prefix }
        }
    })
}

/// Build a Qwen Image 2.1 image-editing ComfyUI node graph.
///
/// Node wiring:
/// - `UNETLoader` / `CLIPLoader` / `VAELoader` load the Qwen Image 2.1 models
/// - `LoadImage` loads the reference image (must be pre-uploaded to ComfyUI)
/// - `TextEncodeQwenImage21` encodes prompt + reference image → [0]=positive, [1]=negative, [2]=latent
/// - `QwenImage21Cache` wraps the UNET model for efficient sampling
/// - `KSampler` samples using the encoded conditioning and latent
/// - `ComfySwitchNode` selects the encoded-image latent by default (`switch=false`),
///   or `EmptyLatentImage` (`switch=true`) when explicit `width`/`height` are requested
/// - `VAEDecode` decodes samples
/// - `SaveImage` writes the PNG result
fn build_edit_graph(p: &ResolvedEdit) -> Value {
    json!({
        "1": {
            "class_type": "UNETLoader",
            "inputs": { "unet_name": p.unet_name, "weight_dtype": "default" }
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": p.clip_name, "type": "qwen_image", "device": "default" }
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.vae_name }
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": { "image": p.input_image }
        },
        "5": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "prompt": p.prompt,
                "negative_prompt": p.negative_prompt,
                "resolution": 0,
                "clip": ["2", 0],
                "images.image_1": ["4", 0],
                "vae": ["3", 0]
            }
        },
        "6": {
            "class_type": "QwenImage21Cache",
            "inputs": { "device": "auto", "dtype": "default", "model": ["1", 0] }
        },
        "7": {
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
        },
        "8": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": p.use_custom_size,
                "on_false": ["5", 2],
                "on_true": ["9", 0]
            }
        },
        "9": {
            "class_type": "EmptyLatentImage",
            "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
        },
        "10": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["7", 0], "vae": ["3", 0] }
        },
        "11": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": p.filename_prefix,
                "images": ["10", 0]
            }
        }
    })
}

/// Build a Krea2 Turbo text-to-image ComfyUI node graph (matching `krea2.json`).
///
/// Optional nodes (`LoraLoaderModelOnly`, `TextGenerateV2`, trigger
/// `StringConcatenate`) are only inserted when enabled so ComfyUI skips them
/// unconditionally regardless of `ComfySwitchNode` lazy-evaluation support.
fn build_krea2_graph(p: &ResolvedKrea2) -> Value {
    let mut graph = serde_json::Map::new();
    graph.insert(
        "1".into(),
        json!({
            "class_type": "UNETLoader",
            "inputs": { "unet_name": p.unet_name, "weight_dtype": "default" }
        }),
    );
    graph.insert(
        "2".into(),
        json!({
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": p.clip_name, "type": "krea2", "device": "default" }
        }),
    );
    graph.insert(
        "3".into(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.vae_name }
        }),
    );

    let model_out = if let Some(lora) = &p.lora_name {
        graph.insert(
            "4".into(),
            json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": lora,
                    "strength_model": p.lora_strength,
                    "model": ["1", 0]
                }
            }),
        );
        json!(["4", 0])
    } else {
        json!(["1", 0])
    };

    let has_trigger = p.lora_name.is_some() && !p.lora_trigger.is_empty();
    let prompt_input = if p.refine_prompt {
        graph.insert(
            "5".into(),
            json!({
                "class_type": "TextGenerateV2",
                "inputs": {
                    "prompt": format!("{KREA2_SYSTEM_PROMPT}{}", p.prompt),
                    "max_length": 512,
                    "sampling_mode": "on",
                    "sampling_mode.temperature": 0.7,
                    "sampling_mode.top_k": 64,
                    "sampling_mode.top_p": 0.95,
                    "sampling_mode.min_p": 0.05,
                    "sampling_mode.repetition_penalty": 1.05,
                    "sampling_mode.presence_penalty": 0,
                    "sampling_mode.seed": 0,
                    "thinking": false,
                    "use_default_template": true,
                    "mtp": "auto",
                    "clip": ["2", 0]
                }
            }),
        );
        if has_trigger {
            graph.insert(
                "6".into(),
                json!({
                    "class_type": "StringConcatenate",
                    "inputs": {
                        "string_a": ["5", 0],
                        "string_b": p.lora_trigger,
                        "delimiter": ", "
                    }
                }),
            );
            json!(["6", 0])
        } else {
            json!(["5", 0])
        }
    } else if has_trigger {
        json!(format!("{}, {}", p.prompt, p.lora_trigger))
    } else {
        json!(p.prompt)
    };

    graph.insert(
        "7".into(),
        json!({
            "class_type": "CLIPTextEncode",
            "inputs": { "text": prompt_input, "clip": ["2", 0] }
        }),
    );
    graph.insert(
        "8".into(),
        json!({
            "class_type": "ConditioningZeroOut",
            "inputs": { "conditioning": ["7", 0] }
        }),
    );
    graph.insert(
        "9".into(),
        json!({
            "class_type": "EmptyLatentImage",
            "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
        }),
    );
    graph.insert(
        "10".into(),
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
                "positive": ["7", 0],
                "negative": ["8", 0],
                "latent_image": ["9", 0]
            }
        }),
    );
    graph.insert(
        "11".into(),
        json!({
            "class_type": "VAEDecode",
            "inputs": { "samples": ["10", 0], "vae": ["3", 0] }
        }),
    );
    graph.insert(
        "12".into(),
        json!({
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": p.filename_prefix, "images": ["11", 0] }
        }),
    );
    Value::Object(graph)
}

// ── HTTP helpers ─────────────────────────────────────────────────────────────

/// Resolve the ComfyUI base URL and build an SSRF-checked, IP-pinned client.
async fn build_client(server_url: &str, ctx: &ToolContext) -> Result<(Client, Url)> {
    let base_raw = if server_url.trim().is_empty() {
        DEFAULT_SERVER_URL
    } else {
        server_url.trim()
    };
    let mut base = Url::parse(base_raw)
        .with_context(|| format!("Invalid ComfyUI server URL: '{base_raw}'"))?;
    // Ensure the base path ends with '/' so that `Url::join("prompt")` appends
    // rather than replacing the last segment (e.g. `http://host/comfyui/prompt`
    // instead of `http://host/prompt`).
    if !base.path().ends_with('/') {
        base.set_path(&format!("{}/", base.path().trim_end_matches('/')));
    }
    let policy = SsrfPolicy::from_config(
        ctx.config.app.http_allow_private,
        &ctx.config.app.http_allowed_cidrs,
    );
    let addrs = validate_public_url(&base, &policy)
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "ComfyUI server '{base}' is not reachable: {e}. For a local server, set app.http_allow_private=true or add its CIDR (e.g. \"127.0.0.1/32\") to app.http_allowed_cidrs in your config."
            )
        })?;
    let client = build_pinned_client(&base, &addrs)?;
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

/// Upload a local image file to ComfyUI's `/upload/image` endpoint and return
/// the server-side filename that can be referenced in a `LoadImage` node.
async fn upload_image(client: &Client, base: &Url, local_path: &Path) -> Result<String> {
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
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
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

/// Submit a workflow graph to ComfyUI, poll until completion, and download all
/// output images. Shared by both `generate` and `edit` actions.
async fn submit_and_collect(client: &Client, base: &Url, graph: Value) -> Result<Vec<SavedImage>> {
    // 1. Submit the workflow.
    let prompt_url = base
        .join("prompt")
        .with_context(|| "Failed to build /prompt URL")?;
    let body = json!({ "prompt": graph, "client_id": CLIENT_ID }).to_string();
    let resp = client
        .post(prompt_url)
        .body(body)
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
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
    let prompt_id = parsed
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("ComfyUI /prompt response missing 'prompt_id': {text}"))?
        .to_string();

    // 2. Poll until the workflow completes (or times out).
    let history_url = base
        .join(&format!("history/{prompt_id}"))
        .with_context(|| "Failed to build /history URL")?;
    let deadline = Instant::now() + Duration::from_secs(GENERATE_POLL_TIMEOUT_SECS);
    loop {
        let resp = client
            .get(history_url.clone())
            .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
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
        if let Some(entry) = hist.get(prompt_id.as_str()) {
            // Surface a hard failure early instead of polling to the deadline.
            if let Some(status_str) = entry
                .get("status")
                .and_then(|s| s.get("status_str"))
                .and_then(Value::as_str)
                && (status_str == "error" || status_str == "failure")
            {
                let detail = entry
                    .get("status")
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                bail!("ComfyUI generation failed (prompt_id={prompt_id}): {detail}");
            }
            if let Some(outputs) = entry.get("outputs") {
                let images = extract_images(outputs);
                if !images.is_empty() {
                    let mut saved: Vec<SavedImage> = Vec::with_capacity(images.len());
                    for (filename, subfolder, typ) in images {
                        let local_path = download_and_save(
                            client,
                            base,
                            &filename,
                            &subfolder,
                            &typ,
                            std::env::temp_dir().as_path(),
                        )
                        .await;
                        saved.push(SavedImage {
                            filename,
                            subfolder,
                            typ,
                            local_path,
                        });
                    }
                    return Ok(saved);
                }
            }
        }
        if Instant::now() >= deadline {
            bail!(
                "Timed out after {GENERATE_POLL_TIMEOUT_SECS}s waiting for ComfyUI to finish (prompt_id={prompt_id}). The image may still be rendering — check the ComfyUI UI or retry."
            );
        }
        tokio::time::sleep(Duration::from_millis(GENERATE_POLL_INTERVAL_MS)).await;
    }
}

// ── Actions: generate / models / styles ──────────────────────────────────────

async fn run_generate(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_params(args)?;
    let graph = build_prompt_graph(&params);

    let (client, base) = build_client(&args.server_url, ctx).await?;
    let saved = submit_and_collect(&client, &base, graph).await?;
    Ok(format_generate_result(&base, &params, &saved))
}

/// Run the Qwen Image 2.1 image-editing action.
///
/// Resolves the input image (from TUI attachments or an explicit filename),
/// uploads it to ComfyUI if needed, builds the edit graph, and runs the
/// shared submit/poll/download pipeline.
async fn run_edit(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut params = resolve_edit_params(args)?;

    // Resolve the input image before connecting to ComfyUI so a missing
    // attachment fails fast with an actionable error instead of an SSRF/DNS
    // failure.
    let local_attachment = if args.image.trim().is_empty() {
        let attachment = ctx.attachment_paths().await.into_iter().last().ok_or_else(|| {
            anyhow::anyhow!(
                "No attached image found. Attach an image in the TUI first, or pass `image=<filename>` with a file already on the ComfyUI server."
            )
        })?;
        Some(attachment)
    } else {
        params.input_image = args.image.trim().to_string();
        None
    };

    let (client, base) = build_client(&args.server_url, ctx).await?;

    if let Some(attachment) = local_attachment {
        params.input_image = upload_image(&client, &base, &attachment).await?;
    }

    let graph = build_edit_graph(&params);
    let saved = submit_and_collect(&client, &base, graph).await?;
    Ok(format_edit_result(&base, &params, &saved))
}

/// Run the Krea2 Turbo text-to-image action.
async fn run_krea2(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_krea2_params(args)?;
    let graph = build_krea2_graph(&params);

    let (client, base) = build_client(&args.server_url, ctx).await?;
    let saved = submit_and_collect(&client, &base, graph).await?;
    Ok(format_krea2_result(&base, &params, &saved))
}

fn format_saved_images(out: &mut String, base: &Url, images: &[SavedImage]) {
    for img in images {
        if let Some(local) = &img.local_path {
            // Saved to the system temp dir — the TUI detects the image path and
            // opens it with mpv on Enter (see ui/open.rs).
            let _ = writeln!(out, "  image: {}", local.display());
            let _ = writeln!(
                out,
                "    (saved locally — press Enter in the TUI to open with mpv)"
            );
        } else {
            let url = view_url(base, &img.filename, &img.subfolder, &img.typ);
            let _ = writeln!(out, "  image: {}", img.filename);
            let _ = writeln!(out, "    view: {url}");
            let _ = writeln!(
                out,
                "    (could not download locally — open the URL in a browser)"
            );
        }
    }
}

/// Format the result of a Krea2 Turbo generation for display.
fn format_krea2_result(base: &Url, p: &ResolvedKrea2, images: &[SavedImage]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Generated {} image(s) via Krea2 Turbo.", images.len());
    let _ = writeln!(out, "  unet: {}", p.unet_name);
    let _ = writeln!(out, "  clip: {}", p.clip_name);
    let _ = writeln!(out, "  vae: {}", p.vae_name);
    if let Some(lora) = &p.lora_name {
        let _ = writeln!(out, "  lora: {} (strength={})", lora, p.lora_strength);
        if !p.lora_trigger.is_empty() {
            let _ = writeln!(out, "  lora_trigger: {}", p.lora_trigger);
        }
    }
    let _ = writeln!(out, "  refine_prompt: {}", p.refine_prompt);
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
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
    let _ = writeln!(out, "  input_image: {}", p.input_image);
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

fn format_generate_result(base: &Url, p: &Resolved, images: &[SavedImage]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Generated {} image(s) via ComfyUI.", images.len());
    let _ = writeln!(out, "  model: {}", p.model);
    let _ = writeln!(out, "  size: {}x{}  seed: {}", p.width, p.height, p.seed);
    let _ = writeln!(
        out,
        "  sampling: steps={} cfg={} sampler={} scheduler={} denoise={}",
        p.steps, p.cfg, p.sampler_name, p.scheduler, p.denoise
    );
    let _ = writeln!(out, "  positive: {}", p.positive);
    if !p.negative.is_empty() {
        let _ = writeln!(out, "  negative: {}", p.negative);
    }
    let _ = writeln!(out, "  filename_prefix: {}", p.filename_prefix);
    out.push('\n');
    format_saved_images(&mut out, base, images);
    out.trim_end().to_string()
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
/// the system temp dir so the TUI can open it locally (with `mpv`) instead of
/// relying on a browser. Best-effort: returns `None` on any failure so callers
/// can fall back to the remote `/view` URL.
async fn download_and_save(
    client: &Client,
    base: &Url,
    filename: &str,
    subfolder: &str,
    typ: &str,
    root: &Path,
) -> Option<PathBuf> {
    let url = view_url(base, filename, subfolder, typ);
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    if bytes.is_empty() {
        return None;
    }
    let dest = dest_path(root, filename).ok()?;
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await.ok()?;
    }
    tokio::fs::write(&dest, &bytes).await.ok()?;
    Some(dest)
}

async fn run_models(args: &ImageGenArgs, ctx: &ToolContext) -> Result<String> {
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let url = base
        .join("object_info/CheckpointLoaderSimple")
        .with_context(|| "Failed to build object_info URL")?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
        .send()
        .await
        .with_context(|| "Failed to GET ComfyUI /object_info/CheckpointLoaderSimple")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .context("Failed to read object_info response body")?;
    if !status.is_success() {
        bail!("ComfyUI object_info returned HTTP {status}: {text}");
    }
    let parsed: Value = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON from ComfyUI object_info: {text}"))?;
    // ComfyUI's object_info returns `ckpt_name` as a two-element array:
    //   [ ["model_a.safetensors", "model_b.safetensors", ...], {"tooltip": "..."} ]
    // We need the first element (the actual list of filenames).
    let names = parsed
        .get("CheckpointLoaderSimple")
        .and_then(|v| v.get("input"))
        .and_then(|v| v.get("required"))
        .and_then(|v| v.get("ckpt_name"))
        .and_then(Value::as_array)
        .and_then(|outer| outer.first())
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if names.is_empty() {
        return Ok("No checkpoints found on the ComfyUI server.".to_string());
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Available models (checkpoints) — {} total:",
        names.len()
    );
    for name in &names {
        let _ = writeln!(out, "  - {name}");
    }
    Ok(out.trim_end().to_string())
}

fn run_styles() -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Available style presets (pass via `style=`):");
    for s in STYLES {
        let _ = writeln!(out, "  - {} — {}", s.name, s.description);
        let _ = writeln!(
            out,
            "      cfg={} steps={} sampler={} scheduler={}",
            s.cfg, s.steps, s.sampler_name, s.scheduler
        );
        if !s.positive.is_empty() {
            let _ = writeln!(out, "      positive: {}", s.positive);
        }
        if !s.negative.is_empty() {
            let _ = writeln!(out, "      negative: {}", s.negative);
        }
    }
    out.trim_end().to_string()
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

fn format_prompt_label(action: &str, args: &Value) -> String {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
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

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "image_gen";
    const DESCRIPTION: &'static str = "Generate or edit images via a local ComfyUI server. Actions: `generate` (default — create an image from a prompt with selectable models and style presets), `edit` (apply an edit instruction to the attached TUI image using Qwen Image 2.1), `krea2` (generate an image using the Krea2 Turbo workflow with optional prompt refiner and LoRA), `models` (list available checkpoints), `styles` (list built-in style presets). Encapsulates the full ComfyUI submit/poll flow.";
    const SUBACTIONS: &'static [&'static str] = &["generate", "edit", "krea2", "models", "styles"];
    const DEFAULT_ACTION: Option<&'static str> = Some("generate");
    const PARAM_HINT: &'static str = "<generate|edit|krea2|models|styles> [prompt=...] [model=...] [style=...] [image=...] [width=..] [height=..] [seed=..] [refine_prompt=..] [lora=..]";
    const SHORT_SUMMARY: &'static str = "Generate or edit images via ComfyUI (generate, edit with Qwen Image 2.1, krea2 turbo, list models, list styles).";
    type Args = ImageGenArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("generate")
        {
            "edit" => &["prompt", "image"],
            "krea2" => &["prompt"],
            "models" | "styles" => &[],
            _ => &["prompt", "model", "style"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("generate");
        match action {
            "models" => Some("models".to_string()),
            "styles" => Some("styles".to_string()),
            "edit" => Some(format_prompt_label("edit", args)),
            "krea2" => Some(format_prompt_label("krea2", args)),
            _ => {
                let model = args
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let style = args
                    .get("style")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if model.is_empty() && style.is_empty() {
                    Some("generate".to_string())
                } else {
                    let m = if model.is_empty() { "-" } else { model };
                    let s = if style.is_empty() { "-" } else { style };
                    Some(format!("generate [model={m} style={s}]"))
                }
            }
        }
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            ImageGenAction::Generate => run_generate(&args, ctx).await,
            ImageGenAction::Edit => run_edit(&args, ctx).await,
            ImageGenAction::Krea2 => run_krea2(&args, ctx).await,
            ImageGenAction::Models => run_models(&args, ctx).await,
            ImageGenAction::Styles => Ok(run_styles()),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn resolved(model: &str, positive: &str, negative: &str) -> Resolved {
        Resolved {
            model: model.into(),
            positive: positive.into(),
            negative: negative.into(),
            width: 512,
            height: 768,
            seed: 42,
            steps: 20,
            cfg: 7.0,
            sampler_name: "euler".into(),
            scheduler: "normal".into(),
            denoise: 1.0,
            filename_prefix: "image_gen".into(),
        }
    }

    #[test]
    fn build_prompt_graph_has_expected_nodes_and_wiring() {
        let p = resolved("model.safetensors", "a cat", "blurry");
        let g = build_prompt_graph(&p);
        let obj = g.as_object().unwrap();
        assert_eq!(obj.len(), 7);

        // Checkpoint loader.
        assert_eq!(obj["1"]["class_type"], "CheckpointLoaderSimple");
        assert_eq!(obj["1"]["inputs"]["ckpt_name"], "model.safetensors");

        // Positive/negative CLIP encodes wired to clip output [1].
        assert_eq!(obj["2"]["class_type"], "CLIPTextEncode");
        assert_eq!(obj["2"]["inputs"]["text"], "a cat");
        assert_eq!(obj["2"]["inputs"]["clip"], json!(["1", 1]));

        // KSampler wiring.
        let ks = &obj["5"]["inputs"];
        assert_eq!(ks["seed"], 42);
        assert_eq!(ks["steps"], 20);
        assert_eq!(ks["cfg"], 7.0);
        assert_eq!(ks["sampler_name"], "euler");
        assert_eq!(ks["scheduler"], "normal");
        assert_eq!(ks["denoise"], 1.0);
        assert_eq!(ks["model"], json!(["1", 0]));
        assert_eq!(ks["positive"], json!(["2", 0]));
        assert_eq!(ks["negative"], json!(["3", 0]));
        assert_eq!(ks["latent_image"], json!(["4", 0]));

        // VAE decode uses the checkpoint's vae output [2].
        assert_eq!(obj["6"]["inputs"]["vae"], json!(["1", 2]));

        // Save image prefix.
        assert_eq!(obj["7"]["class_type"], "SaveImage");
        assert_eq!(obj["7"]["inputs"]["filename_prefix"], "image_gen");
    }

    #[test]
    fn find_style_resolves_known_and_rejects_unknown() {
        assert!(find_style("standard").is_some());
        assert!(find_style("Anime").is_some()); // case-insensitive
        assert!(find_style("  photo ").is_some()); // trims whitespace
        assert!(find_style("does_not_exist").is_none());
    }

    #[test]
    fn style_presets_have_sane_defaults() {
        for s in STYLES {
            assert!(!s.name.is_empty());
            assert!(s.steps > 0);
            assert!(s.cfg > 0.0);
            assert!(!s.sampler_name.is_empty());
            assert!(!s.scheduler.is_empty());
        }
    }

    #[test]
    fn resolve_params_applies_style_defaults_and_overrides() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "prompt": "a cat",
            "model": "m.safetensors",
            "style": "photo"
        }))
        .unwrap();
        let p = resolve_params(&args).unwrap();
        assert_eq!(p.model, "m.safetensors");
        assert!(p.positive.starts_with("a cat"));
        assert!(p.positive.contains("photorealistic")); // style modifier appended
        assert_eq!(p.cfg, 4.5); // photo preset cfg
        assert_eq!(p.steps, 30); // photo preset steps
        assert_eq!(p.sampler_name, "dpmpp_2m_sde_gpu");
        assert_eq!(p.scheduler, "karras");
        assert_eq!(p.width, DEFAULT_WIDTH);
        assert_eq!(p.height, DEFAULT_HEIGHT);
        assert_eq!(p.denoise, 1.0);

        // Explicit overrides win over style defaults.
        let args2: ImageGenArgs = serde_json::from_value(json!({
            "prompt": "a cat",
            "model": "m.safetensors",
            "style": "photo",
            "cfg": 9.0,
            "steps": 50
        }))
        .unwrap();
        let p2 = resolve_params(&args2).unwrap();
        assert_eq!(p2.cfg, 9.0);
        assert_eq!(p2.steps, 50);
    }

    #[test]
    fn resolve_params_requires_prompt_and_model() {
        let no_prompt: ImageGenArgs = serde_json::from_value(json!({ "model": "m" })).unwrap();
        assert!(resolve_params(&no_prompt).is_err());

        let no_model: ImageGenArgs = serde_json::from_value(json!({ "prompt": "a cat" })).unwrap();
        assert!(resolve_params(&no_model).is_err());

        let bad_style: ImageGenArgs =
            serde_json::from_value(json!({ "prompt": "a cat", "model": "m", "style": "nope" }))
                .unwrap();
        let err = resolve_params(&bad_style).unwrap_err().to_string();
        assert!(err.contains("Unknown style"), "unexpected: {err}");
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
    fn format_generate_result_shows_local_path_when_saved() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let p = resolved("m.safetensors", "a cat", "blurry");
        let img = SavedImage {
            filename: "image_gen_00004_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/image_gen_00004_.png")),
        };
        let out = format_generate_result(&base, &p, &[img]);
        // Local path is surfaced so the TUI can open it with mpv.
        assert!(
            out.contains("/tmp/image_gen_00004_.png"),
            "unexpected: {out}"
        );
        assert!(out.contains("saved locally"), "unexpected: {out}");
        // No remote /view URL is emitted when the file was saved locally.
        assert!(!out.contains("/view?"), "unexpected: {out}");
    }

    #[test]
    fn format_generate_result_falls_back_to_url_when_not_saved() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let p = resolved("m.safetensors", "a cat", "blurry");
        let img = SavedImage {
            filename: "image_gen_00004_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: None,
        };
        let out = format_generate_result(&base, &p, &[img]);
        // Filename + remote /view URL are emitted as the fallback.
        assert!(out.contains("image_gen_00004_.png"), "unexpected: {out}");
        assert!(
            out.contains("/view?filename=image_gen_00004_.png"),
            "unexpected: {out}"
        );
        assert!(
            out.contains("could not download locally"),
            "unexpected: {out}"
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
    fn args_reject_unknown_fields() {
        let err = crate::tools::deserialize_tool_args(
            "image_gen",
            &json!({ "prompt": "a cat", "bogus_field": 1 }),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unknown field `bogus_field`"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn args_default_action_is_generate_and_accept_numeric_strings() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "prompt": "a cat",
            "model": "m.safetensors",
            "width": "512",
            "seed": "42"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Generate);
        assert_eq!(args.width, Some(512));
        assert_eq!(args.seed, Some(42));
        assert_eq!(args.style, "standard");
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
            input_image: input_image.into(),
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
        let g = build_edit_graph(&p);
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
        let g_custom = build_edit_graph(&p);
        assert_eq!(g_custom["8"]["inputs"]["switch"], true);
        assert_eq!(g_custom["9"]["inputs"]["width"], 512);
        assert_eq!(g_custom["9"]["inputs"]["height"], 768);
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

    #[test]
    fn format_edit_result_reports_auto_vs_custom_size_and_negative_prompt() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_edit("input.png", "change shirt to blue");
        let img = SavedImage {
            filename: "image_edit_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/image_edit_00001_.png")),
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
        assert_eq!(Tool::positional_keys("generate", &empty), &["action"]);
        // A non-action token defaults to generate's positional order.
        assert_eq!(
            Tool::positional_keys("a cat", &empty),
            &["prompt", "model", "style"]
        );

        empty.insert("action".into(), json!("edit"));
        assert_eq!(
            Tool::positional_keys("make it blue", &empty),
            &["prompt", "image"]
        );

        empty.insert("action".into(), json!("models"));
        assert!(Tool::positional_keys("extra", &empty).is_empty());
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
        let uploaded = upload_image(&client, &base, &img_path).await.unwrap();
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

    // ── Krea2 Turbo action tests ─────────────────────────────────────────────

    fn resolved_krea2(prompt: &str) -> ResolvedKrea2 {
        ResolvedKrea2 {
            unet_name: KREA2_DEFAULT_UNET.to_string(),
            clip_name: KREA2_DEFAULT_CLIP.to_string(),
            vae_name: KREA2_DEFAULT_VAE.to_string(),
            prompt: prompt.into(),
            refine_prompt: true,
            lora_name: None,
            lora_strength: KREA2_DEFAULT_LORA_STRENGTH,
            lora_trigger: String::new(),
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
    fn build_krea2_graph_default_refines_prompt_without_lora() {
        let p = resolved_krea2("a martini glass with ink doodles");
        let g = build_krea2_graph(&p);
        let obj = g.as_object().unwrap();

        assert_eq!(obj["1"]["class_type"], "UNETLoader");
        assert_eq!(obj["1"]["inputs"]["unet_name"], KREA2_DEFAULT_UNET);
        assert_eq!(obj["2"]["class_type"], "CLIPLoader");
        assert_eq!(obj["2"]["inputs"]["clip_name"], KREA2_DEFAULT_CLIP);
        assert_eq!(obj["2"]["inputs"]["type"], "krea2");
        assert_eq!(obj["3"]["class_type"], "VAELoader");
        assert_eq!(obj["3"]["inputs"]["vae_name"], KREA2_DEFAULT_VAE);

        // No LoRA or trigger concat nodes when LoRA is disabled.
        assert!(!obj.contains_key("4"));
        assert!(!obj.contains_key("6"));

        // TextGenerateV2 expands the prompt with the workflow system prompt.
        let tg = &obj["5"];
        assert_eq!(tg["class_type"], "TextGenerateV2");
        let tg_prompt = tg["inputs"]["prompt"].as_str().unwrap();
        assert!(tg_prompt.starts_with(KREA2_SYSTEM_PROMPT));
        assert!(tg_prompt.ends_with("a martini glass with ink doodles"));
        assert_eq!(tg["inputs"]["clip"], json!(["2", 0]));
        assert_eq!(tg["inputs"]["max_length"], 512);
        assert_eq!(tg["inputs"]["thinking"], false);

        // CLIPTextEncode consumes refined text; ConditioningZeroOut is negative.
        assert_eq!(obj["7"]["inputs"]["text"], json!(["5", 0]));
        assert_eq!(obj["8"]["class_type"], "ConditioningZeroOut");
        assert_eq!(obj["8"]["inputs"]["conditioning"], json!(["7", 0]));

        // KSampler reads UNET directly when LoRA is disabled.
        let ks = &obj["10"]["inputs"];
        assert_eq!(ks["model"], json!(["1", 0]));
        assert_eq!(ks["positive"], json!(["7", 0]));
        assert_eq!(ks["negative"], json!(["8", 0]));
        assert_eq!(ks["latent_image"], json!(["9", 0]));
        assert_eq!(ks["steps"], 8);
        assert_eq!(ks["cfg"], 1.0);
        assert_eq!(ks["sampler_name"], "euler");
        assert_eq!(ks["scheduler"], "simple");

        assert_eq!(obj["12"]["class_type"], "SaveImage");
        assert_eq!(obj["12"]["inputs"]["filename_prefix"], "Krea2_turbo");
    }

    #[test]
    fn build_krea2_graph_with_lora_and_refiner_wires_trigger_concat() {
        let mut p = resolved_krea2("a forest cabin");
        p.lora_name = Some(KREA2_DEFAULT_LORA.to_string());
        p.lora_strength = 0.75;
        p.lora_trigger = KREA2_DEFAULT_LORA_TRIGGER.to_string();

        let g = build_krea2_graph(&p);
        let obj = g.as_object().unwrap();

        assert_eq!(obj["4"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(obj["4"]["inputs"]["lora_name"], KREA2_DEFAULT_LORA);
        assert_eq!(obj["4"]["inputs"]["strength_model"], 0.75);
        assert_eq!(obj["4"]["inputs"]["model"], json!(["1", 0]));
        assert_eq!(obj["10"]["inputs"]["model"], json!(["4", 0]));

        assert_eq!(obj["6"]["class_type"], "StringConcatenate");
        assert_eq!(obj["6"]["inputs"]["string_a"], json!(["5", 0]));
        assert_eq!(obj["6"]["inputs"]["string_b"], KREA2_DEFAULT_LORA_TRIGGER);
        assert_eq!(obj["6"]["inputs"]["delimiter"], ", ");
        assert_eq!(obj["7"]["inputs"]["text"], json!(["6", 0]));
    }

    #[test]
    fn build_krea2_graph_without_refiner_skips_text_generate() {
        let mut p = resolved_krea2("a forest cabin");
        p.refine_prompt = false;
        let g = build_krea2_graph(&p);
        assert!(!g.as_object().unwrap().contains_key("5"));
        assert!(!g.as_object().unwrap().contains_key("6"));
        assert_eq!(g["7"]["inputs"]["text"], "a forest cabin");

        p.lora_name = Some(KREA2_DEFAULT_LORA.to_string());
        p.lora_trigger = KREA2_DEFAULT_LORA_TRIGGER.to_string();
        let g_lora = build_krea2_graph(&p);
        assert!(!g_lora.as_object().unwrap().contains_key("5"));
        assert!(!g_lora.as_object().unwrap().contains_key("6"));
        assert_eq!(
            g_lora["7"]["inputs"]["text"],
            "a forest cabin, muted minimalist sketch style"
        );
    }

    #[test]
    fn resolve_krea2_params_applies_defaults_and_lora_rules() {
        let args: ImageGenArgs = serde_json::from_value(json!({
            "action": "krea2",
            "prompt": "a quiet alley"
        }))
        .unwrap();
        assert_eq!(args.action, ImageGenAction::Krea2);
        let p = resolve_krea2_params(&args).unwrap();
        assert_eq!(p.unet_name, KREA2_DEFAULT_UNET);
        assert_eq!(p.clip_name, KREA2_DEFAULT_CLIP);
        assert_eq!(p.vae_name, KREA2_DEFAULT_VAE);
        assert!(p.refine_prompt);
        assert!(p.lora_name.is_none());
        assert_eq!(p.steps, 8);
        assert_eq!(p.cfg, 1.0);
        assert_eq!(p.sampler_name, "euler");
        assert_eq!(p.scheduler, "simple");
        assert_eq!(p.filename_prefix, "Krea2_turbo");

        // `lora: true` uses default LoRA + default trigger.
        let lora_default: ImageGenArgs = serde_json::from_value(json!({
            "action": "krea2",
            "prompt": "a quiet alley",
            "lora": true
        }))
        .unwrap();
        let p_def = resolve_krea2_params(&lora_default).unwrap();
        assert_eq!(p_def.lora_name.as_deref(), Some(KREA2_DEFAULT_LORA));
        assert_eq!(p_def.lora_trigger, KREA2_DEFAULT_LORA_TRIGGER);
        assert_eq!(p_def.lora_strength, 0.8);

        // Passing a custom `lora_name` auto-enables LoRA without default trigger pollution.
        let lora_custom: ImageGenArgs = serde_json::from_value(json!({
            "action": "krea2",
            "prompt": "a quiet alley",
            "lora_name": "custom/my_style.safetensors",
            "lora_strength": 0.6
        }))
        .unwrap();
        let p_custom = resolve_krea2_params(&lora_custom).unwrap();
        assert_eq!(
            p_custom.lora_name.as_deref(),
            Some("custom/my_style.safetensors")
        );
        assert_eq!(p_custom.lora_strength, 0.6);
        assert_eq!(p_custom.lora_trigger, "");

        // `lora: false` explicitly disables even when `lora_name` is set.
        let lora_off: ImageGenArgs = serde_json::from_value(json!({
            "action": "krea2",
            "prompt": "a quiet alley",
            "lora": false,
            "lora_name": "custom/my_style.safetensors"
        }))
        .unwrap();
        assert!(resolve_krea2_params(&lora_off).unwrap().lora_name.is_none());
    }

    #[test]
    fn resolve_krea2_params_requires_prompt() {
        let args: ImageGenArgs = serde_json::from_value(json!({ "action": "krea2" })).unwrap();
        let err = resolve_krea2_params(&args).unwrap_err().to_string();
        assert!(err.contains("prompt"), "unexpected: {err}");
    }

    #[test]
    fn format_krea2_result_includes_details_and_lora_when_enabled() {
        let base = Url::parse("http://localhost:8188").unwrap();
        let mut p = resolved_krea2("a quiet alley");
        p.lora_name = Some(KREA2_DEFAULT_LORA.to_string());
        p.lora_trigger = KREA2_DEFAULT_LORA_TRIGGER.to_string();
        let img = SavedImage {
            filename: "Krea2_turbo_00001_.png".to_string(),
            subfolder: String::new(),
            typ: "output".to_string(),
            local_path: Some(PathBuf::from("/tmp/Krea2_turbo_00001_.png")),
        };
        let out = format_krea2_result(&base, &p, &[img]);
        assert!(out.contains("Krea2 Turbo"), "unexpected: {out}");
        assert!(out.contains(KREA2_DEFAULT_LORA), "unexpected: {out}");
        assert!(
            out.contains(KREA2_DEFAULT_LORA_TRIGGER),
            "unexpected: {out}"
        );
        assert!(out.contains("refine_prompt: true"), "unexpected: {out}");
        assert!(
            out.contains("/tmp/Krea2_turbo_00001_.png"),
            "unexpected: {out}"
        );
    }

    #[test]
    fn header_label_and_positional_keys_support_krea2() {
        let mut empty = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("krea2", &empty), &["action"]);
        empty.insert("action".into(), json!("krea2"));
        assert_eq!(Tool::positional_keys("a cabin", &empty), &["prompt"]);

        assert_eq!(
            Tool::header_label(&json!({ "action": "krea2" })).as_deref(),
            Some("krea2")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "krea2", "prompt": "a quiet alley" })).as_deref(),
            Some("krea2 [a quiet alley]")
        );
    }
}
