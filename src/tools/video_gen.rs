//! `video_gen` — generate videos (with native stereo audio) via a local or
//! remote ComfyUI server using MiniMax H3.
//!
//! Encapsulates MiniMax H3 workflows:
//! - `txt2vid` (t2va): text-to-video with joint stereo audio
//! - `img2vid` (fl2va): first-frame and/or last-frame image-to-video with joint
//!   stereo audio
//! - `status` / `cancel`: inspect or cancel background video generation jobs

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        ComfyTimeouts, InputImageSource, LastGeneratedVideo, LoraSpec, ResolvedLora, SavedMedia,
        SubmitSpec, append_lora_triggers, build_client, chain_loras, format_prompt_label,
        format_prompt_label_str, format_saved_media, has_image_extension, is_last_video_selector,
        last_generated_video, parse_aspect_ratio, random_seed, record_generated_video,
        resolve_input_image, resolve_lora_specs, resolve_video_output_dir, run_bg_cancel,
        run_bg_status, snap_dim, str_or_default, submit_with_bg_support, upload_source,
    },
};
use anyhow::{Context, Result, bail};
use reqwest::Url;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::Path;

// ── MiniMax H3 defaults ──────────────────────────────────────────────────────
const DEFAULT_UNET: &str = "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
const DEFAULT_CLIP: &str = "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
const DEFAULT_CLIP_TYPE: &str = "minimax";
const DEFAULT_VIDEO_VAE: &str = "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors";
const DEFAULT_AUDIO_VAE: &str = "minimax_h3/minimax_h3_audio_vae_fp32.safetensors";
const DEFAULT_TURBO_LORA: &str = "minimax_h3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";
const DEFAULT_TURBO_STRENGTH: f64 = 1.0;
const DEFAULT_LORA_STRENGTH: f64 = 1.0;
const DEFAULT_STEPS: u32 = 20;
const DEFAULT_TURBO_STEPS: u32 = 8;
const DEFAULT_SAMPLER: &str = "res_multistep";
const DEFAULT_SCHEDULER: &str = "simple";
const DEFAULT_DENOISE: f64 = 1.0;
const DEFAULT_FPS: f64 = 24.0;
const DEFAULT_DURATION_SECS: f64 = 5.0;
const MAX_DURATION_SECS: f64 = 30.0;
const MIN_FRAME_LENGTH: u32 = 5;
const MAX_FRAME_LENGTH: u32 = 1000;
const FRAME_GRID_STEP: i64 = 17;
const FRAME_GRID_OFFSET: i64 = 5;
/// MiniMax H3 native canvas: 768p 16:9 (1344×768), rounded to a multiple of 32.
const DEFAULT_WIDTH: u32 = 1344;
const DEFAULT_HEIGHT: u32 = 768;
const DIM_MULTIPLE: u32 = 32;
const MIN_DIM: u32 = 64;
const AUTO_SIZE_MEGAPIXELS: f64 = 0.9;
const DEFAULT_FILENAME_PREFIX: &str = "video/MiniMax_H3";
const VIDEO_OUTPUT_KEYS: &[&str] = &["images", "videos", "gifs"];

// ── Actions ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum VideoGenAction {
    /// Generate a video with native stereo audio from a text prompt (MiniMax H3 t2va).
    #[serde(rename = "txt2vid")]
    Txt2Vid,
    /// Generate a video with native stereo audio from a first frame and/or last frame (MiniMax H3 fl2va).
    #[serde(rename = "img2vid")]
    Img2Vid,
    /// List active background `video_gen` jobs (or inspect a specific `job_id`).
    Status,
    /// Cancel a running background `video_gen` job (`job_id` or `"all"`).
    Cancel,
    /// Query ComfyUI's live `/object_info` endpoint and report every available
    /// model (grouped by UNET / CLIP / VAE / LoRA) so the tool knows what is
    /// actually installed rather than relying only on hardcoded defaults.
    #[serde(rename = "list_models")]
    ListModels,
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoGenArgs {
    /// The `video_gen` action to run (`txt2vid`, `img2vid`, `status`, or `cancel`).
    action: VideoGenAction,
    /// Text prompt describing shots, motion, camera movement, and accompanying
    /// audio (dialogue, sound effects, ambience, music). Required for `txt2vid`
    /// and `img2vid`.
    #[serde(default)]
    prompt: String,
    /// First-frame keyframe image for `img2vid` (also accepted via alias `image`):
    /// a local image path, a filename already in ComfyUI's input folder, or a
    /// session selector (`"attachment"`, `"attachment:N"`, `"last_generated"`,
    /// `"last_video"`, `"last_video:last_frame"`). Passing `"last_video"` uses
    /// the lossless final frame captured from the most recent `video_gen` run
    /// in this session and preserves its exact dimensions and fps unless
    /// overridden. When both `first_frame` and `last_frame` are omitted for
    /// `img2vid`, uses the most recent TUI/Web attachment or the most recently
    /// generated image in this session.
    #[serde(default, alias = "image")]
    first_frame: String,
    /// Optional last-frame keyframe image for `img2vid` (first/last-frame
    /// interpolation or end-frame conditioning). Accepts the same paths and
    /// session selectors as `first_frame` (including `"last_video"`).
    #[serde(default)]
    last_frame: String,
    /// Output video width in pixels (snapped to a multiple of 32; default 1344
    /// for `txt2vid`, or matched to the input frame's aspect ratio at ~0.9 MP
    /// for `img2vid` when omitted).
    #[serde(default)]
    width: Option<u32>,
    /// Output video height in pixels (snapped to a multiple of 32; default 768
    /// for `txt2vid`, or matched to the input frame's aspect ratio at ~0.9 MP
    /// for `img2vid` when omitted).
    #[serde(default)]
    height: Option<u32>,
    /// Aspect ratio to generate at, e.g. `"16:9"`, `"9:16"`, `"2:3"`, `"3:2"`,
    /// `"1:1"` (or a bare number like `"1.78"`). When set and no explicit
    /// `width`/`height` are given, dimensions are derived from MiniMax H3's
    /// ~1 MP 768p canvas (1344×768 for 16:9, 832×1248 for 2:3) and snapped to
    /// a multiple of 32. Explicit `width`/`height` take precedence.
    #[serde(default)]
    aspect_ratio: String,
    /// Target video duration in seconds (default `5.0`, max `30.0`; MiniMax H3
    /// is designed for up to ~15s). Converted to a valid frame `length` on the
    /// model's `17k + 5` grid at `fps` (e.g. 5.0s @ 24fps → 124 frames).
    /// Ignored when `length` is explicitly set.
    #[serde(default)]
    duration: Option<f64>,
    /// Explicit frame count (snapped up to MiniMax H3's `17k + 5` grid, min 5,
    /// max 1000). Overrides `duration` when specified.
    #[serde(default)]
    length: Option<u32>,
    /// Output frame rate (default `24.0`).
    #[serde(default)]
    fps: Option<f64>,
    /// Random seed. Omit to use a fresh random seed on every run.
    #[serde(default)]
    seed: Option<u64>,
    /// Sampling steps (default `20`, or `8` when `turbo=true`).
    #[serde(default)]
    steps: Option<u32>,
    /// Sampler name (default `"res_multistep"`).
    #[serde(default)]
    sampler_name: String,
    /// Scheduler (default `"simple"`).
    #[serde(default)]
    scheduler: String,
    /// Denoise strength in [0, 1] (default `1.0`).
    #[serde(default)]
    denoise: Option<f64>,
    /// Enable the MiniMax H3 turbo/lightning LoRA (`8` steps by default instead
    /// of `20`). Default is `false`.
    #[serde(default)]
    turbo: Option<bool>,
    /// Custom turbo LoRA filename when `turbo=true` (default
    /// `minimax_h3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`).
    #[serde(default)]
    turbo_lora_name: String,
    /// Turbo LoRA model strength when `turbo=true` (default `1.0`).
    #[serde(default)]
    turbo_strength: Option<f64>,
    /// Single LoRA filename to apply (convenience alternative to `loras`).
    #[serde(default)]
    lora_name: String,
    /// Single LoRA model strength (default `1.0`).
    #[serde(default)]
    lora_strength: Option<f64>,
    /// Optional trigger phrase appended to the prompt when `lora_name` is set.
    #[serde(default)]
    lora_trigger: String,
    /// Multiple LoRAs to stack on top of the model. When non-empty, takes
    /// precedence over `lora_name`/`lora_strength`/`lora_trigger`. Chains after
    /// the turbo LoRA if `turbo=true`.
    #[serde(default)]
    loras: Vec<LoraSpec>,
    /// Diffusion model (UNET) filename (default
    /// `minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors`).
    #[serde(default)]
    unet_name: String,
    /// Text encoder (CLIP) filename (default
    /// `minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`).
    #[serde(default)]
    clip_name: String,
    /// CLIP architecture type (default `"minimax"`).
    #[serde(default)]
    clip_type: String,
    /// Video VAE filename (default
    /// `minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors`).
    #[serde(default)]
    vae_name: String,
    /// Audio VAE filename (default `minimax_h3/minimax_h3_audio_vae_fp32.safetensors`).
    #[serde(default)]
    audio_vae_name: String,
    /// Filename prefix for `SaveVideo` (default `"video/MiniMax_H3"`).
    #[serde(default)]
    filename_prefix: String,
    /// ComfyUI server base URL (overrides `[comfyui] server_url` in config).
    #[serde(default)]
    server_url: String,
    /// How long (seconds) to keep polling for video generation to finish before
    /// giving up (overrides `[comfyui] video_poll_timeout_secs`, default 900).
    #[serde(default)]
    timeout_secs: Option<u64>,
    /// Wait synchronously for generation to finish before returning. Defaults
    /// to `false` in interactive sessions (submits to ComfyUI and polls in the
    /// background so chat stays responsive). In headless CLI, subagents, hooks,
    /// and tests, actions always run synchronously.
    #[serde(default)]
    wait: Option<bool>,
    /// Background job ID for `status` or `cancel` (e.g. `"bg-1"`, or `"all"` for `cancel`).
    #[serde(default)]
    job_id: String,
}

// ── Frame length & dimension resolution ──────────────────────────────────────

/// Snap a frame count up to MiniMax H3's `17k + 5` grid (minimum 5).
///
/// Matches the ComfyUI MiniMax H3 workflow's math expression:
/// `max(5, n) + (5 - (max(5, n) % 17)) % 17` (using Euclidean remainder).
fn snap_frame_length(raw_frames: u32) -> u32 {
    let base = raw_frames.max(MIN_FRAME_LENGTH) as i64;
    let rem = (FRAME_GRID_OFFSET - base.rem_euclid(FRAME_GRID_STEP)).rem_euclid(FRAME_GRID_STEP);
    (base + rem) as u32
}

/// Resolve frame count from explicit `length`, or from `duration` (seconds) and `fps`.
fn resolve_frame_length(
    explicit_length: Option<u32>,
    duration: Option<f64>,
    fps: f64,
) -> Result<(u32, f64)> {
    if let Some(len) = explicit_length {
        if !(MIN_FRAME_LENGTH..=MAX_FRAME_LENGTH).contains(&len) {
            bail!(
                "Invalid `length`: {len}. Expected between {MIN_FRAME_LENGTH} and {MAX_FRAME_LENGTH} frames."
            );
        }
        let snapped = snap_frame_length(len);
        return Ok((snapped, snapped as f64 / fps));
    }

    let dur = duration.unwrap_or(DEFAULT_DURATION_SECS);
    if !dur.is_finite() || dur <= 0.0 || dur > MAX_DURATION_SECS {
        bail!("Invalid `duration`: {dur}. Expected a finite number in (0, {MAX_DURATION_SECS}].");
    }
    let raw_frames = (dur * fps).round().max(MIN_FRAME_LENGTH as f64) as u32;
    let snapped = snap_frame_length(raw_frames);
    Ok((snapped, snapped as f64 / fps))
}

/// Resolve video dimensions snapped to a multiple of 32.
///
/// Precedence:
/// 1. Explicit `width` and/or `height` (validated `>= 64`, snapped to multiple of 32;
///    an omitted side defaults to the corresponding 768p canvas dimension).
/// 2. `aspect_ratio` derived from MiniMax H3's ~1 MP 768p canvas (`1344 × 768`),
///    snapped to multiple of 32 (e.g. `16:9` → `1344×768`, `2:3` → `832×1248`).
/// 3. Default `1344×768` (or auto-matched to input frame for `img2vid` when
///    `use_custom_size == false`).
fn resolve_video_dimensions(
    width: Option<u32>,
    height: Option<u32>,
    aspect_ratio: &str,
) -> Result<(u32, u32, bool)> {
    if width.is_some() || height.is_some() {
        let raw_w = width.unwrap_or(DEFAULT_WIDTH);
        let raw_h = height.unwrap_or(DEFAULT_HEIGHT);
        if raw_w < MIN_DIM || raw_h < MIN_DIM {
            bail!(
                "Invalid dimensions {raw_w}x{raw_h}: width and height must each be at least {MIN_DIM}px."
            );
        }
        return Ok((
            snap_dim(raw_w as f64, DIM_MULTIPLE),
            snap_dim(raw_h as f64, DIM_MULTIPLE),
            true,
        ));
    }

    let raw = aspect_ratio.trim();
    if !raw.is_empty() {
        let ratio = parse_aspect_ratio(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid `aspect_ratio`: '{raw}'. Expected formats like '16:9', '9:16', '2:3', '1:1', or '1.78' (within 1:64..=64:1)."
            )
        })?;
        const BASE_AREA: f64 = (DEFAULT_WIDTH as f64) * (DEFAULT_HEIGHT as f64);
        let h = (BASE_AREA / ratio).sqrt();
        let w = ratio * h;
        return Ok((
            snap_dim(w, DIM_MULTIPLE).max(MIN_DIM),
            snap_dim(h, DIM_MULTIPLE).max(MIN_DIM),
            true,
        ));
    }

    Ok((DEFAULT_WIDTH, DEFAULT_HEIGHT, false))
}

// ── Parameter resolution ─────────────────────────────────────────────────────

#[derive(Debug)]
struct ResolvedVideo {
    unet_name: String,
    clip_name: String,
    clip_type: String,
    video_vae_name: String,
    audio_vae_name: String,
    prompt: String,
    /// Optional ComfyUI server-side filename for the first keyframe (`fl2va`).
    first_frame: Option<String>,
    /// Optional ComfyUI server-side filename for the last keyframe (`fl2va`).
    last_frame: Option<String>,
    /// When `true` (or when no input frames are present), use explicit
    /// `width`×`height`; when `false` with an input frame, auto-size from the
    /// frame via `ImageScaleToTotalPixels` + `GetImageSize`.
    use_custom_size: bool,
    width: u32,
    height: u32,
    length: u32,
    fps: f64,
    effective_duration: f64,
    seed: u64,
    steps: u32,
    sampler_name: String,
    scheduler: String,
    denoise: f64,
    turbo: bool,
    turbo_lora_name: String,
    turbo_strength: f64,
    loras: Vec<ResolvedLora>,
    filename_prefix: String,
}

fn resolve_user_loras(args: &VideoGenArgs) -> Vec<ResolvedLora> {
    if !args.loras.is_empty() {
        return resolve_lora_specs(&args.loras, DEFAULT_LORA_STRENGTH);
    }

    let requested = args.lora_name.trim();
    if requested.is_empty() {
        return Vec::new();
    }
    vec![ResolvedLora {
        name: requested.to_string(),
        strength: args.lora_strength.unwrap_or(DEFAULT_LORA_STRENGTH),
        trigger: args.lora_trigger.trim().to_string(),
    }]
}

fn resolve_video_params(args: &VideoGenArgs) -> Result<ResolvedVideo> {
    if args.prompt.trim().is_empty() {
        bail!("A non-empty `prompt` is required for video_gen (txt2vid or img2vid).");
    }

    let fps = args.fps.unwrap_or(DEFAULT_FPS);
    if !fps.is_finite() || fps <= 0.0 || fps > 120.0 {
        bail!("Invalid `fps`: {fps}. Expected a finite number in (0, 120].");
    }

    let (width, height, use_custom_size) =
        resolve_video_dimensions(args.width, args.height, &args.aspect_ratio)?;
    let (length, effective_duration) = resolve_frame_length(args.length, args.duration, fps)?;

    let turbo = args.turbo.unwrap_or(false);
    let turbo_lora_name = str_or_default(&args.turbo_lora_name, DEFAULT_TURBO_LORA);
    let turbo_strength = args.turbo_strength.unwrap_or(DEFAULT_TURBO_STRENGTH);
    let default_steps = if turbo {
        DEFAULT_TURBO_STEPS
    } else {
        DEFAULT_STEPS
    };
    let steps = args.steps.unwrap_or(default_steps);
    if steps == 0 {
        bail!("Invalid `steps`: 0. Expected at least 1 step.");
    }

    let denoise = args.denoise.unwrap_or(DEFAULT_DENOISE);
    if !denoise.is_finite() || !(0.0..=1.0).contains(&denoise) {
        bail!("Invalid `denoise`: {denoise}. Expected a finite number in [0, 1].");
    }

    Ok(ResolvedVideo {
        unet_name: str_or_default(&args.unet_name, DEFAULT_UNET),
        clip_name: str_or_default(&args.clip_name, DEFAULT_CLIP),
        clip_type: str_or_default(&args.clip_type, DEFAULT_CLIP_TYPE),
        video_vae_name: str_or_default(&args.vae_name, DEFAULT_VIDEO_VAE),
        audio_vae_name: str_or_default(&args.audio_vae_name, DEFAULT_AUDIO_VAE),
        prompt: args.prompt.trim().to_string(),
        first_frame: None,
        last_frame: None,
        use_custom_size,
        width,
        height,
        length,
        fps,
        effective_duration,
        seed: args.seed.unwrap_or_else(random_seed),
        steps,
        sampler_name: str_or_default(&args.sampler_name, DEFAULT_SAMPLER),
        scheduler: str_or_default(&args.scheduler, DEFAULT_SCHEDULER),
        denoise,
        turbo,
        turbo_lora_name,
        turbo_strength,
        loras: resolve_user_loras(args),
        filename_prefix: str_or_default(&args.filename_prefix, DEFAULT_FILENAME_PREFIX),
    })
}

// ── ComfyUI MiniMax H3 node graph ────────────────────────────────────────────

/// A constructed MiniMax H3 ComfyUI node graph paired with the node IDs of its
/// output nodes (`SaveVideo` and the sidecar lossless last-frame `SaveImage`)
/// so `/history` outputs can be partitioned cleanly.
struct BuiltVideoGraph {
    graph: Value,
    save_video_node_id: String,
    save_last_frame_node_id: String,
}

fn last_frame_filename_prefix(video_prefix: &str) -> String {
    if video_prefix.ends_with('/') {
        format!("{video_prefix}lastframe")
    } else {
        format!("{video_prefix}_lastframe")
    }
}

/// Build a MiniMax H3 video+audio ComfyUI node graph.
///
/// Covers both `t2va` (no `first_frame` / `last_frame`) and `fl2va` (with
/// `first_frame` and/or `last_frame`):
/// - `UNETLoader`, `CLIPLoader` (`type="minimax"`), video `VAELoader`, audio `VAELoader`
/// - Optional turbo `LoraLoaderModelOnly` + any user `LoraLoaderModelOnly` chain
/// - For `fl2va`:
///   - When `use_custom_size` is false, probes the primary input frame via
///     `ImageScaleToTotalPixels` (`megapixels=0.9`, `resolution_steps=32`) +
///     `GetImageSize` to preserve its aspect ratio on a multiple-of-32 canvas,
///     then resizes each connected keyframe via `ResizeImageMaskNode` (`area`, `center`).
///   - When `use_custom_size` is true, resizes each connected keyframe directly
///     to `(width, height)` via `ResizeImageMaskNode`.
/// - `MiniMaxH3ImageToVideo` → `[0]=positive`, `[1]=LATENT`
/// - `RandomNoise`, `BasicGuider`, `KSamplerSelect`, `BasicScheduler` → `SamplerCustomAdvanced`
/// - `VAEDecode` (video frames) + `VAEDecodeAudio` (stereo audio) → `CreateVideo` → `SaveVideo`
/// - `VAEDecode` → `ImageFromBatch` (last frame) → `SaveImage` (lossless sidecar PNG for continuation)
fn build_minimax_h3_graph(p: &ResolvedVideo) -> BuiltVideoGraph {
    let mut graph = serde_json::Map::new();
    let mut next_id = 1usize;
    let mut new_id = || {
        let id = next_id.to_string();
        next_id += 1;
        id
    };

    // Base model loaders.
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
    let video_vae_id = new_id();
    graph.insert(
        video_vae_id.clone(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.video_vae_name }
        }),
    );
    let audio_vae_id = new_id();
    graph.insert(
        audio_vae_id.clone(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.audio_vae_name }
        }),
    );

    // Model chain: optional turbo LoRA followed by any user LoRAs.
    let mut lora_pairs: Vec<(String, f64)> = Vec::new();
    if p.turbo {
        lora_pairs.push((p.turbo_lora_name.clone(), p.turbo_strength));
    }
    for lora in &p.loras {
        lora_pairs.push((lora.name.clone(), lora.strength));
    }
    let model_out = chain_loras(&mut graph, &mut new_id, json!([unet_id, 0]), &lora_pairs);

    // Append any non-empty LoRA trigger phrases onto the prompt.
    let prompt_text = append_lora_triggers(&p.prompt, &p.loras);

    // Keyframe loading & target size wiring.
    let load_first_id = p.first_frame.as_ref().map(|fname| {
        let id = new_id();
        graph.insert(
            id.clone(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": fname }
            }),
        );
        id
    });
    let load_last_id = p.last_frame.as_ref().map(|fname| {
        let id = new_id();
        graph.insert(
            id.clone(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": fname }
            }),
        );
        id
    });

    let primary_load_id = load_first_id.as_ref().or(load_last_id.as_ref());
    let (width_val, height_val) = if !p.use_custom_size
        && let Some(probe_src_id) = primary_load_id
    {
        let scale_id = new_id();
        graph.insert(
            scale_id.clone(),
            json!({
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": [probe_src_id, 0],
                    "megapixels": AUTO_SIZE_MEGAPIXELS,
                    "resolution_steps": DIM_MULTIPLE,
                    "upscale_method": "nearest-exact"
                }
            }),
        );
        let size_id = new_id();
        graph.insert(
            size_id.clone(),
            json!({
                "class_type": "GetImageSize",
                "inputs": { "image": [scale_id, 0] }
            }),
        );
        (json!([size_id, 0]), json!([size_id, 1]))
    } else {
        (json!(p.width), json!(p.height))
    };

    let mut resize_frame = |load_id: &str| {
        let resize_id = new_id();
        graph.insert(
            resize_id.clone(),
            json!({
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "input": [load_id, 0],
                    "resize_type": "scale dimensions",
                    "resize_type.crop": "center",
                    "resize_type.width": width_val,
                    "resize_type.height": height_val,
                    "scale_method": "area"
                }
            }),
        );
        resize_id
    };

    let resized_first_id = load_first_id.as_deref().map(&mut resize_frame);
    let resized_last_id = load_last_id.as_deref().map(&mut resize_frame);

    // MiniMaxH3ImageToVideo conditioning + latent preparation.
    let mut h3_inputs = serde_json::Map::new();
    h3_inputs.insert("clip".to_string(), json!([clip_id, 0]));
    h3_inputs.insert("vae".to_string(), json!([video_vae_id, 0]));
    h3_inputs.insert("prompt".to_string(), json!(prompt_text));
    h3_inputs.insert("width".to_string(), width_val);
    h3_inputs.insert("height".to_string(), height_val);
    h3_inputs.insert("length".to_string(), json!(p.length));
    if let Some(first_id) = resized_first_id {
        h3_inputs.insert("first_frame".to_string(), json!([first_id, 0]));
    }
    if let Some(last_id) = resized_last_id {
        h3_inputs.insert("last_frame".to_string(), json!([last_id, 0]));
    }
    let h3_id = new_id();
    graph.insert(
        h3_id.clone(),
        json!({
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": h3_inputs
        }),
    );

    // Sampling pipeline.
    let noise_id = new_id();
    graph.insert(
        noise_id.clone(),
        json!({
            "class_type": "RandomNoise",
            "inputs": { "noise_seed": p.seed }
        }),
    );
    let guider_id = new_id();
    graph.insert(
        guider_id.clone(),
        json!({
            "class_type": "BasicGuider",
            "inputs": {
                "model": model_out,
                "conditioning": [h3_id, 0]
            }
        }),
    );
    let sampler_select_id = new_id();
    graph.insert(
        sampler_select_id.clone(),
        json!({
            "class_type": "KSamplerSelect",
            "inputs": { "sampler_name": p.sampler_name }
        }),
    );
    let scheduler_id = new_id();
    graph.insert(
        scheduler_id.clone(),
        json!({
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_out,
                "scheduler": p.scheduler,
                "steps": p.steps,
                "denoise": p.denoise
            }
        }),
    );
    let sampler_id = new_id();
    graph.insert(
        sampler_id.clone(),
        json!({
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": [noise_id, 0],
                "guider": [guider_id, 0],
                "sampler": [sampler_select_id, 0],
                "sigmas": [scheduler_id, 0],
                "latent_image": [h3_id, 1]
            }
        }),
    );

    // Video + audio decoding and muxing.
    let decode_video_id = new_id();
    graph.insert(
        decode_video_id.clone(),
        json!({
            "class_type": "VAEDecode",
            "inputs": {
                "samples": [sampler_id, 0],
                "vae": [video_vae_id, 0]
            }
        }),
    );
    let decode_audio_id = new_id();
    graph.insert(
        decode_audio_id.clone(),
        json!({
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": [sampler_id, 0],
                "vae": [audio_vae_id, 0]
            }
        }),
    );
    let create_video_id = new_id();
    graph.insert(
        create_video_id.clone(),
        json!({
            "class_type": "CreateVideo",
            "inputs": {
                "images": [decode_video_id, 0],
                "audio": [decode_audio_id, 0],
                "fps": p.fps,
                "bit_depth": 8,
                "chroma_subsampling": "auto",
                "codec": "none",
                "color_space": "sRGB"
            }
        }),
    );
    let save_video_id = new_id();
    graph.insert(
        save_video_id.clone(),
        json!({
            "class_type": "SaveVideo",
            "inputs": {
                "video": [create_video_id, 0],
                "filename_prefix": p.filename_prefix,
                "format": "auto",
                "codec": "auto",
                "format.codec": "auto"
            }
        }),
    );

    // Lossless final-frame capture directly from VAEDecode (pre-MP4 encoding)
    // so subsequent `img2vid` calls can continue seamlessly via `last_video`.
    let last_frame_slice_id = new_id();
    graph.insert(
        last_frame_slice_id.clone(),
        json!({
            "class_type": "ImageFromBatch",
            "inputs": {
                "image": [decode_video_id, 0],
                "batch_index": p.length.saturating_sub(1),
                "length": 1
            }
        }),
    );
    let save_last_frame_id = new_id();
    graph.insert(
        save_last_frame_id.clone(),
        json!({
            "class_type": "SaveImage",
            "inputs": {
                "images": [last_frame_slice_id, 0],
                "filename_prefix": last_frame_filename_prefix(&p.filename_prefix)
            }
        }),
    );

    BuiltVideoGraph {
        graph: Value::Object(graph),
        save_video_node_id: save_video_id,
        save_last_frame_node_id: save_last_frame_id,
    }
}

// ── Last-frame continuation & output recording helpers ───────────────────────

fn paths_match(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (dunce::canonicalize(a), dunce::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// If an `img2vid` call targets the session's last generated video (either via
/// the `"last_video"` / `"last_video:last_frame"` selector or by passing the
/// exact path of its captured last-frame PNG), return that video's metadata so
/// `run_img2vid` can preserve its dimensions and fps when not overridden.
fn matched_last_video(
    args: &VideoGenArgs,
    first_source: Option<&InputImageSource>,
    last_source: Option<&InputImageSource>,
    ctx: &ToolContext,
) -> Option<LastGeneratedVideo> {
    let sid = ctx.session_id.as_deref()?;
    let entry = last_generated_video(sid)?;
    let primary_raw = if !args.first_frame.trim().is_empty() || args.last_frame.trim().is_empty() {
        &args.first_frame
    } else {
        &args.last_frame
    };
    if is_last_video_selector(primary_raw) {
        return Some(entry);
    }
    let primary_src = first_source.or(last_source);
    if let Some(InputImageSource::LocalUpload(path)) = primary_src
        && paths_match(path, &entry.last_frame_path)
    {
        return Some(entry);
    }
    None
}

/// Apply the previous video's exact dimensions and fps when continuing from
/// `last_video` and the caller did not specify explicit `width`/`height`,
/// `aspect_ratio`, or `fps`. Prevents `img2vid`'s 0.9 MP auto-sizing from
/// shrinking a 1344×768 clip down to ~1280×704 across continuations.
fn inherit_last_video_settings(
    args: &VideoGenArgs,
    params: &mut ResolvedVideo,
    prev: &LastGeneratedVideo,
) -> Result<()> {
    if !params.use_custom_size
        && let (Some(w), Some(h)) = (prev.width, prev.height)
        && w >= MIN_DIM
        && h >= MIN_DIM
    {
        params.width = snap_dim(w as f64, DIM_MULTIPLE);
        params.height = snap_dim(h as f64, DIM_MULTIPLE);
        params.use_custom_size = true;
    }

    if args.fps.is_none()
        && let Some(prev_fps) = prev.fps
        && prev_fps.is_finite()
        && prev_fps > 0.0
        && prev_fps <= 120.0
        && (prev_fps - params.fps).abs() > 1e-6
    {
        let (length, effective_duration) =
            resolve_frame_length(args.length, args.duration, prev_fps)?;
        params.fps = prev_fps;
        params.length = length;
        params.effective_duration = effective_duration;
    }

    Ok(())
}

/// Split downloaded ComfyUI outputs into `(videos, last_frames)` using the
/// emitted `SaveVideo` and `SaveImage` node IDs, falling back to filename
/// extension if a mock/custom graph uses unrecognized node IDs.
fn partition_video_outputs<'a>(
    saved: &'a [SavedMedia],
    save_video_node_id: &str,
    save_last_frame_node_id: &str,
) -> (Vec<&'a SavedMedia>, Vec<&'a SavedMedia>) {
    let mut videos = Vec::new();
    let mut last_frames = Vec::new();
    for item in saved {
        if item.node_id == save_last_frame_node_id {
            last_frames.push(item);
        } else if item.node_id == save_video_node_id {
            videos.push(item);
        } else if has_image_extension(Path::new(&item.filename)) {
            last_frames.push(item);
        } else {
            videos.push(item);
        }
    }
    (videos, last_frames)
}

/// Record the latest generated video and its lossless last frame in session
/// state so subsequent `img2vid` (or `image_analyze` / `image_gen`) calls can
/// reference `"last_video"`.
fn record_video_outputs(
    session_id: Option<&str>,
    params: &ResolvedVideo,
    videos: &[&SavedMedia],
    last_frames: &[&SavedMedia],
) {
    let Some(last_frame_path) = last_frames
        .iter()
        .rev()
        .find_map(|img| img.local_path.as_ref())
        .cloned()
    else {
        return;
    };
    let primary_video = videos.last().copied();
    let video_path = primary_video.and_then(|v| v.local_path.clone());
    let meta = primary_video.and_then(|v| v.metadata.as_ref());

    let (width, height) = match (meta.and_then(|m| m.width), meta.and_then(|m| m.height)) {
        (Some(w), Some(h)) => (Some(w), Some(h)),
        _ => match image::image_dimensions(&last_frame_path) {
            Ok((w, h)) => (Some(w), Some(h)),
            Err(_)
                if params.use_custom_size
                    || (params.first_frame.is_none() && params.last_frame.is_none()) =>
            {
                (Some(params.width), Some(params.height))
            }
            Err(_) => (None, None),
        },
    };
    let fps = meta.and_then(|m| m.fps).or(Some(params.fps));

    record_generated_video(
        session_id,
        LastGeneratedVideo {
            video_path,
            last_frame_path,
            width,
            height,
            fps,
        },
    );
}

// ── Actions: txt2vid / img2vid / status / cancel ─────────────────────────────

async fn run_txt2vid(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_video_params(args)?;
    let built = build_minimax_h3_graph(&params);

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let label = format_prompt_label_str("txt2vid", &params.prompt);
    let queued_summary = format_video_queued(&params);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();
    let save_video_node_id = built.save_video_node_id;
    let save_last_frame_node_id = built.save_last_frame_node_id;

    submit_with_bg_support(
        client,
        base,
        built.graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "video_gen:txt2vid",
            label,
            queued_header: "MiniMax H3 text-to-video generation",
            queued_summary,
            completion_notice: "The generated video path will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: VIDEO_OUTPUT_KEYS,
            media_noun: "video",
            record_last_image: false,
        },
        move |base, saved| {
            let (videos, last_frames) =
                partition_video_outputs(saved, &save_video_node_id, &save_last_frame_node_id);
            record_video_outputs(session_id.as_deref(), &params, &videos, &last_frames);
            format_video_result(base, &params, &videos, &last_frames)
        },
    )
    .await
}

async fn run_img2vid(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut params = resolve_video_params(args)?;

    // Resolve input keyframe(s) before connecting to ComfyUI so missing
    // attachments or bad paths fail fast with an actionable error.
    let has_first = !args.first_frame.trim().is_empty();
    let has_last = !args.last_frame.trim().is_empty();

    let first_source = if has_first || !has_last {
        Some(resolve_input_image(&args.first_frame, ctx).await?)
    } else {
        None
    };
    let last_source = if has_last {
        Some(resolve_input_image(&args.last_frame, ctx).await?)
    } else {
        None
    };

    if let Some(prev) = matched_last_video(args, first_source.as_ref(), last_source.as_ref(), ctx) {
        inherit_last_video_settings(args, &mut params, &prev)?;
    }

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    if let Some(src) = first_source {
        params.first_frame = Some(upload_source(&client, &base, src, timeouts.request_secs).await?);
    }
    if let Some(src) = last_source {
        params.last_frame = Some(upload_source(&client, &base, src, timeouts.request_secs).await?);
    }

    let built = build_minimax_h3_graph(&params);
    let label = format_prompt_label_str("img2vid", &params.prompt);
    let queued_summary = format_video_queued(&params);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();
    let save_video_node_id = built.save_video_node_id;
    let save_last_frame_node_id = built.save_last_frame_node_id;

    submit_with_bg_support(
        client,
        base,
        built.graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "video_gen:img2vid",
            label,
            queued_header: "MiniMax H3 image-to-video generation",
            queued_summary,
            completion_notice: "The generated video path will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: VIDEO_OUTPUT_KEYS,
            media_noun: "video",
            record_last_image: false,
        },
        move |base, saved| {
            let (videos, last_frames) =
                partition_video_outputs(saved, &save_video_node_id, &save_last_frame_node_id);
            record_video_outputs(session_id.as_deref(), &params, &videos, &last_frames);
            format_video_result(base, &params, &videos, &last_frames)
        },
    )
    .await
}

fn run_status(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    run_bg_status("video_gen:", "video_gen", &args.job_id, ctx)
}

fn run_cancel(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    run_bg_cancel("video_gen:", "video_gen", &args.job_id, ctx)
}

/// Query ComfyUI's live `/object_info` endpoint and report every available
/// model-file option exposed by the loader nodes used in the MiniMax H3
/// pipeline (UNET / CLIP / VAE / LoRA). This lets the tool discover what is
/// actually installed on the server instead of relying only on the hardcoded
/// `DEFAULT_*` filenames.
async fn run_list_models(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    let url = base.join("object_info").map_err(|e| {
        anyhow::anyhow!("Failed to build ComfyUI /object_info URL: {e}")
    })?;
    let resp = client
        .get(url)
        .timeout(std::time::Duration::from_secs(timeouts.request_secs))
        .send()
        .await
        .with_context(|| "Failed to GET ComfyUI /object_info")?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .with_context(|| "Failed to read ComfyUI /object_info body")?;
    if !status.is_success() {
        bail!("ComfyUI /object_info returned HTTP {status}: {text}");
    }
    let info: Value = serde_json::from_str(&text)
        .with_context(|| "Invalid JSON from ComfyUI /object_info")?;

    format_object_info(&info, &ctx.config.comfyui.video_model_prefixes)
}

/// Render the `/object_info` payload into a human-readable report of every
/// available model-file option exposed by the MiniMax H3 loader nodes.
/// When `prefixes` is non-empty, only model entries starting with one of the
/// prefixes are shown (e.g. `["minimax_h3/"]` to hide image-gen models).
fn format_object_info(info: &Value, prefixes: &[String]) -> Result<String> {
    // Loader node classes that expose model-file pickers, in display order.
    const LOADER_NODES: &[&str] =
        &["UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly"];

    let mut out = String::new();
    writeln!(out, "Available ComfyUI models (from /object_info):")?;
    if !prefixes.is_empty() {
        writeln!(out, "  (filtered to prefixes: {})", prefixes.join(", "))?;
    }
    writeln!(out)?;

    for node in LOADER_NODES {
        let Some(node_info) = info.get(node) else {
            continue;
        };
        writeln!(out, "### {node}")?;
        let mut found_any = false;
        let mut filtered_out = 0usize;
        for section in ["required", "optional"] {
            let Some(params) = node_info
                .get("input")
                .and_then(|i| i.get(section))
                .and_then(Value::as_object)
            else {
                continue;
            };
            for (param, spec) in params {
                // A model picker looks like: [ [ "a.safetensors", ... ], {...} ]
                if let Some(list) = spec.get(0).and_then(Value::as_array)
                    && !list.is_empty()
                    && list.iter().all(Value::is_string)
                {
                    found_any = true;
                    // Apply prefix filter when configured, but only to items
                    // that look like model file paths (contain `/` or end in a
                    // known extension). This avoids filtering enum-like options
                    // such as `type: ["minimax", "sdxl"]`.
                    let all: Vec<&str> = list.iter().filter_map(Value::as_str).collect();
                    let has_model_files = all.iter().any(|s| {
                        s.contains('/') || s.ends_with(".safetensors") || s.ends_with(".ckpt")
                    });
                    let filtered: Vec<&str> = if prefixes.is_empty() || !has_model_files {
                        all
                    } else {
                        let is_model_file =
                            |s: &&str| s.contains('/') || s.ends_with(".safetensors") || s.ends_with(".ckpt");
                        let hidden: Vec<&str> = all
                            .iter()
                            .filter(|s| is_model_file(s) && !prefixes.iter().any(|p| s.starts_with(p.as_str())))
                            .copied()
                            .collect();
                        filtered_out += hidden.len();
                        all.into_iter()
                            .filter(|s| {
                                (s.contains('/') || s.ends_with(".safetensors") || s.ends_with(".ckpt"))
                                    && prefixes.iter().any(|p| s.starts_with(p.as_str()))
                            })
                            .collect()
                    };
                    if filtered.is_empty() {
                        writeln!(out, "  {param}: (none match configured prefixes)")?;
                    } else {
                        writeln!(out, "  {param}:")?;
                        for item in &filtered {
                            writeln!(out, "    - {item}")?;
                        }
                    }
                } else if let Some(scalar) = spec.get(0).and_then(Value::as_str) {
                    found_any = true;
                    writeln!(out, "  {param}: {scalar}")?;
                }
            }
        }
        if !found_any {
            writeln!(out, "  (no model options reported)")?;
        } else if filtered_out > 0 {
            writeln!(out, "  ({filtered_out} non-matching entries hidden)")?;
        }
        writeln!(out)?;
    }

    Ok(out)
}

// ── Output formatting ────────────────────────────────────────────────────────

fn format_video_size(p: &ResolvedVideo) -> String {
    let has_frames = p.first_frame.is_some() || p.last_frame.is_some();
    if has_frames && !p.use_custom_size {
        "auto (matches input frame, ~0.9 MP)".to_string()
    } else {
        format!("{}x{}", p.width, p.height)
    }
}

fn format_video_queued(p: &ResolvedVideo) -> String {
    let mut out = String::new();
    if let Some(f) = &p.first_frame {
        let _ = writeln!(out, "  first_frame: {f}");
    }
    if let Some(l) = &p.last_frame {
        let _ = writeln!(out, "  last_frame: {l}");
    }
    let _ = writeln!(
        out,
        "  size: {}  duration: {:.2}s ({} frames @ {}fps)  seed: {}",
        format_video_size(p),
        p.effective_duration,
        p.length,
        p.fps,
        p.seed
    );
    let _ = writeln!(
        out,
        "  sampling: steps={} sampler={} scheduler={} denoise={} turbo={}",
        p.steps, p.sampler_name, p.scheduler, p.denoise, p.turbo
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    out.trim_end().to_string()
}

fn format_video_result(
    base: &Url,
    p: &ResolvedVideo,
    videos: &[&SavedMedia],
    last_frames: &[&SavedMedia],
) -> String {
    let mut out = String::new();
    let mode = if p.first_frame.is_some() || p.last_frame.is_some() {
        "img2vid / fl2va"
    } else {
        "txt2vid / t2va"
    };
    let _ = writeln!(
        out,
        "Generated {} video(s) via MiniMax H3 ({mode}).",
        videos.len()
    );
    if let Some(f) = &p.first_frame {
        let _ = writeln!(out, "  first_frame: {f}");
    }
    if let Some(l) = &p.last_frame {
        let _ = writeln!(out, "  last_frame: {l}");
    }
    let _ = writeln!(out, "  unet: {}", p.unet_name);
    let _ = writeln!(out, "  clip: {}", p.clip_name);
    let _ = writeln!(out, "  video_vae: {}", p.video_vae_name);
    let _ = writeln!(out, "  audio_vae: {}", p.audio_vae_name);
    if p.turbo {
        let _ = writeln!(
            out,
            "  turbo_lora: {} (strength={})",
            p.turbo_lora_name, p.turbo_strength
        );
    }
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
    let _ = writeln!(
        out,
        "  size: {}  duration: {:.2}s ({} frames @ {}fps)  seed: {}",
        format_video_size(p),
        p.effective_duration,
        p.length,
        p.fps,
        p.seed
    );
    let _ = writeln!(
        out,
        "  sampling: steps={} sampler={} scheduler={} denoise={} turbo={}",
        p.steps, p.sampler_name, p.scheduler, p.denoise, p.turbo
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    let _ = writeln!(out, "  filename_prefix: {}", p.filename_prefix);
    out.push('\n');
    for item in videos {
        format_saved_media(&mut out, base, std::slice::from_ref(item), "video", true);
    }
    for item in last_frames {
        format_saved_media(
            &mut out,
            base,
            std::slice::from_ref(item),
            "last_frame",
            false,
        );
    }
    out.trim_end().to_string()
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "video_gen";
    const DESCRIPTION: &'static str = "Generate videos with native stereo audio via a local or remote ComfyUI server using MiniMax H3 (configured under `[comfyui]` in config). Every `txt2vid` and `img2vid` run also captures a lossless PNG of the video's final frame so it can be inspected (e.g. with `image_analyze`) or used directly to continue the video. Actions: `txt2vid` (text-to-video with audio, t2va; default 1344x768, 5s @ 24fps), `img2vid` (first-frame and/or last-frame image-to-video with audio, fl2va; pass `first_frame=` and/or `last_frame=` — accepts local paths, ComfyUI filenames, or session selectors `attachment`, `attachment:1`, `last_generated`, `last_video` / `last_video:last_frame`; passing `last_video` continues from the previous video's captured final frame while preserving its exact dimensions and fps unless overridden; omitting both uses the latest TUI/Web attachment or last generated image; auto-matches the input aspect ratio at ~0.9 MP unless `width`/`height`/`aspect_ratio` are specified), `status` (list active background video_gen jobs), `cancel` (cancel a running background job by `job_id` or `\"all\"`, also signalling ComfyUI to stop), `list_models` (query ComfyUI's live `/object_info` endpoint and report every available model grouped by UNET / CLIP / VAE / LoRA). Set `turbo=true` to enable the 8-step turbo LoRA (default `false`, 20 steps), and stack additional LoRAs via `lora_name` or `loras=[...]`. In interactive sessions, generation submits immediately and polls/downloads asynchronously in the background (pass `wait=true` to block until completion).";
    const SUBACTIONS: &'static [&'static str] = &["txt2vid", "img2vid", "status", "cancel", "list_models"];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<txt2vid|img2vid|status|cancel|list_models> [prompt=...|job_id=...] [first_frame=...] [last_frame=...] [duration=5.0] [width=..] [height=..] [aspect_ratio=16:9] [turbo=true|false] [steps=..] [seed=..] [lora_name=.. | loras=[{name,strength,trigger},...]]";
    const SHORT_SUMMARY: &'static str = "Generate videos with native audio via ComfyUI MiniMax H3 (txt2vid, img2vid, status, cancel, list_models).";
    type Args = VideoGenArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "txt2vid" => &["prompt"],
            "img2vid" => &["prompt", "first_frame", "last_frame"],
            "status" | "cancel" => &["job_id"],
            "list_models" => &[],
            _ => &["prompt"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        match action {
            "txt2vid" => Some(format_prompt_label("txt2vid", args)),
            "img2vid" => Some(format_prompt_label("img2vid", args)),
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
            "list_models" => Some("list_models".to_string()),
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
            VideoGenAction::Txt2Vid => run_txt2vid(&args, ctx).await,
            VideoGenAction::Img2Vid => run_img2vid(&args, ctx).await,
            VideoGenAction::Status => run_status(&args, ctx),
            VideoGenAction::Cancel => run_cancel(&args, ctx),
            VideoGenAction::ListModels => run_list_models(&args, ctx).await,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{ComfyUiSettings, Config};
    use crate::tools::comfyui::{MediaMetadata, extract_outputs};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    #[test]
    fn snap_frame_length_matches_minimax_h3_17k_plus_5_grid() {
        // Matches ComfyMathExpression: max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17
        assert_eq!(snap_frame_length(0), 5);
        assert_eq!(snap_frame_length(1), 5);
        assert_eq!(snap_frame_length(5), 5);
        assert_eq!(snap_frame_length(6), 22);
        assert_eq!(snap_frame_length(22), 22);
        assert_eq!(snap_frame_length(48), 56); // 2.0s @ 24fps
        assert_eq!(snap_frame_length(72), 73); // 3.0s @ 24fps
        assert_eq!(snap_frame_length(120), 124); // 5.0s @ 24fps (verified from ComfyUI history)
        assert_eq!(snap_frame_length(124), 124);
        assert_eq!(snap_frame_length(360), 362); // 15.0s @ 24fps
    }

    #[test]
    fn resolve_frame_length_validates_duration_and_explicit_length() {
        let (len5, dur5) = resolve_frame_length(None, Some(5.0), 24.0).unwrap();
        assert_eq!(len5, 124);
        assert!((dur5 - 124.0 / 24.0).abs() < 1e-9);

        // Explicit length overrides duration and snaps up to 17k + 5.
        let (len_exp, _) = resolve_frame_length(Some(72), Some(5.0), 24.0).unwrap();
        assert_eq!(len_exp, 73);

        // Invalid durations / lengths fail cleanly.
        assert!(resolve_frame_length(None, Some(0.0), 24.0).is_err());
        assert!(resolve_frame_length(None, Some(-2.0), 24.0).is_err());
        assert!(resolve_frame_length(None, Some(31.0), 24.0).is_err());
        assert!(resolve_frame_length(None, Some(f64::NAN), 24.0).is_err());
        assert!(resolve_frame_length(Some(4), None, 24.0).is_err());
        assert!(resolve_frame_length(Some(1001), None, 24.0).is_err());
    }

    #[test]
    fn resolve_video_dimensions_snaps_to_multiple_of_32_and_matches_minimax_canvas() {
        // Default 768p 16:9 canvas.
        assert_eq!(
            resolve_video_dimensions(None, None, "").unwrap(),
            (1344, 768, false)
        );
        // 16:9 → 1344×768 (official 768p).
        assert_eq!(
            resolve_video_dimensions(None, None, "16:9").unwrap(),
            (1344, 768, true)
        );
        // 9:16 → 768×1344.
        assert_eq!(
            resolve_video_dimensions(None, None, "9:16").unwrap(),
            (768, 1344, true)
        );
        // 2:3 → 832×1248 (matches ResolutionSelector in ComfyUI history).
        assert_eq!(
            resolve_video_dimensions(None, None, "2:3").unwrap(),
            (832, 1248, true)
        );
        // 1:1 → 1024×1024.
        assert_eq!(
            resolve_video_dimensions(None, None, "1:1").unwrap(),
            (1024, 1024, true)
        );
        // Explicit dimensions snap to multiple of 32 and override aspect_ratio.
        assert_eq!(
            resolve_video_dimensions(Some(720), Some(1280), "16:9").unwrap(),
            (736, 1280, true)
        );
        // Too-small or invalid aspect ratios fail cleanly.
        assert!(resolve_video_dimensions(Some(32), Some(768), "").is_err());
        assert!(resolve_video_dimensions(None, None, "wide").is_err());
    }

    #[test]
    fn resolve_video_output_dir_defaults_and_overrides() {
        let ws = Path::new("/workspace");
        let def = resolve_video_output_dir(&ComfyUiSettings::default(), ws);
        assert!(
            def.ends_with("archon/videos"),
            "expected archon/videos, got {}",
            def.display()
        );

        let custom = ComfyUiSettings {
            video_output_dir: "renders/vid".into(),
            ..Default::default()
        };
        assert_eq!(
            resolve_video_output_dir(&custom, ws),
            PathBuf::from("/workspace/renders/vid")
        );
    }

    #[test]
    fn resolve_video_params_defaults_turbo_and_loras() {
        let base_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "A slow dolly shot across a sunlit studio."
        }))
        .unwrap();
        let p = resolve_video_params(&base_args).unwrap();
        assert_eq!(p.unet_name, DEFAULT_UNET);
        assert_eq!(p.clip_name, DEFAULT_CLIP);
        assert_eq!(p.clip_type, "minimax");
        assert_eq!(p.video_vae_name, DEFAULT_VIDEO_VAE);
        assert_eq!(p.audio_vae_name, DEFAULT_AUDIO_VAE);
        assert!(!p.turbo);
        assert_eq!(p.steps, 20);
        assert_eq!(p.length, 124);
        assert_eq!(p.fps, 24.0);
        assert_eq!(p.width, 1344);
        assert_eq!(p.height, 768);
        assert_eq!(p.sampler_name, "res_multistep");
        assert_eq!(p.scheduler, "simple");
        assert_eq!(p.filename_prefix, "video/MiniMax_H3");

        // `turbo: true` switches default steps to 8 and enables the turbo LoRA.
        let turbo_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "A slow dolly shot.",
            "turbo": true,
            "loras": [
                { "name": "minimax_h3/style.safetensors", "strength": 0.9, "trigger": "cinematic" }
            ]
        }))
        .unwrap();
        let pt = resolve_video_params(&turbo_args).unwrap();
        assert!(pt.turbo);
        assert_eq!(pt.steps, 8);
        assert_eq!(pt.turbo_lora_name, DEFAULT_TURBO_LORA);
        assert_eq!(pt.loras.len(), 1);
        assert_eq!(pt.loras[0].name, "minimax_h3/style.safetensors");
        assert_eq!(pt.loras[0].strength, 0.9);
        assert_eq!(pt.loras[0].trigger, "cinematic");
    }

    #[test]
    fn build_minimax_h3_graph_txt2vid_has_expected_nodes_and_wiring() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "Ocean waves crashing at dusk with gentle surf audio.",
            "seed": 12345,
            "duration": 3.0
        }))
        .unwrap();
        let p = resolve_video_params(&args).unwrap();
        let built = build_minimax_h3_graph(&p);
        let obj = built.graph.as_object().unwrap();

        // 4 loaders + MiniMaxH3 + 5 sampling + 2 VAE decode + CreateVideo + SaveVideo
        // + ImageFromBatch + SaveImage (lossless last frame) = 16 nodes.
        assert_eq!(obj.len(), 16);
        assert_eq!(built.save_video_node_id, "14");
        assert_eq!(built.save_last_frame_node_id, "16");

        assert_eq!(obj["1"]["class_type"], "UNETLoader");
        assert_eq!(obj["1"]["inputs"]["unet_name"], DEFAULT_UNET);
        assert_eq!(obj["2"]["class_type"], "CLIPLoader");
        assert_eq!(obj["2"]["inputs"]["type"], "minimax");
        assert_eq!(obj["3"]["class_type"], "VAELoader");
        assert_eq!(obj["3"]["inputs"]["vae_name"], DEFAULT_VIDEO_VAE);
        assert_eq!(obj["4"]["class_type"], "VAELoader");
        assert_eq!(obj["4"]["inputs"]["vae_name"], DEFAULT_AUDIO_VAE);

        // MiniMaxH3ImageToVideo (node 5) has no first_frame or last_frame in txt2vid.
        let h3 = &obj["5"];
        assert_eq!(h3["class_type"], "MiniMaxH3ImageToVideo");
        assert_eq!(h3["inputs"]["width"], 1344);
        assert_eq!(h3["inputs"]["height"], 768);
        assert_eq!(h3["inputs"]["length"], 73);
        assert!(h3["inputs"].get("first_frame").is_none());
        assert!(h3["inputs"].get("last_frame").is_none());

        // Sampling nodes wired directly to UNET when no LoRAs are active.
        assert_eq!(obj["6"]["class_type"], "RandomNoise");
        assert_eq!(obj["6"]["inputs"]["noise_seed"], 12345);
        assert_eq!(obj["7"]["class_type"], "BasicGuider");
        assert_eq!(obj["7"]["inputs"]["model"], json!(["1", 0]));
        assert_eq!(obj["7"]["inputs"]["conditioning"], json!(["5", 0]));
        assert_eq!(obj["8"]["class_type"], "KSamplerSelect");
        assert_eq!(obj["8"]["inputs"]["sampler_name"], "res_multistep");
        assert_eq!(obj["9"]["class_type"], "BasicScheduler");
        assert_eq!(obj["9"]["inputs"]["steps"], 20);
        assert_eq!(obj["9"]["inputs"]["model"], json!(["1", 0]));
        assert_eq!(obj["10"]["class_type"], "SamplerCustomAdvanced");
        assert_eq!(obj["10"]["inputs"]["latent_image"], json!(["5", 1]));

        // Video + audio decode → CreateVideo → SaveVideo.
        assert_eq!(obj["11"]["class_type"], "VAEDecode");
        assert_eq!(obj["11"]["inputs"]["vae"], json!(["3", 0]));
        assert_eq!(obj["12"]["class_type"], "VAEDecodeAudio");
        assert_eq!(obj["12"]["inputs"]["vae"], json!(["4", 0]));
        assert_eq!(obj["13"]["class_type"], "CreateVideo");
        assert_eq!(obj["13"]["inputs"]["images"], json!(["11", 0]));
        assert_eq!(obj["13"]["inputs"]["audio"], json!(["12", 0]));
        assert_eq!(obj["13"]["inputs"]["fps"], 24.0);
        assert_eq!(obj["14"]["class_type"], "SaveVideo");
        assert_eq!(obj["14"]["inputs"]["video"], json!(["13", 0]));
        assert_eq!(obj["14"]["inputs"]["filename_prefix"], "video/MiniMax_H3");

        // Lossless last-frame capture branch: VAEDecode -> ImageFromBatch -> SaveImage.
        assert_eq!(obj["15"]["class_type"], "ImageFromBatch");
        assert_eq!(obj["15"]["inputs"]["image"], json!(["11", 0]));
        assert_eq!(obj["15"]["inputs"]["batch_index"], 72);
        assert_eq!(obj["15"]["inputs"]["length"], 1);
        assert_eq!(obj["16"]["class_type"], "SaveImage");
        assert_eq!(obj["16"]["inputs"]["images"], json!(["15", 0]));
        assert_eq!(
            obj["16"]["inputs"]["filename_prefix"],
            "video/MiniMax_H3_lastframe"
        );
    }

    #[test]
    fn build_minimax_h3_graph_img2vid_auto_sizes_and_supports_first_and_last_frames() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Smooth camera push-in.",
            "turbo": true,
            "loras": [{ "name": "minimax_h3/custom.safetensors", "strength": 0.7, "trigger": "film look" }]
        }))
        .unwrap();
        let mut p = resolve_video_params(&args).unwrap();
        p.first_frame = Some("start.png".into());
        p.last_frame = Some("end.png".into());

        let built = build_minimax_h3_graph(&p);
        let obj = built.graph.as_object().unwrap();

        // Find nodes by class_type to verify wiring cleanly.
        let find_all = |ct: &str| -> Vec<(&String, &Value)> {
            obj.iter()
                .filter(|(_, v)| v["class_type"].as_str() == Some(ct))
                .collect()
        };

        // Turbo LoRA + user LoRA chained in order.
        let loras = find_all("LoraLoaderModelOnly");
        assert_eq!(loras.len(), 2);
        let turbo_node = obj.get("5").unwrap();
        assert_eq!(turbo_node["inputs"]["lora_name"], DEFAULT_TURBO_LORA);
        assert_eq!(turbo_node["inputs"]["model"], json!(["1", 0]));
        let user_lora = obj.get("6").unwrap();
        assert_eq!(
            user_lora["inputs"]["lora_name"],
            "minimax_h3/custom.safetensors"
        );
        assert_eq!(user_lora["inputs"]["model"], json!(["5", 0]));

        // Both frames loaded and resized via auto-detected GetImageSize dims.
        assert_eq!(find_all("LoadImage").len(), 2);
        assert_eq!(find_all("ImageScaleToTotalPixels").len(), 1);
        let (size_id, _) = find_all("GetImageSize")[0];
        assert_eq!(find_all("ResizeImageMaskNode").len(), 2);

        let (_, h3) = find_all("MiniMaxH3ImageToVideo")[0];
        assert_eq!(h3["inputs"]["width"], json!([size_id, 0]));
        assert_eq!(h3["inputs"]["height"], json!([size_id, 1]));
        assert!(h3["inputs"].get("first_frame").is_some());
        assert!(h3["inputs"].get("last_frame").is_some());
        assert_eq!(h3["inputs"]["prompt"], "Smooth camera push-in., film look");

        // BasicGuider & BasicScheduler consume the final LoRA output (node 6).
        let (_, guider) = find_all("BasicGuider")[0];
        assert_eq!(guider["inputs"]["model"], json!(["6", 0]));
        let (_, sched) = find_all("BasicScheduler")[0];
        assert_eq!(sched["inputs"]["model"], json!(["6", 0]));
        assert_eq!(sched["inputs"]["steps"], 8);
    }

    #[test]
    fn build_minimax_h3_graph_img2vid_with_explicit_aspect_ratio_skips_auto_size_probe() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Portrait motion.",
            "aspect_ratio": "2:3"
        }))
        .unwrap();
        let mut p = resolve_video_params(&args).unwrap();
        p.first_frame = Some("portrait.png".into());

        let built = build_minimax_h3_graph(&p);
        let obj = built.graph.as_object().unwrap();

        assert!(
            !obj.values()
                .any(|v| v["class_type"] == "ImageScaleToTotalPixels")
        );
        assert!(!obj.values().any(|v| v["class_type"] == "GetImageSize"));

        let resize = obj
            .values()
            .find(|v| v["class_type"] == "ResizeImageMaskNode")
            .unwrap();
        assert_eq!(resize["inputs"]["resize_type.width"], 832);
        assert_eq!(resize["inputs"]["resize_type.height"], 1248);

        let h3 = obj
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ImageToVideo")
            .unwrap();
        assert_eq!(h3["inputs"]["width"], 832);
        assert_eq!(h3["inputs"]["height"], 1248);
        assert!(h3["inputs"].get("first_frame").is_some());
        assert!(h3["inputs"].get("last_frame").is_none());
    }

    #[test]
    fn extract_outputs_parses_save_video_metadata() {
        // Real SaveVideo output shape from ComfyUI /history.
        let outputs = json!({
            "92": {
                "animated": [true],
                "images": [{
                    "filename": "MiniMax_H3_00043_.mp4",
                    "subfolder": "video",
                    "type": "output",
                    "metadata": {
                        "duration": 5.166666666666667,
                        "fps": 24.0,
                        "frame_count": 124,
                        "height": 1248,
                        "kind": "video",
                        "width": 832
                    }
                }]
            }
        });
        let items = extract_outputs(&outputs, VIDEO_OUTPUT_KEYS);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].filename, "MiniMax_H3_00043_.mp4");
        assert_eq!(items[0].subfolder, "video");
        assert_eq!(items[0].typ, "output");
        assert_eq!(
            items[0].metadata,
            Some(MediaMetadata {
                width: Some(832),
                height: Some(1248),
                fps: Some(24.0),
                duration: Some(5.166666666666667),
                frame_count: Some(124),
            })
        );
    }

    #[test]
    fn args_accept_image_alias_and_stringified_numbers() {
        let args: VideoGenArgs = crate::tools::parse_args(
            &json!({
                "action": "img2vid",
                "prompt": "Gentle breeze",
                "image": "portrait.png",
                "duration": "5.0",
                "turbo": "true",
                "steps": "8"
            }),
            Tool::NAME,
        )
        .unwrap();
        assert_eq!(args.action, VideoGenAction::Img2Vid);
        assert_eq!(args.first_frame, "portrait.png");
        assert_eq!(args.duration, Some(5.0));
        assert_eq!(args.turbo, Some(true));
        assert_eq!(args.steps, Some(8));
    }

    #[test]
    fn positional_keys_and_header_label_work() {
        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("txt2vid", &map), &["action"]);
        assert_eq!(Tool::positional_keys("img2vid", &map), &["action"]);
        map.insert("action".into(), json!("img2vid"));
        assert_eq!(
            Tool::positional_keys("slow pan", &map),
            &["prompt", "first_frame", "last_frame"]
        );

        assert_eq!(
            Tool::header_label(&json!({ "action": "txt2vid", "prompt": "a neon street" }))
                .as_deref(),
            Some("txt2vid [a neon street]")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "cancel", "job_id": "bg-2" })).as_deref(),
            Some("cancel bg-2")
        );
    }

    #[test]
    fn list_models_metadata_works() {
        // `list_models` is a recognized subaction with no positional args.
        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("list_models", &map), &["action"]);
        map.insert("action".into(), json!("list_models"));
        assert_eq!(Tool::positional_keys("anything", &map), &[] as &[&str]);
        assert_eq!(
            Tool::header_label(&json!({ "action": "list_models" })).as_deref(),
            Some("list_models")
        );
        // And it deserializes from JSON.
        let args: VideoGenArgs =
            crate::tools::parse_args(&json!({ "action": "list_models" }), Tool::NAME).unwrap();
        assert_eq!(args.action, VideoGenAction::ListModels);
    }

    #[test]
    fn format_object_info_reports_loader_options() {
        let info = json!({
            "UNETLoader": { "input": { "required": { "unet_name": [ ["a.safetensors", "b.safetensors"], {}] } } },
            "CLIPLoader": { "input": { "required": {
                "clip_name1": [ ["clip1.safetensors"], {} ],
                "type": [ ["minimax", "sdxl"], {} ]
            } } },
            "VAELoader": { "input": { "required": { "vae_name": [ ["vae.safetensors"], {}] } } },
            "LoraLoaderModelOnly": { "input": { "required": { "name": [ ["lora1.safetensors", "lora2.safetensors"], {}] } } },
            "SomeOtherNode": { "input": { "required": { "foo": [ ["ignored"], {}] } } }
        });
        let out = format_object_info(&info, &[]).unwrap();
        assert!(out.contains("### UNETLoader"));
        assert!(out.contains("unet_name:"));
        assert!(out.contains("- a.safetensors"));
        assert!(out.contains("- b.safetensors"));
        assert!(out.contains("### CLIPLoader"));
        assert!(out.contains("clip_name1:"));
        assert!(out.contains("type:"));
        assert!(out.contains("- minimax"));
        assert!(out.contains("### VAELoader"));
        assert!(out.contains("- vae.safetensors"));
        assert!(out.contains("### LoraLoaderModelOnly"));
        assert!(out.contains("- lora1.safetensors"));
        // Non-loader nodes are not reported.
        assert!(!out.contains("SomeOtherNode"));
        assert!(!out.contains("ignored"));
    }

    #[test]
    fn format_object_info_handles_missing_nodes() {
        let out = format_object_info(&json!({}), &[]).unwrap();
        // Header is still emitted; no loader sections appear.
        assert!(out.contains("Available ComfyUI models"));
        assert!(!out.contains("### "));
    }

    #[test]
    fn format_object_info_filters_by_prefix() {
        let info = json!({
            "UNETLoader": { "input": { "required": { "unet_name": [
                ["minimax_h3/video_model.safetensors", "sdxl_base.safetensors", "flux_dev.safetensors"], {}
            ] } } },
            "CLIPLoader": { "input": { "required": {
                "clip_name1": [ ["minimax_h3/clip.safetensors", "sdxl_clip.safetensors"], {} ],
                "type": [ ["minimax", "sdxl"], {} ]
            } } },
            "VAELoader": { "input": { "required": { "vae_name": [
                ["minimax_h3/video_vae.safetensors", "sdxl_vae.safetensors"], {}
            ] } } },
            "LoraLoaderModelOnly": { "input": { "required": { "name": [
                ["minimax_h3/turbo_lora.safetensors", "style_lora.safetensors"], {}
            ] } } }
        });

        // With no prefixes, all models are shown.
        let out_all = format_object_info(&info, &[]).unwrap();
        assert!(out_all.contains("- minimax_h3/video_model.safetensors"));
        assert!(out_all.contains("- sdxl_base.safetensors"));
        assert!(out_all.contains("- flux_dev.safetensors"));

        // With "minimax_h3/" prefix, only matching models are shown.
        let prefixes = vec!["minimax_h3/".to_string()];
        let out_filtered = format_object_info(&info, &prefixes).unwrap();
        assert!(out_filtered.contains("(filtered to prefixes: minimax_h3/)"));
        assert!(out_filtered.contains("- minimax_h3/video_model.safetensors"));
        assert!(out_filtered.contains("- minimax_h3/clip.safetensors"));
        assert!(out_filtered.contains("- minimax_h3/video_vae.safetensors"));
        assert!(out_filtered.contains("- minimax_h3/turbo_lora.safetensors"));
        // Non-matching models are hidden.
        assert!(!out_filtered.contains("- sdxl_base.safetensors"));
        assert!(!out_filtered.contains("- flux_dev.safetensors"));
        assert!(!out_filtered.contains("- sdxl_clip.safetensors"));
        assert!(!out_filtered.contains("- sdxl_vae.safetensors"));
        assert!(!out_filtered.contains("- style_lora.safetensors"));
        // Filtered-out count is reported.
        assert!(out_filtered.contains("non-matching entries hidden"));

        // Scalar params (like "type") are still shown unfiltered.
        assert!(out_filtered.contains("type:"));
        assert!(out_filtered.contains("- minimax"));
        assert!(out_filtered.contains("- sdxl"));
    }

    #[test]
    fn format_object_info_prefix_no_match_shows_placeholder() {
        let info = json!({
            "UNETLoader": { "input": { "required": { "unet_name": [
                ["sdxl_base.safetensors"], {}
            ] } } }
        });
        let prefixes = vec!["minimax_h3/".to_string()];
        let out = format_object_info(&info, &prefixes).unwrap();
        assert!(out.contains("(none match configured prefixes)"));
        assert!(!out.contains("- sdxl_base.safetensors"));
    }

    fn test_video_ctx(
        session_id: Option<&str>,
        bg_tasks: Option<crate::engine::BackgroundTaskSpawner>,
        out_dir: &Path,
    ) -> ToolContext {
        let mut cfg = Config::default();
        cfg.app.http_allow_private = true;
        cfg.comfyui.video_output_dir = out_dir.to_string_lossy().into_owned();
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
    async fn run_img2vid_fails_fast_when_no_attachment_or_frame() {
        let out_dir = tempfile::tempdir().unwrap();
        let mut ctx = test_video_ctx(None, None, out_dir.path());
        ctx.config.app.http_allow_private = false;

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Gentle camera push-in."
        }))
        .unwrap();
        let err = run_img2vid(&args, &ctx).await.unwrap_err().to_string();
        assert!(err.contains("No attached image found"), "{err}");
    }

    #[tokio::test]
    async fn run_txt2vid_async_submits_polls_downloads_and_reports_metadata() {
        use crate::engine::{BackgroundTaskEvent, BackgroundTaskSpawner};
        use axum::{
            Router,
            routing::{get, post},
        };
        use tokio::sync::watch;

        let (release_tx, release_rx) = watch::channel(false);
        let app = Router::new()
            .route(
                "/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "h3-prompt-1" })) }),
            )
            .route(
                "/history/h3-prompt-1",
                get(move || {
                    let mut rx = release_rx.clone();
                    async move {
                        let _ = rx.wait_for(|&ready| ready).await;
                        axum::Json(json!({
                            "h3-prompt-1": {
                                "outputs": {
                                    "92": {
                                        "animated": [true],
                                        "images": [{
                                            "filename": "MiniMax_H3_00001_.mp4",
                                            "subfolder": "video",
                                            "type": "output",
                                            "metadata": {
                                                "duration": 5.166666666666667,
                                                "fps": 24.0,
                                                "frame_count": 124,
                                                "height": 768,
                                                "kind": "video",
                                                "width": 1344
                                            }
                                        }]
                                    }
                                }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let (spawner, mut bg_rx) = BackgroundTaskSpawner::new();
        let ctx = test_video_ctx(Some("sess-vid"), Some(spawner.clone()), out_dir.path());
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "Rain falling on neon pavement with soft thunder.",
            "seed": 77,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let ack = run_txt2vid(&args, &ctx).await.unwrap();
        assert!(ack.contains("Queued MiniMax H3 text-to-video"), "{ack}");
        assert!(ack.contains("bg-1"), "{ack}");
        assert!(ack.contains("h3-prompt-1"), "{ack}");
        assert_eq!(spawner.active_count(), 1);

        let _ = release_tx.send(true);
        let mut finished = None;
        while let Some(ev) = bg_rx.recv().await {
            if let BackgroundTaskEvent::Finished { .. } = ev {
                finished = Some(ev);
                break;
            }
        }
        let expected_path = out_dir.path().join("MiniMax_H3_00001_.mp4");
        match finished.expect("expected Finished event") {
            BackgroundTaskEvent::Finished {
                id,
                tool_name,
                output,
                ..
            } => {
                assert_eq!(id, "bg-1");
                assert_eq!(tool_name, "video_gen:txt2vid");
                let body = output.expect("expected Ok output");
                assert!(
                    body.contains("Generated 1 video(s) via MiniMax H3"),
                    "{body}"
                );
                assert!(
                    body.contains(&expected_path.display().to_string()),
                    "{body}"
                );
                assert!(body.contains("1344x768"), "{body}");
                assert!(body.contains("124 frames @ 24fps"), "{body}");
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert!(expected_path.exists());
        server.abort();
    }

    #[tokio::test]
    async fn run_img2vid_uploads_first_frame_and_supports_status_and_cancel() {
        use crate::engine::BackgroundTaskSpawner;
        use axum::{
            Router,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let uploaded = Arc::new(AtomicUsize::new(0));
        let submitted_graph = Arc::new(Mutex::new(Value::Null));
        let interrupts = Arc::new(AtomicUsize::new(0));
        let up_srv = Arc::clone(&uploaded);
        let sub_srv = Arc::clone(&submitted_graph);
        let int_srv = Arc::clone(&interrupts);

        let app = Router::new()
            .route(
                "/upload/image",
                post(move |_body: axum::body::Bytes| {
                    let up = Arc::clone(&up_srv);
                    async move {
                        up.fetch_add(1, Ordering::SeqCst);
                        axum::Json(json!({
                            "name": "uploaded_first.png",
                            "subfolder": "",
                            "type": "input"
                        }))
                    }
                }),
            )
            .route(
                "/prompt",
                post(move |body: String| {
                    let sub = Arc::clone(&sub_srv);
                    async move {
                        if let Ok(parsed) = serde_json::from_str::<Value>(&body) {
                            *sub.lock().unwrap() = parsed["prompt"].clone();
                        }
                        axum::Json(json!({ "prompt_id": "h3-i2v-1" }))
                    }
                }),
            )
            .route(
                "/history/h3-i2v-1",
                get(|| async { std::future::pending::<axum::Json<Value>>().await }),
            )
            .route(
                "/queue",
                post(|| async { axum::http::StatusCode::OK }).get(|| async {
                    axum::Json(json!({
                        "queue_running": [[0, "h3-i2v-1", {}, {}, []]],
                        "queue_pending": []
                    }))
                }),
            )
            .route(
                "/interrupt",
                post(move || {
                    let ints = Arc::clone(&int_srv);
                    async move {
                        ints.fetch_add(1, Ordering::SeqCst);
                        axum::http::StatusCode::OK
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let src_dir = tempfile::tempdir().unwrap();
        let frame_png = src_dir.path().join("first.png");
        std::fs::write(&frame_png, b"\x89PNG\r\n\x1a\nfake").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let (spawner, _bg_rx) = BackgroundTaskSpawner::new();
        let mut ctx = test_video_ctx(Some("sess-i2v"), Some(spawner.clone()), out_dir.path());
        ctx.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "She turns slowly toward the camera.",
            "first_frame": "first.png",
            "aspect_ratio": "2:3",
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let ack = run_img2vid(&args, &ctx).await.unwrap();
        assert!(ack.contains("Queued MiniMax H3 image-to-video"), "{ack}");
        assert_eq!(uploaded.load(Ordering::SeqCst), 1);

        let graph = submitted_graph.lock().unwrap().clone();
        let load = graph
            .as_object()
            .unwrap()
            .values()
            .find(|v| v["class_type"] == "LoadImage")
            .unwrap();
        assert_eq!(load["inputs"]["image"], "uploaded_first.png");

        // Status shows the active video_gen job.
        let status_args: VideoGenArgs =
            serde_json::from_value(json!({ "action": "status" })).unwrap();
        let status = run_status(&status_args, &ctx).unwrap();
        assert!(status.contains("video_gen:img2vid"), "{status}");

        // Cancel stops it and signals ComfyUI /interrupt.
        let cancel_args: VideoGenArgs =
            serde_json::from_value(json!({ "action": "cancel" })).unwrap();
        let cancelled = run_cancel(&cancel_args, &ctx).unwrap();
        assert!(
            cancelled.contains("Cancelled video_gen background job bg-1"),
            "{cancelled}"
        );
        assert_eq!(spawner.active_count(), 0);

        for _ in 0..50 {
            if interrupts.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(interrupts.load(Ordering::SeqCst), 1);

        server.abort();
    }

    #[test]
    fn last_frame_filename_prefix_handles_regular_and_trailing_slash() {
        assert_eq!(
            last_frame_filename_prefix("video/MiniMax_H3"),
            "video/MiniMax_H3_lastframe"
        );
        assert_eq!(last_frame_filename_prefix("video/"), "video/lastframe");
        assert_eq!(last_frame_filename_prefix("clip"), "clip_lastframe");
    }

    #[test]
    fn partition_video_outputs_uses_node_ids_with_extension_fallback() {
        let saved = vec![
            SavedMedia {
                node_id: "14".into(),
                filename: "MiniMax_H3_00001_.mp4".into(),
                subfolder: "video".into(),
                typ: "output".into(),
                local_path: Some(PathBuf::from("/tmp/MiniMax_H3_00001_.mp4")),
                download_error: None,
                metadata: None,
            },
            SavedMedia {
                node_id: "16".into(),
                filename: "MiniMax_H3_lastframe_00001_.png".into(),
                subfolder: "video".into(),
                typ: "output".into(),
                local_path: Some(PathBuf::from("/tmp/MiniMax_H3_lastframe_00001_.png")),
                download_error: None,
                metadata: None,
            },
            // Unrecognized node IDs fall back to filename extension.
            SavedMedia {
                node_id: "99".into(),
                filename: "extra_frame.png".into(),
                subfolder: "".into(),
                typ: "output".into(),
                local_path: None,
                download_error: None,
                metadata: None,
            },
            SavedMedia {
                node_id: "100".into(),
                filename: "extra_clip.mp4".into(),
                subfolder: "".into(),
                typ: "output".into(),
                local_path: None,
                download_error: None,
                metadata: None,
            },
        ];

        let (videos, last_frames) = partition_video_outputs(&saved, "14", "16");
        assert_eq!(videos.len(), 2);
        assert_eq!(videos[0].filename, "MiniMax_H3_00001_.mp4");
        assert_eq!(videos[1].filename, "extra_clip.mp4");
        assert_eq!(last_frames.len(), 2);
        assert_eq!(last_frames[0].filename, "MiniMax_H3_lastframe_00001_.png");
        assert_eq!(last_frames[1].filename, "extra_frame.png");
    }

    #[tokio::test]
    async fn resolve_input_image_supports_last_video_selectors_and_video_output_dir() {
        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-last-vid-sel"), None, out_dir.path());

        // Fails fast before any video has been generated in the session.
        let err = resolve_input_image("last_video", &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("No previously generated video"), "{err}");

        let frame_path = out_dir.path().join("MiniMax_H3_lastframe_00001_.png");
        std::fs::write(&frame_path, b"\x89PNG\r\n\x1a\nfake").unwrap();

        record_generated_video(
            Some("sess-last-vid-sel"),
            LastGeneratedVideo {
                video_path: Some(out_dir.path().join("MiniMax_H3_00001_.mp4")),
                last_frame_path: frame_path.clone(),
                width: Some(1344),
                height: Some(768),
                fps: Some(24.0),
            },
        );

        assert_eq!(
            resolve_input_image("last_video", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(frame_path.clone())
        );
        assert_eq!(
            resolve_input_image("@last_video", &ctx).await.unwrap(),
            InputImageSource::LocalUpload(frame_path.clone())
        );
        assert_eq!(
            resolve_input_image("last_video:last_frame", &ctx)
                .await
                .unwrap(),
            InputImageSource::LocalUpload(frame_path.clone())
        );

        // Bare filename and explicit path inside `video_output_dir` resolve cleanly.
        let canon = dunce::canonicalize(&frame_path).unwrap();
        assert_eq!(
            resolve_input_image("MiniMax_H3_lastframe_00001_.png", &ctx)
                .await
                .unwrap(),
            InputImageSource::LocalUpload(canon.clone())
        );
        assert_eq!(
            resolve_input_image(&frame_path.to_string_lossy(), &ctx)
                .await
                .unwrap(),
            InputImageSource::LocalUpload(canon)
        );
    }

    #[tokio::test]
    async fn txt2vid_captures_last_frame_and_img2vid_continues_from_last_video_preserving_dims() {
        use axum::{
            Router,
            extract::Query,
            routing::{get, post},
        };
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let uploaded_names: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sub_srv = Arc::clone(&submitted_graphs);
        let up_srv = Arc::clone(&uploaded_names);

        let app = Router::new()
            .route(
                "/upload/image",
                post(move |body: axum::body::Bytes| {
                    let up = Arc::clone(&up_srv);
                    async move {
                        let text = String::from_utf8_lossy(&body).into_owned();
                        up.lock().unwrap().push(text);
                        axum::Json(json!({
                            "name": "uploaded_lastframe.png",
                            "subfolder": "",
                            "type": "input"
                        }))
                    }
                }),
            )
            .route(
                "/prompt",
                post(move |body: String| {
                    let sub = Arc::clone(&sub_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        let mut guard = sub.lock().unwrap();
                        guard.push(parsed["prompt"].clone());
                        let prompt_id = format!("h3-chain-{}", guard.len());
                        axum::Json(json!({ "prompt_id": prompt_id }))
                    }
                }),
            )
            .route(
                "/history/h3-chain-1",
                get(|| async {
                    axum::Json(json!({
                        "h3-chain-1": {
                            "outputs": {
                                "14": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "MiniMax_H3_00001_.mp4",
                                        "subfolder": "video",
                                        "type": "output",
                                        "metadata": {
                                            "duration": 5.166666666666667,
                                            "fps": 24.0,
                                            "frame_count": 124,
                                            "height": 768,
                                            "kind": "video",
                                            "width": 1344
                                        }
                                    }]
                                },
                                "16": {
                                    "images": [{
                                        "filename": "MiniMax_H3_lastframe_00001_.png",
                                        "subfolder": "video",
                                        "type": "output"
                                    }]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/history/h3-chain-2",
                get(|| async {
                    axum::Json(json!({
                        "h3-chain-2": {
                            "outputs": {
                                "16": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "MiniMax_H3_00002_.mp4",
                                        "subfolder": "video",
                                        "type": "output",
                                        "metadata": {
                                            "duration": 5.166666666666667,
                                            "fps": 24.0,
                                            "frame_count": 124,
                                            "height": 768,
                                            "kind": "video",
                                            "width": 1344
                                        }
                                    }]
                                },
                                "18": {
                                    "images": [{
                                        "filename": "MiniMax_H3_lastframe_00002_.png",
                                        "subfolder": "video",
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
                get(|Query(params): Query<HashMap<String, String>>| async move {
                    let fname = params.get("filename").cloned().unwrap_or_default();
                    if fname.ends_with(".png") {
                        b"\x89PNG\r\n\x1a\nlastframe_bytes".to_vec()
                    } else {
                        b"\x00\x00\x00\x18ftypmp42".to_vec()
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-chain-e2e"), None, out_dir.path());

        // Step 1: txt2vid generates clip 1 + lossless lastframe PNG.
        let clip1_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "A boat glides across a misty harbor at dawn.",
            "seed": 11,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let clip1_out = run_txt2vid(&clip1_args, &ctx).await.unwrap();
        let clip1_vid = out_dir.path().join("MiniMax_H3_00001_.mp4");
        let clip1_frame = out_dir.path().join("MiniMax_H3_lastframe_00001_.png");
        assert!(
            clip1_out.contains("Generated 1 video(s) via MiniMax H3"),
            "{clip1_out}"
        );
        assert!(
            clip1_out.contains(&format!("video: {}", clip1_vid.display())),
            "{clip1_out}"
        );
        assert!(
            clip1_out.contains(&format!("last_frame: {}", clip1_frame.display())),
            "{clip1_out}"
        );
        assert!(clip1_vid.is_file());
        assert!(clip1_frame.is_file());

        let recorded = last_generated_video("sess-chain-e2e").unwrap();
        assert_eq!(recorded.video_path.as_deref(), Some(clip1_vid.as_path()));
        assert_eq!(recorded.last_frame_path, clip1_frame);
        assert_eq!(recorded.width, Some(1344));
        assert_eq!(recorded.height, Some(768));
        assert_eq!(recorded.fps, Some(24.0));

        // Step 2: img2vid with `first_frame: "last_video"` uploads clip 1's last frame
        // and preserves exact 1344x768 dimensions (no ImageScaleToTotalPixels shrink).
        let clip2_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "The boat docks gently as seagulls wheel overhead.",
            "first_frame": "last_video",
            "seed": 22,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let clip2_out = run_img2vid(&clip2_args, &ctx).await.unwrap();
        let clip2_frame = out_dir.path().join("MiniMax_H3_lastframe_00002_.png");
        assert!(clip2_out.contains("size: 1344x768"), "{clip2_out}");
        assert!(
            clip2_out.contains(&format!("last_frame: {}", clip2_frame.display())),
            "{clip2_out}"
        );

        let uploads = uploaded_names.lock().unwrap();
        assert_eq!(uploads.len(), 1);
        assert!(
            uploads[0].contains("MiniMax_H3_lastframe_00001_.png"),
            "expected clip 1 lastframe upload, got: {}",
            uploads[0]
        );

        // Verify the submitted clip 2 graph used explicit 1344x768 (no 0.9 MP auto-size probe).
        let graphs = submitted_graphs.lock().unwrap();
        assert_eq!(graphs.len(), 2);
        let g2 = graphs[1].as_object().unwrap();
        assert!(
            !g2.values()
                .any(|v| v["class_type"] == "ImageScaleToTotalPixels"),
            "continuation should inherit exact dimensions instead of 0.9 MP auto-size"
        );
        let h3 = g2
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ImageToVideo")
            .unwrap();
        assert_eq!(h3["inputs"]["width"], 1344);
        assert_eq!(h3["inputs"]["height"], 768);

        // Session now tracks clip 2's last frame for clip 3 chaining!
        let recorded2 = last_generated_video("sess-chain-e2e").unwrap();
        assert_eq!(recorded2.last_frame_path, clip2_frame);

        server.abort();
    }

    #[test]
    fn inherit_last_video_settings_respects_explicit_overrides() {
        let prev = LastGeneratedVideo {
            video_path: None,
            last_frame_path: PathBuf::from("/tmp/last.png"),
            width: Some(1344),
            height: Some(768),
            fps: Some(30.0),
        };

        // Without explicit size or fps, inherits 1344x768 @ 30fps and snaps length to 17k+5.
        let args_inherit: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Continue smoothly.",
            "first_frame": "last_video",
            "duration": 2.0
        }))
        .unwrap();
        let mut p_inherit = resolve_video_params(&args_inherit).unwrap();
        assert!(!p_inherit.use_custom_size);
        inherit_last_video_settings(&args_inherit, &mut p_inherit, &prev).unwrap();
        assert!(p_inherit.use_custom_size);
        assert_eq!(p_inherit.width, 1344);
        assert_eq!(p_inherit.height, 768);
        assert_eq!(p_inherit.fps, 30.0);
        // 2.0s @ 30fps = 60 frames → snapped up on 17k+5 grid = 73 frames.
        assert_eq!(p_inherit.length, 73);

        // Explicit aspect_ratio and fps take precedence over inherited values.
        let args_override: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Switch to portrait.",
            "first_frame": "last_video",
            "aspect_ratio": "2:3",
            "fps": 24.0
        }))
        .unwrap();
        let mut p_override = resolve_video_params(&args_override).unwrap();
        inherit_last_video_settings(&args_override, &mut p_override, &prev).unwrap();
        assert_eq!(p_override.width, 832);
        assert_eq!(p_override.height, 1248);
        assert_eq!(p_override.fps, 24.0);
    }
}
