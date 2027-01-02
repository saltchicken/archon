//! `video_gen` — generate videos (with native stereo audio) via a local or
//! remote ComfyUI server using MiniMax H3.
//!
//! Encapsulates MiniMax H3 ComfyUI workflows (use [`super::video_ops`] for all
//! local `ffmpeg`/`ffprobe` operations such as `info`, `retime`, `trim`,
//! `resize`, `crop`, `extract_frame`, and `stitch`):
//! - `txt2vid` (t2va): text-to-video with joint stereo audio
//! - `img2vid` (fl2va): first-frame and/or last-frame image-to-video with joint
//!   stereo audio
//! - `ref2vid` (ref2va): full-reference video+audio generation/continuation/editing
//!   via `MiniMaxH3ReferenceToVideo` (`<Picture i>`, `<Video k>`, `<Audio j>`)
//! - `list_models`: list ComfyUI models

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        AspectMismatchMode, ComfyTimeouts, InputImageSource, LastGeneratedVideo, LoraSpec,
        ModelScope, ModelsListRequest, ResolvedLora, SavedMedia, SubmitSpec, api_url,
        append_lora_triggers, build_client, build_default_filename_prefix, cancel_comfy_prompt,
        chain_loras, comfy_task_key, compute_resize_plan, emit_progress, find_node_id_by_class,
        format_list_models_label, format_prompt_label, format_prompt_label_str, format_saved_media,
        insert_lanczos_center_scale, last_generated_video_entry_for_path, list_models_for_scope,
        parse_aspect_ratio, poll_history_and_download, probe_input_image_dims, random_seed,
        resolve_filename_prefix, resolve_input_audio_or_server, resolve_input_image,
        resolve_input_video_or_server, resolve_lora_specs, resolve_video_output_dir, snap_dim,
        str_or_default, submit_prompt, submit_with_bg_support, upload_source,
    },
    video_media::{VideoProbeInfo, probe_video},
};
use crate::engine::{BackgroundProgress, BackgroundTaskSpec, cancel_hook};
use anyhow::{Context, Result, bail};
use reqwest::Url;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// ── MiniMax H3 defaults ──────────────────────────────────────────────────────
const DEFAULT_UNET: &str = "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
const DEFAULT_CLIP: &str = "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
const DEFAULT_CLIP_TYPE: &str = "minimax";
const DEFAULT_VIDEO_VAE: &str = "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors";
const DEFAULT_AUDIO_VAE: &str = "minimax_h3/minimax_h3_audio_vae_fp32.safetensors";
const DEFAULT_TURBO_LORA: &str =
    "minimax_h3/turbo/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";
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
/// MiniMax H3 default landscape canvas: 768p ~16:9 (1376×768), closest multiple of 32.
const DEFAULT_WIDTH: u32 = 1376;
const DEFAULT_HEIGHT: u32 = 768;
const DIM_MULTIPLE: u32 = 32;
const MIN_DIM: u32 = 64;
/// Upper bound on either edge for `aspect_ratio`-derived 768p dimensions so
/// extreme aspect ratios cannot blow up VRAM.
const MAX_AUTO_DIM: u32 = 2048;
const DEFAULT_FILENAME_SUBDIR: &str = "video";
const DEFAULT_FILENAME_FALLBACK: &str = "minimax_h3";
const VIDEO_OUTPUT_KEYS: &[&str] = &["images", "videos", "gifs"];
const MAX_REF_IMAGES: usize = 9;
const MAX_REF_VIDEOS: usize = 3;
const MAX_REF_AUDIOS: usize = 3;
const DEFAULT_REF_IMAGE_SIZE: &str = "match";
const DEFAULT_LOOP_FRAMES: u32 = 5;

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
    /// Generate, continue, or edit a video using MiniMax H3 Full-Reference mode (`ref2va` / `MiniMaxH3ReferenceToVideo`) with reference images (`<Picture i>`), reference videos + soundtracks (`<Video k>`, `<Audio j>`), and standalone reference audios (`<Audio j>`).
    #[serde(rename = "ref2vid")]
    Ref2Vid,
    /// Generate a multi-clip video by chaining MiniMax H3 ref2va clips with
    /// motion context (`MiniMaxH3MotionContext`): each clip continues from the
    /// previous clip's saved latent, so motion and sound carry across the join.
    #[serde(rename = "motion_chain")]
    MotionChain,
    /// List installed video-generation models on ComfyUI (scoped to
    /// `[comfyui.model_prefixes].video` and grouped by model family prefix).
    #[serde(rename = "list_models")]
    ListModels,
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoGenArgs {
    /// The `video_gen` action to run (`txt2vid`, `img2vid`, `ref2vid`, or `list_models`).
    action: VideoGenAction,
    /// Text prompt describing shots, motion, camera movement, and accompanying
    /// audio (dialogue, sound effects, ambience, music). Required for `txt2vid`
    /// and `img2vid`.
    #[serde(default)]
    prompt: String,
    /// For `motion_chain`: one prompt per segment (changes the action each clip
    /// while the latent handoff keeps the scene continuous). Must have exactly
    /// one entry per `segments`. When omitted, the single `prompt` is reused for
    /// every clip.
    #[serde(default)]
    prompts: Option<Vec<String>>,
    /// For `motion_chain`: per-segment LoRA stacks (outer length must equal
    /// `segments`). Each entry is a list of `{ name, strength?, trigger? }`
    /// objects stacked after the turbo LoRA and any global `lora_name` /
    /// `loras` for that clip (use `[]` for segments with no extra LoRAs). Each
    /// entry's optional `trigger` phrase is appended to that segment's prompt
    /// only.
    #[serde(default)]
    segment_loras: Option<Vec<Vec<LoraSpec>>>,
    /// First-frame keyframe image for `img2vid` (also accepted via alias `image`):
    /// a local image path, a filename already in ComfyUI's input folder, or a
    /// session selector (`"i#N"`, `"attachment"`, `"attachment:N"`,
    /// `"last_generated"`). When both `first_frame` and `last_frame` are omitted
    /// for `img2vid`, uses the most recent TUI attachment or the most recently
    /// generated image in this session.
    #[serde(default, alias = "image")]
    first_frame: String,
    /// Optional last-frame keyframe image for `img2vid` (first/last-frame
    /// interpolation or end-frame conditioning). Accepts the same paths and
    /// session selectors as `first_frame`.
    #[serde(default)]
    last_frame: String,
    /// Output video width in pixels (snapped to a multiple of 32; default 1376
    /// for 768p ~16:9 landscape; pass `aspect_ratio="3:4"` or `width=768,
    /// height=1024` for 768p portrait). Predetermined by caller/knowledge —
    /// external input images never dictate output dimensions (continuing a
    /// session-generated clip via `ref2vid` `ref_videos` preserves its exact
    /// dimensions unless overridden).
    #[serde(default)]
    width: Option<u32>,
    /// Output video height in pixels (snapped to a multiple of 32; default 768
    /// for 768p ~16:9 landscape; pass `aspect_ratio="3:4"` or `width=768,
    /// height=1024` for 768p portrait). Predetermined by caller/knowledge —
    /// external input images never dictate output dimensions (continuing a
    /// session-generated clip via `ref2vid` `ref_videos` preserves its exact
    /// dimensions unless overridden).
    #[serde(default)]
    height: Option<u32>,
    /// Aspect ratio to generate at, e.g. `"16:9"` (1376×768), `"3:4"` (768×1024),
    /// `"9:16"`, `"2:3"`, `"1:1"` (or a bare number like `"1.78"`). When set
    /// and no explicit `width`/`height` are given, dimensions are derived with
    /// the shorter side fixed at 768px (capped at 2048px on the longer side)
    /// and snapped to a multiple of 32. Explicit `width`/`height` take
    /// precedence.
    #[serde(default)]
    aspect_ratio: String,
    /// Target video duration in seconds (default `5.0`, max `30.0`; MiniMax H3
    /// is designed for up to ~15s). Converted to a valid frame `length` on the
    /// model's `17k + 5` grid at `fps` (e.g. 5.0s @ 24fps → 124 frames).
    /// Ignored when `length` is explicitly set.
    /// For `ref2vid` with a local reference video, the default is instead the
    /// first reference video's own duration (snapped up to the `17k + 5` grid)
    /// unless `duration` or `length` is explicitly specified.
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
    /// Sampling steps (default `8`, or `20` when `turbo=false`).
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
    /// of `20`). Auto-loads the default turbo LoRA at strength 1.0 — no filename
    /// needed. Default is `true`; pass `turbo=false` for full quality.
    #[serde(default)]
    turbo: Option<bool>,
    /// Custom turbo LoRA filename when `turbo=true` (default
    /// `minimax_h3/turbo/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`).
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
    /// Filename prefix for `SaveVideo` (defaults to `"video/{YYYYMMDD_HHMMSS}_{slug}"` derived from the prompt).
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
    /// Reference images for `ref2vid` (0 to 9 entries, mapped in order to
    /// `<Picture 1>`, `<Picture 2>`, ...). Accepts local image paths, ComfyUI
    /// filenames, or session selectors (`"i#N"`, `"attachment"`,
    /// `"attachment:N"`, `"last_generated"`).
    #[serde(default)]
    ref_images: Vec<String>,
    /// Reference videos for `ref2vid` (0 to 3 entries, 2–15s @ 24fps, mapped in
    /// order to `<Video 1>`, `<Video 2>`, ...). Accepts local video paths,
    /// ComfyUI filenames, or session selectors (`"last_video"`, `"video:N"`).
    #[serde(default)]
    ref_videos: Vec<String>,
    /// Standalone reference audio files for `ref2vid` (0 to 3 entries, mapped
    /// to `<Audio j>` after any enabled reference-video soundtracks). Accepts
    /// audio or video paths, ComfyUI filenames, or `"last_video"` / `"video:N"`.
    #[serde(default)]
    ref_audios: Vec<String>,
    /// For `ref2vid`: whether to also wire each reference video's soundtrack
    /// into `ref_video_audios` (assigning `<Audio j>` right before its
    /// `<Video k>`). Default `true` (automatically skipped per-video if
    /// `ffprobe` confirms the local video has no audio stream). Set `false`
    /// when referencing a video visually without referencing its audio.
    #[serde(default)]
    include_video_audio: Option<bool>,
    /// For `ref2vid`: reference image sizing passed to `MiniMaxH3ReferenceToVideo`.
    /// `"match"` (default) scales each image down to the generation's pixel area
    /// (fast); `"max"` uses the 2048px short edge for maximum identity fidelity
    /// (several times slower).
    #[serde(default)]
    ref_image_size: String,
    /// For `motion_chain`: number of clips to generate (default `5`, max `9999`).
    /// Each clip continues from the previous clip's saved motion-context latent.
    #[serde(default)]
    segments: Option<u32>,
    /// For `motion_chain`: frames of the previous clip carried into this one
    /// (default `22`; the node accepts 5/22/39/56). Trimmed off the finished clip.
    #[serde(default)]
    context_length: Option<u32>,
    /// For `motion_chain`: frames of the previous clip's sound carried over
    /// (default `18`, max `240`). `0` adds nothing.
    #[serde(default)]
    audio_context_length: Option<u32>,
    /// For `motion_chain`: how gently the carried sound hands over to the new
    /// sound (default `12`, max `64`). Only works with `geiru_drop=true`.
    #[serde(default)]
    sound_release: Option<u32>,
    /// For `motion_chain`: drop the previous clip's last 17 frames so they are
    /// made again (default `false`). Improves motion across the join; keep it
    /// consistent for every clip of a chain.
    #[serde(default)]
    geiru_drop: Option<bool>,
    /// For `motion_chain`: low-res refine steps per clip (default `4`, max `20`).
    #[serde(default)]
    refine_steps: Option<u32>,
    /// For `motion_chain`: refine start noise percent (default `63.0`, range
    /// 5..=100). Lower only sharpens; higher redraws more.
    #[serde(default)]
    start_noise: Option<f64>,
    /// For `motion_chain`: chain folder under ComfyUI's output folder where
    /// per-clip latents are saved/loaded. Must be a safe relative path without
    /// leading `/`, backslashes, or `..` segments. Defaults to a unique
    /// timestamped subfolder under `h3_context/`.
    #[serde(default)]
    chain_folder: String,
    /// For `motion_chain`: frames after the join that also get full attention
    /// under sparse attention (default `12`, max `120`).
    #[serde(default)]
    dense_after: Option<u32>,
    /// For `motion_chain`: close the chain into a seamless loop by anchoring
    /// clip 1's opening frames (and opening audio when `loop_frames >= 5`)
    /// onto the end of the final clip via `MiniMaxH3AddGuide`, then trimming
    /// that trailing overlap off the final clip's delivered output so
    /// stitching clips 1..N wraps cleanly from the last frame back to frame 0
    /// (default `false`; requires `segments >= 2`). Also accepted via alias
    /// `loop`.
    #[serde(default, alias = "loop")]
    loop_close: Option<bool>,
    /// For `motion_chain` with `loop_close=true`: how many opening frames of
    /// clip 1 to anchor at the end of the final clip and trim off its
    /// delivered tail (default `5`; accepts `1` for a single closing frame, or
    /// `5`, `22`, `39`, `56` on MiniMax H3's `17k + 5` clip grid to carry
    /// motion trajectory and audio smoothly into clip 1).
    #[serde(default)]
    loop_frames: Option<u32>,
    /// For `motion_chain` with `loop_close=true`: run the final closing clip
    /// on the `fl2va` UNET (`MiniMaxH3ImageToVideo` + `MiniMaxH3MotionContext`)
    /// instead of `ref2va` (`MiniMaxH3ReferenceToVideo`) for stricter
    /// end-frame convergence while still loading the previous clip's
    /// motion-context latent (default `false`). Note: when `true`, the closing
    /// clip does not bind `ref_images` (`<Picture i>` tags).
    #[serde(default)]
    loop_use_fl2va: Option<bool>,
    /// Optional custom `fl2va` UNET filename for the closing clip when
    /// `loop_use_fl2va=true` (defaults to
    /// `minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors`).
    #[serde(default)]
    loop_unet_name: String,
    /// For `list_models`: restrict listing to a single ComfyUI model folder
    /// (e.g. `"loras"`, `"diffusion_models"`, `"vae"`, `"text_encoders"`).
    #[serde(default)]
    folder: String,
    /// For `list_models`: case-insensitive substring filter applied to model
    /// filenames within the `video` scope.
    #[serde(default)]
    query: String,
    /// For `list_models`: maximum models shown per folder (default `50`, max `500`).
    #[serde(default)]
    limit: Option<usize>,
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

/// Derive the target frame length from a reference video's probed duration for
/// `ref2vid` when the caller specified neither `length` nor `duration`, at the
/// final output fps.
///
/// Returns `None` (fall back to the default duration) when the duration or
/// output fps is invalid, the duration exceeds `MAX_DURATION_SECS`, or the
/// resulting frame count falls outside `MIN_FRAME_LENGTH..=MAX_FRAME_LENGTH`.
fn derive_ref_video_length(duration: f64, output_fps: f64) -> Option<(u32, f64)> {
    if !output_fps.is_finite() || output_fps <= 0.0 || output_fps > 120.0 {
        return None;
    }
    if !duration.is_finite() || duration <= 0.0 || duration > MAX_DURATION_SECS {
        return None;
    }
    let raw_frames = (duration * output_fps).round() as u64;
    if raw_frames < MIN_FRAME_LENGTH as u64 || raw_frames > MAX_FRAME_LENGTH as u64 {
        return None;
    }
    let snapped = snap_frame_length(raw_frames as u32);
    Some((snapped, snapped as f64 / output_fps))
}

/// Resolve video dimensions snapped to a multiple of 32.
///
/// Precedence:
/// 1. Explicit `width` and/or `height` (validated `>= 64`, snapped to multiple of 32;
///    an omitted side defaults to the corresponding 768p canvas dimension).
/// 2. `aspect_ratio` with the **shorter side fixed at 768px** and the longer side
///    derived from the ratio, capped at `MAX_AUTO_DIM` (2048px) and snapped to a
///    multiple of 32 (e.g. `16:9` → `1376×768`, `2:3` → `768×1152`, `1:1` → `768×768`).
/// 3. Default `1376×768` (~16:9 landscape; or inherited from a session-generated
///    reference video in `ref2vid` when no explicit sizing is passed).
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
        let (w, h) = compute_768p_dims_from_ratio(ratio);
        return Ok((w, h, true));
    }

    Ok((DEFAULT_WIDTH, DEFAULT_HEIGHT, false))
}

/// Compute target video dimensions from an aspect ratio, fixing the shorter
/// side at 768px and snapping both sides to a multiple of 32. Extreme aspect
/// ratios whose longer side would exceed `MAX_AUTO_DIM` (2048px) are scaled
/// down proportionally so both sides stay within `MIN_DIM..=MAX_AUTO_DIM`.
fn compute_768p_dims_from_ratio(ratio: f64) -> (u32, u32) {
    if !ratio.is_finite() || ratio <= 0.0 {
        return (DEFAULT_WIDTH, DEFAULT_HEIGHT);
    }
    if ratio >= 1.0 {
        // Landscape or square: height is the shorter side unless width hits MAX_AUTO_DIM.
        let raw_w = DEFAULT_HEIGHT as f64 * ratio;
        if raw_w > MAX_AUTO_DIM as f64 {
            let w = MAX_AUTO_DIM;
            let h = snap_dim(w as f64 / ratio, DIM_MULTIPLE).clamp(MIN_DIM, MAX_AUTO_DIM);
            (w, h)
        } else {
            let h = DEFAULT_HEIGHT; // 768
            let w = snap_dim(raw_w, DIM_MULTIPLE).clamp(MIN_DIM, MAX_AUTO_DIM);
            (w, h)
        }
    } else {
        // Portrait: width is the shorter side unless height hits MAX_AUTO_DIM.
        let raw_h = DEFAULT_HEIGHT as f64 / ratio;
        if raw_h > MAX_AUTO_DIM as f64 {
            let h = MAX_AUTO_DIM;
            let w = snap_dim(h as f64 * ratio, DIM_MULTIPLE).clamp(MIN_DIM, MAX_AUTO_DIM);
            (w, h)
        } else {
            let w = DEFAULT_HEIGHT; // 768
            let h = snap_dim(raw_h, DIM_MULTIPLE).clamp(MIN_DIM, MAX_AUTO_DIM);
            (w, h)
        }
    }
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
    /// Whether `first_frame` needs `ImageScale` (`lanczos`, `center`) to match
    /// `width`×`height`. `false` only when probed dimensions already match.
    first_frame_needs_resize: bool,
    /// Whether `last_frame` needs `ImageScale` (`lanczos`, `center`) to match
    /// `width`×`height`. `false` only when probed dimensions already match.
    last_frame_needs_resize: bool,
    /// User-facing crop notes emitted when a keyframe's aspect ratio differs
    /// meaningfully from the predetermined `width`×`height` video canvas.
    crop_notes: Vec<String>,
    /// `true` when the caller explicitly requested `width`/`height`/`aspect_ratio`
    /// (prevents `ref2vid` reference-video inheritance from overriding explicit dimensions).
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
    let has_motion_chain_prompts = matches!(args.action, VideoGenAction::MotionChain)
        && args.prompts.as_ref().is_some_and(|p| !p.is_empty());
    if args.prompt.trim().is_empty() && !has_motion_chain_prompts {
        bail!(
            "A non-empty `prompt` is required for video_gen (motion_chain may pass non-empty `prompts` instead)."
        );
    }

    let fps = args.fps.unwrap_or(DEFAULT_FPS);
    if !fps.is_finite() || fps <= 0.0 || fps > 120.0 {
        bail!("Invalid `fps`: {fps}. Expected a finite number in (0, 120].");
    }

    let (width, height, use_custom_size) =
        resolve_video_dimensions(args.width, args.height, &args.aspect_ratio)?;
    let (length, effective_duration) = resolve_frame_length(args.length, args.duration, fps)?;

    let turbo = args.turbo.unwrap_or(true);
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
        first_frame_needs_resize: true,
        last_frame_needs_resize: true,
        crop_notes: Vec::new(),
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
        filename_prefix: resolve_filename_prefix(
            &args.filename_prefix,
            Some(DEFAULT_FILENAME_SUBDIR),
            if !args.prompt.trim().is_empty() {
                &args.prompt
            } else if matches!(args.action, VideoGenAction::MotionChain) {
                args.prompts
                    .as_ref()
                    .and_then(|p| p.first())
                    .map(String::as_str)
                    .unwrap_or("")
            } else {
                ""
            },
            DEFAULT_FILENAME_FALLBACK,
        ),
    })
}

// ── ComfyUI MiniMax H3 node graph ────────────────────────────────────────────

/// Build a MiniMax H3 video+audio ComfyUI node graph.
///
/// Covers both `t2va` (no `first_frame` / `last_frame`) and `fl2va` (with
/// `first_frame` and/or `last_frame`):
/// - `UNETLoader`, `CLIPLoader` (`type="minimax"`), video `VAELoader`, audio `VAELoader`
/// - Optional turbo `LoraLoaderModelOnly` + any user `LoraLoaderModelOnly` chain
/// - For `fl2va`:
///   - Output dimensions are always the predetermined `(width, height)`.
///   - Connected keyframes are scaled via `ImageScale` (`lanczos`, `center`)
///     to `(width, height)` without skewing, or wired directly when probed
///     dimensions already match `(width, height)` for zero resampling loss.
/// - `MiniMaxH3ImageToVideo` → `[0]=positive`, `[1]=LATENT`
/// - `RandomNoise`, `BasicGuider`, `KSamplerSelect`, `BasicScheduler` → `SamplerCustomAdvanced`
/// - `VAEDecode` (video frames) + `VAEDecodeAudio` (stereo audio) → `CreateVideo` → `SaveVideo`
fn build_minimax_h3_graph(p: &ResolvedVideo) -> Value {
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

    let width_val = json!(p.width);
    let height_val = json!(p.height);

    let mut prepare_frame = |load_id: &str, needs_resize: bool| {
        if needs_resize {
            insert_lanczos_center_scale(
                &mut graph,
                &mut new_id,
                json!([load_id, 0]),
                p.width,
                p.height,
            )
        } else {
            load_id.to_string()
        }
    };

    let resized_first_id = load_first_id
        .as_deref()
        .map(|id| prepare_frame(id, p.first_frame_needs_resize));
    let resized_last_id = load_last_id
        .as_deref()
        .map(|id| prepare_frame(id, p.last_frame_needs_resize));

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
        save_video_id,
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

    Value::Object(graph)
}

// ── Reference-video inheritance & output recording helpers ───────────────────

/// Apply a previous clip's exact dimensions and fps when continuing from a
/// session-generated clip in `ref2vid` and the caller did not specify explicit
/// `width`/`height`, `aspect_ratio`, or `fps`.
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

/// Deterministically choose the generated video to register from `videos`:
///
/// 1. Only considers items with a downloaded `local_path` and `typ != "input"`.
/// 2. Prefers items emitted by the workflow's `SaveVideo` node (`save_node_id`).
/// 3. Otherwise excludes any item whose path matches an input `ref_videos` path,
///    preferring `typ == "output"` over `"temp"` previews.
/// 4. Never falls back to `typ == "input"` items.
fn select_primary_video<'a>(
    videos: &'a [SavedMedia],
    save_node_id: Option<&str>,
    excluded_paths: &[PathBuf],
) -> Option<&'a SavedMedia> {
    let candidates: Vec<&'a SavedMedia> = videos
        .iter()
        .filter(|v| v.local_path.is_some() && !v.typ.eq_ignore_ascii_case("input"))
        .collect();
    if candidates.is_empty() {
        return None;
    }

    if let Some(target_id) = save_node_id
        && let Some(matched) = candidates.iter().rev().find(|v| v.node_id == target_id)
    {
        return Some(*matched);
    }

    let excluded_canon: Vec<PathBuf> = excluded_paths
        .iter()
        .map(|p| crate::external_files::canonicalize_or_keep(p))
        .collect();
    let is_excluded = |v: &SavedMedia| -> bool {
        let Some(path) = v.local_path.as_deref() else {
            return false;
        };
        let canon = crate::external_files::canonicalize_or_keep(path);
        excluded_paths.iter().any(|ex| ex == path) || excluded_canon.contains(&canon)
    };

    candidates
        .iter()
        .rev()
        .find(|v| v.typ.eq_ignore_ascii_case("output") && !is_excluded(v))
        .or_else(|| candidates.iter().rev().find(|v| !is_excluded(v)))
        .or_else(|| {
            candidates
                .iter()
                .rev()
                .find(|v| v.typ.eq_ignore_ascii_case("output"))
        })
        .or_else(|| candidates.last())
        .copied()
}

/// Record the latest generated video in session state so subsequent `video_ops`
/// or `video_gen ref2vid` calls can reference `"last_video"` / `"v#N"`.
fn record_video_outputs(
    session_id: Option<&str>,
    params: &ResolvedVideo,
    parent_video: Option<&Path>,
    save_node_id: Option<&str>,
    excluded_paths: &[PathBuf],
    videos: &[SavedMedia],
) {
    let Some(primary_video) = select_primary_video(videos, save_node_id, excluded_paths) else {
        return;
    };
    let Some(video_path) = primary_video.local_path.clone() else {
        return;
    };
    let meta = primary_video.metadata.as_ref();

    let (width, height) = match (meta.and_then(|m| m.width), meta.and_then(|m| m.height)) {
        (Some(w), Some(h)) => (Some(w), Some(h)),
        _ => (Some(params.width), Some(params.height)),
    };
    let fps = meta.and_then(|m| m.fps).or(Some(params.fps));

    let _ = crate::video_registry::register_generated_video(
        session_id,
        video_path,
        parent_video,
        crate::video_registry::VideoMetadata {
            width,
            height,
            fps,
            duration: Some(params.effective_duration),
            frame_count: Some(u64::from(params.length)),
            has_audio: Some(true),
            is_vfr: false,
        },
    );
}

// ── Actions: txt2vid / img2vid / ref2vid / list_models ───────────────────────

async fn run_txt2vid(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_video_params(args)?;
    let graph = build_minimax_h3_graph(&params);
    let save_video_node_id = find_node_id_by_class(&graph, "SaveVideo");
    let save_video_node_id_cb = save_video_node_id.clone();

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let label = format_prompt_label_str("txt2vid", &params.prompt);
    let queued_summary = format_video_queued(&params);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();

    submit_with_bg_support(
        client,
        base,
        graph,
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
            output_node_id: save_video_node_id,
            media_noun: "video",
            record_last_image: false,
            parent_image_id: None,
        },
        move |base, saved| {
            record_video_outputs(
                session_id.as_deref(),
                &params,
                None,
                save_video_node_id_cb.as_deref(),
                &[],
                saved,
            );
            format_video_result(base, &params, saved)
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

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    // Probe keyframe dimensions purely to bypass `ImageScale` on exact matches
    // (zero resampling loss) and notify the user when center-cropping is needed.
    if let Some(src) = &first_source {
        let dims = probe_input_image_dims(&client, &base, src).await;
        let plan = compute_resize_plan(
            dims,
            (params.width, params.height),
            "first_frame",
            AspectMismatchMode::CenterCrop,
        );
        params.first_frame_needs_resize = plan.needs_resize;
        if let Some(note) = plan.crop_note {
            params.crop_notes.push(note);
        }
    }
    if let Some(src) = &last_source {
        let dims = probe_input_image_dims(&client, &base, src).await;
        let plan = compute_resize_plan(
            dims,
            (params.width, params.height),
            "last_frame",
            AspectMismatchMode::CenterCrop,
        );
        params.last_frame_needs_resize = plan.needs_resize;
        if let Some(note) = plan.crop_note {
            params.crop_notes.push(note);
        }
    }

    if let Some(src) = first_source {
        params.first_frame = Some(upload_source(&client, &base, src, timeouts.request_secs).await?);
    }
    if let Some(src) = last_source {
        params.last_frame = Some(upload_source(&client, &base, src, timeouts.request_secs).await?);
    }

    let graph = build_minimax_h3_graph(&params);
    let save_video_node_id = find_node_id_by_class(&graph, "SaveVideo");
    let save_video_node_id_cb = save_video_node_id.clone();
    let label = format_prompt_label_str("img2vid", &params.prompt);
    let queued_summary = format_video_queued(&params);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();

    submit_with_bg_support(
        client,
        base,
        graph,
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
            output_node_id: save_video_node_id,
            media_noun: "video",
            record_last_image: false,
            parent_image_id: None,
        },
        move |base, saved| {
            record_video_outputs(
                session_id.as_deref(),
                &params,
                None,
                save_video_node_id_cb.as_deref(),
                &[],
                saved,
            );
            format_video_result(base, &params, saved)
        },
    )
    .await
}

// ── Full-Reference mode (`ref2vid` / `MiniMaxH3ReferenceToVideo`) ────────────

#[derive(Debug, Clone)]
struct RefVideoSlot {
    /// Server-side filename in ComfyUI's `input/` directory for `LoadVideo`.
    server_filename: String,
    /// Whether to connect `GetVideoComponents[1]` (`audio`) into
    /// `ref_video_audios.ref_video_audio_{i}`.
    include_audio: bool,
}

#[derive(Debug)]
struct ResolvedRefVideo {
    base: ResolvedVideo,
    ref_image_size: String,
    /// Server-side filenames for `LoadImage` (`<Picture 1..=N>`).
    ref_images: Vec<String>,
    /// Server-side filenames + audio toggle for `LoadVideo` (`<Video 1..=K>`).
    ref_videos: Vec<RefVideoSlot>,
    /// Server-side filenames for `LoadAudio` (standalone `<Audio ...>`).
    ref_audios: Vec<String>,
}

fn resolve_ref_image_size(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("match") {
        return Ok(DEFAULT_REF_IMAGE_SIZE.to_string());
    }
    if trimmed.eq_ignore_ascii_case("max") {
        return Ok("max".to_string());
    }
    bail!("Invalid `ref_image_size`: '{trimmed}'. Expected \"match\" or \"max\".");
}

/// Pick the best `ref2va` UNET filename from a ComfyUI `/object_info/UNETLoader`
/// model list, honoring `[comfyui.model_prefixes].video` when configured.
fn pick_ref2va_unet(unets: &[String], prefixes: &[String]) -> Option<String> {
    let matches_prefix =
        |name: &str| prefixes.is_empty() || prefixes.iter().any(|p| name.starts_with(p.as_str()));
    let is_ref2va = |name: &str| {
        let lower = name.to_ascii_lowercase();
        lower.contains("ref2va") || lower.contains("ref2v")
    };

    if let Some(m) = unets
        .iter()
        .find(|u| matches_prefix(u) && is_ref2va(u) && u.to_ascii_lowercase().contains("minimax"))
    {
        return Some(m.clone());
    }
    if let Some(m) = unets.iter().find(|u| matches_prefix(u) && is_ref2va(u)) {
        return Some(m.clone());
    }
    unets.iter().find(|u| is_ref2va(u)).cloned()
}

fn extract_unet_names_from_object_info(info: &Value) -> Vec<String> {
    info.get("UNETLoader")
        .and_then(|n| n.get("input"))
        .and_then(|i| i.get("required"))
        .and_then(|r| r.get("unet_name"))
        .and_then(|spec| spec.get(0))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Resolve the UNET for `ref2vid`:
/// 1. Explicit per-call `args.unet_name`
/// 2. Configured `[comfyui] ref_unet_name`
/// 3. Auto-discovered `*ref2va*` UNET from live `/object_info/UNETLoader`
async fn resolve_ref_unet(
    args: &VideoGenArgs,
    client: &reqwest::Client,
    base: &Url,
    timeouts: ComfyTimeouts,
    ctx: &ToolContext,
) -> Result<String> {
    let explicit = args.unet_name.trim();
    if !explicit.is_empty() {
        return Ok(explicit.to_string());
    }
    let configured = ctx.config.comfyui.ref_unet_name.trim();
    if !configured.is_empty() {
        return Ok(configured.to_string());
    }

    let url = api_url(base, "object_info/UNETLoader")?;
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(timeouts.request_secs))
        .send()
        .await
        .with_context(
            || "Failed to GET ComfyUI /object_info/UNETLoader for ref2va auto-discovery",
        )?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .with_context(|| "Failed to read ComfyUI /object_info/UNETLoader body")?;
    if !status.is_success() {
        bail!("ComfyUI /object_info/UNETLoader returned HTTP {status}: {text}");
    }
    let info: Value = serde_json::from_str(&text)
        .with_context(|| "Invalid JSON from ComfyUI /object_info/UNETLoader")?;
    let unets = extract_unet_names_from_object_info(&info);

    let video_prefixes = ctx.config.comfyui.model_prefixes.resolved_video();
    if let Some(found) = pick_ref2va_unet(&unets, &video_prefixes) {
        return Ok(found);
    }

    let preview = if unets.is_empty() {
        "(none reported)".to_string()
    } else {
        unets.join(", ")
    };
    bail!(
        "No MiniMax H3 `ref2va` UNET was found on ComfyUI (available UNETs: {preview}). Pass `unet_name=...` or configure `ref_unet_name` under `[comfyui]` in config.toml."
    );
}

/// Build a MiniMax H3 Full-Reference (`ref2va`) ComfyUI node graph using
/// `MiniMaxH3ReferenceToVideo` with verified `COMFY_AUTOGROW_V3` dotted keys
/// (`ref_images.ref_image_0`, `ref_videos.ref_video_0`,
/// `ref_video_audios.ref_video_audio_0`, `ref_audios.ref_audio_0`).
fn build_minimax_h3_ref_graph(p: &ResolvedRefVideo) -> Value {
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
            "inputs": { "unet_name": p.base.unet_name, "weight_dtype": "default" }
        }),
    );
    let clip_id = new_id();
    graph.insert(
        clip_id.clone(),
        json!({
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": p.base.clip_name, "type": p.base.clip_type, "device": "default" }
        }),
    );
    let video_vae_id = new_id();
    graph.insert(
        video_vae_id.clone(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.base.video_vae_name }
        }),
    );
    let audio_vae_id = new_id();
    graph.insert(
        audio_vae_id.clone(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": p.base.audio_vae_name }
        }),
    );

    // Optional turbo LoRA + user LoRA chain.
    let mut lora_pairs: Vec<(String, f64)> = Vec::new();
    if p.base.turbo {
        lora_pairs.push((p.base.turbo_lora_name.clone(), p.base.turbo_strength));
    }
    for lora in &p.base.loras {
        lora_pairs.push((lora.name.clone(), lora.strength));
    }
    let model_out = chain_loras(&mut graph, &mut new_id, json!([unet_id, 0]), &lora_pairs);

    let prompt_text = append_lora_triggers(&p.base.prompt, &p.base.loras);

    // MiniMaxH3ReferenceToVideo conditioning + latent preparation.
    let mut h3_inputs = serde_json::Map::new();
    h3_inputs.insert("clip".to_string(), json!([clip_id, 0]));
    h3_inputs.insert("vae".to_string(), json!([video_vae_id, 0]));
    h3_inputs.insert("audio_vae".to_string(), json!([audio_vae_id, 0]));
    h3_inputs.insert("prompt".to_string(), json!(prompt_text));
    h3_inputs.insert("width".to_string(), json!(p.base.width));
    h3_inputs.insert("height".to_string(), json!(p.base.height));
    h3_inputs.insert("length".to_string(), json!(p.base.length));
    h3_inputs.insert("ref_image_size".to_string(), json!(p.ref_image_size));

    for (i, fname) in p.ref_images.iter().enumerate() {
        let load_id = new_id();
        graph.insert(
            load_id.clone(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": fname }
            }),
        );
        h3_inputs.insert(format!("ref_images.ref_image_{i}"), json!([load_id, 0]));
    }

    for (i, slot) in p.ref_videos.iter().enumerate() {
        let load_vid_id = new_id();
        graph.insert(
            load_vid_id.clone(),
            json!({
                "class_type": "LoadVideo",
                "inputs": { "file": slot.server_filename }
            }),
        );
        let comp_id = new_id();
        graph.insert(
            comp_id.clone(),
            json!({
                "class_type": "GetVideoComponents",
                "inputs": { "video": [load_vid_id, 0] }
            }),
        );
        h3_inputs.insert(format!("ref_videos.ref_video_{i}"), json!([comp_id, 0]));
        if slot.include_audio {
            h3_inputs.insert(
                format!("ref_video_audios.ref_video_audio_{i}"),
                json!([comp_id, 1]),
            );
        }
    }

    for (i, fname) in p.ref_audios.iter().enumerate() {
        let load_aud_id = new_id();
        graph.insert(
            load_aud_id.clone(),
            json!({
                "class_type": "LoadAudio",
                "inputs": { "audio": fname }
            }),
        );
        h3_inputs.insert(format!("ref_audios.ref_audio_{i}"), json!([load_aud_id, 0]));
    }

    let h3_id = new_id();
    graph.insert(
        h3_id.clone(),
        json!({
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": h3_inputs
        }),
    );

    // Sampling pipeline.
    let noise_id = new_id();
    graph.insert(
        noise_id.clone(),
        json!({
            "class_type": "RandomNoise",
            "inputs": { "noise_seed": p.base.seed }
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
            "inputs": { "sampler_name": p.base.sampler_name }
        }),
    );
    let scheduler_id = new_id();
    graph.insert(
        scheduler_id.clone(),
        json!({
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_out,
                "scheduler": p.base.scheduler,
                "steps": p.base.steps,
                "denoise": p.base.denoise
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
                "fps": p.base.fps,
                "bit_depth": 8,
                "chroma_subsampling": "auto",
                "codec": "none",
                "color_space": "sRGB"
            }
        }),
    );
    let save_video_id = new_id();
    graph.insert(
        save_video_id,
        json!({
            "class_type": "SaveVideo",
            "inputs": {
                "video": [create_video_id, 0],
                "filename_prefix": p.base.filename_prefix,
                "format": "auto",
                "codec": "auto",
                "format.codec": "auto"
            }
        }),
    );

    Value::Object(graph)
}

/// Format the exact `<Picture i>`, `<Video k>`, `<Audio j>` reference bindings
/// matching `MiniMaxH3ReferenceToVideo`'s internal ordinal assignment (images,
/// then videos with enabled soundtracks taking the first `<Audio>` ordinals,
/// then standalone audios).
fn format_ref_bindings(out: &mut String, p: &ResolvedRefVideo) {
    let _ = writeln!(out, "  references (ref_image_size={}):", p.ref_image_size);
    for (i, img) in p.ref_images.iter().enumerate() {
        let _ = writeln!(out, "    <Picture {}>: {img}", i + 1);
    }
    let mut next_audio_idx = 1usize;
    for (i, vid) in p.ref_videos.iter().enumerate() {
        if vid.include_audio {
            let _ = writeln!(
                out,
                "    <Video {}>: {} (soundtrack -> <Audio {}>)",
                i + 1,
                vid.server_filename,
                next_audio_idx
            );
            next_audio_idx += 1;
        } else {
            let _ = writeln!(
                out,
                "    <Video {}>: {} (video only)",
                i + 1,
                vid.server_filename
            );
        }
    }
    for aud in &p.ref_audios {
        let _ = writeln!(out, "    <Audio {}>: {aud}", next_audio_idx);
        next_audio_idx += 1;
    }
}

fn format_ref_video_queued(p: &ResolvedRefVideo) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "  unet: {}", p.base.unet_name);
    format_ref_bindings(&mut out, p);
    let _ = writeln!(
        out,
        "  size: {}x{}  duration: {:.2}s ({} frames @ {}fps)  seed: {}",
        p.base.width,
        p.base.height,
        p.base.effective_duration,
        p.base.length,
        p.base.fps,
        p.base.seed
    );
    let _ = writeln!(
        out,
        "  sampling: steps={} sampler={} scheduler={} denoise={} turbo={}",
        p.base.steps, p.base.sampler_name, p.base.scheduler, p.base.denoise, p.base.turbo
    );
    let _ = writeln!(out, "  prompt: {}", p.base.prompt);
    out.trim_end().to_string()
}

fn format_ref_video_result(base: &Url, p: &ResolvedRefVideo, videos: &[SavedMedia]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Generated {} video(s) via MiniMax H3 (ref2vid / ref2va).",
        videos.len()
    );
    format_ref_bindings(&mut out, p);
    let _ = writeln!(out, "  unet: {}", p.base.unet_name);
    let _ = writeln!(out, "  clip: {}", p.base.clip_name);
    let _ = writeln!(out, "  video_vae: {}", p.base.video_vae_name);
    let _ = writeln!(out, "  audio_vae: {}", p.base.audio_vae_name);
    if p.base.turbo {
        let _ = writeln!(
            out,
            "  turbo_lora: {} (strength={})",
            p.base.turbo_lora_name, p.base.turbo_strength
        );
    }
    if !p.base.loras.is_empty() {
        let _ = writeln!(out, "  loras ({}):", p.base.loras.len());
        for lora in &p.base.loras {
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
        "  size: {}x{}  duration: {:.2}s ({} frames @ {}fps)  seed: {}",
        p.base.width,
        p.base.height,
        p.base.effective_duration,
        p.base.length,
        p.base.fps,
        p.base.seed
    );
    let _ = writeln!(
        out,
        "  sampling: steps={} sampler={} scheduler={} denoise={} turbo={}",
        p.base.steps, p.base.sampler_name, p.base.scheduler, p.base.denoise, p.base.turbo
    );
    let _ = writeln!(out, "  prompt: {}", p.base.prompt);
    let _ = writeln!(out, "  filename_prefix: {}", p.base.filename_prefix);
    out.push('\n');
    format_saved_media(&mut out, base, videos, "video", true);
    out.trim_end().to_string()
}

async fn run_ref2vid(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let mut base_params = resolve_video_params(args)?;
    let ref_image_size = resolve_ref_image_size(&args.ref_image_size)?;

    if args.ref_images.len() > MAX_REF_IMAGES {
        bail!(
            "Too many `ref_images` ({}; maximum is {MAX_REF_IMAGES}).",
            args.ref_images.len()
        );
    }
    if args.ref_videos.len() > MAX_REF_VIDEOS {
        bail!(
            "Too many `ref_videos` ({}; maximum is {MAX_REF_VIDEOS}).",
            args.ref_videos.len()
        );
    }
    if args.ref_audios.len() > MAX_REF_AUDIOS {
        bail!(
            "Too many `ref_audios` ({}; maximum is {MAX_REF_AUDIOS}).",
            args.ref_audios.len()
        );
    }
    if args.ref_images.is_empty() && args.ref_videos.is_empty() && args.ref_audios.is_empty() {
        bail!(
            "`ref2vid` requires at least one reference in `ref_images`, `ref_videos`, or `ref_audios` (use `txt2vid` for text-only generation)."
        );
    }

    // Resolve all local references before connecting to ComfyUI so invalid
    // paths or missing session selectors fail fast.
    let mut image_sources = Vec::with_capacity(args.ref_images.len());
    for raw in &args.ref_images {
        image_sources.push(resolve_input_image(raw, ctx).await?);
    }
    let mut video_sources = Vec::with_capacity(args.ref_videos.len());
    for raw in &args.ref_videos {
        video_sources.push(resolve_input_video_or_server(raw, ctx)?);
    }
    let mut audio_sources = Vec::with_capacity(args.ref_audios.len());
    for raw in &args.ref_audios {
        audio_sources.push(resolve_input_audio_or_server(raw, ctx)?);
    }

    let want_video_audio = args.include_video_audio.unwrap_or(true);
    let mut video_probes: Vec<Option<VideoProbeInfo>> = Vec::with_capacity(video_sources.len());
    for src in &video_sources {
        let probe = match src {
            InputImageSource::LocalUpload(path) => {
                probe_video(path, 15, "video_gen", "ref2vid").await.ok()
            }
            InputImageSource::ServerFilename(_) => None,
        };
        video_probes.push(probe);
    }

    // Inherit dimensions & fps from the first reference video when the caller
    // did not specify explicit `width`/`height`/`aspect_ratio`/`fps`.
    let ref_video_paths: Vec<PathBuf> = video_sources
        .iter()
        .filter_map(|src| match src {
            InputImageSource::LocalUpload(p) => Some(p.clone()),
            InputImageSource::ServerFilename(_) => None,
        })
        .collect();
    let first_ref_video_path = match video_sources.first() {
        Some(InputImageSource::LocalUpload(p)) => Some(p.clone()),
        _ => None,
    };
    if let Some(InputImageSource::LocalUpload(first_vid_path)) = video_sources.first() {
        let recorded = ctx
            .session_id
            .as_deref()
            .and_then(|sid| last_generated_video_entry_for_path(sid, first_vid_path));
        let probed = video_probes.first().and_then(Option::as_ref);
        let prev_fps = recorded
            .as_ref()
            .and_then(|r| r.fps)
            .or_else(|| probed.and_then(|p| p.fps));

        // Preserve exact ×32 dimensions when continuing a session-recorded clip
        // (keeping `stitch` seamless). External/unrecorded reference videos
        // never dictate output dimensions (only fps is inherited if omitted).
        let (width, height) = recorded
            .as_ref()
            .and_then(|r| r.width.zip(r.height))
            .unzip();
        let prev = LastGeneratedVideo {
            width,
            height,
            fps: prev_fps,
        };
        inherit_last_video_settings(args, &mut base_params, &prev)?;
    }

    // When the caller specified neither `length` nor `duration`, derive the
    // target length from the first local reference video's own duration
    // (instead of the 5.0s default). Applied after fps inheritance so the
    // frame count matches the final fps.
    if args.length.is_none()
        && args.duration.is_none()
        && let Some(probe) = video_probes.first().and_then(Option::as_ref)
        && let Some(duration) = probe.duration
        && let Some((length, effective_duration)) =
            derive_ref_video_length(duration, base_params.fps)
    {
        base_params.length = length;
        base_params.effective_duration = effective_duration;
    }
    // `MiniMaxH3ReferenceToVideo` always uses explicit integer dimensions.
    base_params.use_custom_size = true;

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    // Resolve `ref2va` UNET (explicit arg → `[comfyui] ref_unet_name` → auto-discovery).
    base_params.unet_name = resolve_ref_unet(args, &client, &base, timeouts, ctx).await?;

    let mut uploaded_images = Vec::with_capacity(image_sources.len());
    for src in image_sources {
        uploaded_images.push(upload_source(&client, &base, src, timeouts.request_secs).await?);
    }

    let mut uploaded_videos = Vec::with_capacity(video_sources.len());
    for (src, probe) in video_sources.into_iter().zip(video_probes) {
        // Skip wiring `ref_video_audio` if ffprobe confirmed the local video
        // has no audio stream so `<Audio j>` numbering stays accurate.
        let include_audio = want_video_audio && probe.as_ref().is_none_or(|p| p.has_audio);
        let server_filename = upload_source(&client, &base, src, timeouts.download_secs).await?;
        uploaded_videos.push(RefVideoSlot {
            server_filename,
            include_audio,
        });
    }

    let mut uploaded_audios = Vec::with_capacity(audio_sources.len());
    for src in audio_sources {
        uploaded_audios.push(upload_source(&client, &base, src, timeouts.download_secs).await?);
    }

    let resolved = ResolvedRefVideo {
        base: base_params,
        ref_image_size,
        ref_images: uploaded_images,
        ref_videos: uploaded_videos,
        ref_audios: uploaded_audios,
    };

    let graph = build_minimax_h3_ref_graph(&resolved);
    let save_video_node_id = find_node_id_by_class(&graph, "SaveVideo");
    let save_video_node_id_cb = save_video_node_id.clone();
    let label = format_prompt_label_str("ref2vid", &resolved.base.prompt);
    let queued_summary = format_ref_video_queued(&resolved);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();

    submit_with_bg_support(
        client,
        base,
        graph,
        timeouts,
        args.wait,
        ctx,
        SubmitSpec {
            tool_name: "video_gen:ref2vid",
            label,
            queued_header: "MiniMax H3 full-reference video generation",
            queued_summary,
            completion_notice: "The generated video path will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: VIDEO_OUTPUT_KEYS,
            output_node_id: save_video_node_id,
            media_noun: "video",
            record_last_image: false,
            parent_image_id: None,
        },
        move |base, saved| {
            record_video_outputs(
                session_id.as_deref(),
                &resolved.base,
                first_ref_video_path.as_deref(),
                save_video_node_id_cb.as_deref(),
                &ref_video_paths,
                saved,
            );
            format_ref_video_result(base, &resolved, saved)
        },
    )
    .await
}

// ── Motion chain (multi-clip ref2va with motion context) ─────────────────────

/// Server-side reference to clip 1's video uploaded for anchoring the closing
/// segment of a `loop_close=true` motion chain.
struct LoopCloseTarget {
    /// Server-side filename in ComfyUI's input folder (`LoadVideo`).
    server_filename: String,
    /// Whether clip 1's video has an audio stream to anchor alongside video
    /// frames when `loop_frames >= 5`.
    has_audio: bool,
}

/// Resolved parameters for a `motion_chain` run: a ref2va base plus the
/// motion-context chaining settings.
struct ResolvedMotionChain {
    base: ResolvedVideo,
    /// One prompt per segment (index = clip_index).
    prompts: Vec<String>,
    /// Extra LoRA stacks per segment (index = clip_index), stacked after
    /// `base.loras`.
    segment_loras: Vec<Vec<ResolvedLora>>,
    /// Server-side filenames for `LoadImage` (`<Picture 1..=N>`).
    ref_images: Vec<String>,
    ref_image_size: String,
    segments: u32,
    context_length: u32,
    audio_context_length: u32,
    sound_release: u32,
    geiru_drop: bool,
    refine_steps: u32,
    start_noise: f64,
    chain_folder: String,
    dense_after: u32,
    loop_close: bool,
    loop_frames: u32,
    loop_use_fl2va: bool,
    loop_fl2va_unet_name: String,
    /// Populated once clip 1 finishes and is uploaded to ComfyUI's input
    /// folder; consumed when building the final clip (`clip_index + 1 == segments`).
    loop_target: Option<LoopCloseTarget>,
}

fn resolve_chain_folder(raw: &str, primary_prompt: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(build_default_filename_prefix(
            Some("h3_context"),
            primary_prompt,
            DEFAULT_FILENAME_FALLBACK,
        ));
    }
    if trimmed.starts_with('/') || trimmed.contains('\\') || trimmed.contains('\0') {
        bail!(
            "Invalid `chain_folder`: '{trimmed}'. Expected a relative path under ComfyUI's output folder without leading `/`, backslashes, or `..` segments."
        );
    }
    let without_trailing = trimmed.trim_end_matches('/');
    if without_trailing.is_empty() {
        bail!("Invalid `chain_folder`: '{trimmed}'. Expected a non-empty relative path.");
    }
    let mut parts = Vec::new();
    for part in without_trailing.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            bail!(
                "Invalid `chain_folder`: '{trimmed}'. Path must not contain empty, `.`, or `..` segments."
            );
        }
        if part.chars().any(char::is_control) {
            bail!("Invalid `chain_folder`: '{trimmed}'. Path must not contain control characters.");
        }
        parts.push(part);
    }
    Ok(parts.join("/"))
}

fn resolve_segment_loras(args: &VideoGenArgs, segments: u32) -> Result<Vec<Vec<ResolvedLora>>> {
    match args.segment_loras.as_ref() {
        Some(lists) => {
            if lists.len() != segments as usize {
                bail!(
                    "`segment_loras` must have exactly one entry per segment (got {}, expected {}).",
                    lists.len(),
                    segments
                );
            }
            Ok(lists
                .iter()
                .map(|list| resolve_lora_specs(list, DEFAULT_LORA_STRENGTH))
                .collect())
        }
        None => Ok(vec![Vec::new(); segments as usize]),
    }
}

fn resolve_motion_chain_params(args: &VideoGenArgs) -> Result<ResolvedMotionChain> {
    let base = resolve_video_params(args)?;

    let segments = args.segments.unwrap_or(5);
    if segments == 0 || segments > 9999 {
        bail!("Invalid `segments`: {segments}. Expected 1..=9999.");
    }
    let context_length = args.context_length.unwrap_or(22);
    if !matches!(context_length, 5 | 22 | 39 | 56) {
        bail!(
            "Invalid `context_length`: {context_length}. The node accepts only 5, 22, 39, or 56."
        );
    }
    let audio_context_length = args.audio_context_length.unwrap_or(18);
    if audio_context_length > 240 {
        bail!("Invalid `audio_context_length`: {audio_context_length}. Expected at most 240.");
    }
    let sound_release = args.sound_release.unwrap_or(12);
    if sound_release > 64 {
        bail!("Invalid `sound_release`: {sound_release}. Expected at most 64.");
    }
    let refine_steps = args.refine_steps.unwrap_or(4);
    if refine_steps == 0 || refine_steps > 20 {
        bail!("Invalid `refine_steps`: {refine_steps}. Expected 1..=20.");
    }
    let start_noise = args.start_noise.unwrap_or(63.0);
    if !(5.0..=100.0).contains(&start_noise) {
        bail!("Invalid `start_noise`: {start_noise}. Expected 5..=100.");
    }
    let dense_after = args.dense_after.unwrap_or(12);
    if dense_after > 120 {
        bail!("Invalid `dense_after`: {dense_after}. Expected at most 120.");
    }
    let geiru_drop = args.geiru_drop.unwrap_or(false);
    let loop_close = args.loop_close.unwrap_or(false);
    let loop_frames = args.loop_frames.unwrap_or(DEFAULT_LOOP_FRAMES);
    if (loop_close || args.loop_frames.is_some()) && !matches!(loop_frames, 1 | 5 | 22 | 39 | 56) {
        bail!(
            "Invalid `loop_frames`: {loop_frames}. Expected 1 (single frame) or 5, 22, 39, 56 (MiniMax H3 `17k + 5` clip length)."
        );
    }
    if loop_close {
        if segments < 2 {
            bail!("`loop_close=true` requires at least 2 `segments` (got {segments}).");
        }
        let geiru_extra = if geiru_drop { 17 } else { 0 };
        let clip1_delivered = base.length.saturating_sub(geiru_extra);
        if clip1_delivered < loop_frames {
            bail!(
                "Clip 1 delivers only {clip1_delivered} frames (length={}, geiru_drop={geiru_drop}), which is shorter than `loop_frames` ({loop_frames}). Increase `length`/`duration` or reduce `loop_frames`.",
                base.length
            );
        }
        let min_needed = context_length + geiru_extra + loop_frames;
        if base.length <= min_needed {
            bail!(
                "Clip `length` ({}) must be greater than `context_length` ({context_length}) + `loop_frames` ({loop_frames}){} so the closing clip has room between the held head and anchored tail.",
                base.length,
                if geiru_drop { " + 17 (geiru_drop)" } else { "" }
            );
        }
    }
    let loop_use_fl2va = args.loop_use_fl2va.unwrap_or(false);
    let loop_fl2va_unet_name = str_or_default(&args.loop_unet_name, DEFAULT_UNET);
    let prompts: Vec<String> = match args.prompts.as_ref() {
        Some(list) => {
            if list.len() != segments as usize {
                bail!(
                    "`prompts` must have exactly one entry per segment (got {}, expected {}).",
                    list.len(),
                    segments
                );
            }
            let trimmed: Vec<String> = list.iter().map(|s| s.trim().to_string()).collect();
            if let Some((i, _)) = trimmed.iter().enumerate().find(|(_, s)| s.is_empty()) {
                bail!("`prompts[{i}]` must be non-empty.");
            }
            trimmed
        }
        None => vec![base.prompt.clone(); segments as usize],
    };
    let segment_loras = resolve_segment_loras(args, segments)?;
    let primary_prompt = prompts
        .first()
        .map(String::as_str)
        .unwrap_or(base.prompt.as_str());
    let chain_folder = resolve_chain_folder(&args.chain_folder, primary_prompt)?;

    Ok(ResolvedMotionChain {
        base,
        prompts,
        segment_loras,
        ref_images: Vec::new(),
        ref_image_size: resolve_ref_image_size(&args.ref_image_size)?,
        segments,
        context_length,
        audio_context_length,
        sound_release,
        geiru_drop,
        refine_steps,
        start_noise,
        chain_folder,
        dense_after,
        loop_close,
        loop_frames,
        loop_use_fl2va,
        loop_fl2va_unet_name,
        loop_target: None,
    })
}

/// Build a single motion-chain clip graph (API format). `clip_index` is the
/// 0-based position of the clip being made: `LoadLatent` continues from
/// `clip_index` (0 on the first clip loads nothing), `SaveLatent` writes
/// `clip_index + 1`. When `p.loop_close` is enabled and `clip_index` is the
/// final clip (with `p.loop_target` populated from clip 1's uploaded video),
/// clip 1's opening `p.loop_frames` frames (and audio when `loop_frames >= 5`)
/// are anchored onto the tail via `MiniMaxH3AddGuide` (or `last_frame` when
/// `loop_use_fl2va && loop_frames == 1`), and that trailing overlap is trimmed
/// off before `CreateVideo` so stitching clips 1..=N forms a seamless loop.
fn build_motion_chain_graph(p: &ResolvedMotionChain, clip_index: u32) -> Value {
    let mut graph = serde_json::Map::new();
    let mut next_id = 1usize;
    let mut new_id = || {
        let id = next_id.to_string();
        next_id += 1;
        id
    };

    let active_loop_target = if p.loop_close && clip_index + 1 == p.segments {
        p.loop_target.as_ref()
    } else {
        None
    };
    let use_fl2va_closing = active_loop_target.is_some() && p.loop_use_fl2va;

    // Base model loaders.
    let unet_name = if use_fl2va_closing {
        p.loop_fl2va_unet_name.as_str()
    } else {
        p.base.unet_name.as_str()
    };
    let unet_id = new_id();
    graph.insert(
        unet_id.clone(),
        json!({
            "class_type": "UNETLoader",
            "inputs": { "unet_name": unet_name, "weight_dtype": "default" }
        }),
    );
    let clip_id = new_id();
    graph.insert(
        clip_id.clone(),
        json!({
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": p.base.clip_name, "type": p.base.clip_type, "device": "default" }
        }),
    );
    let video_vae_id = new_id();
    graph.insert(
        video_vae_id.clone(),
        json!({ "class_type": "VAELoader", "inputs": { "vae_name": p.base.video_vae_name } }),
    );
    let audio_vae_id = new_id();
    graph.insert(
        audio_vae_id.clone(),
        json!({ "class_type": "VAELoader", "inputs": { "vae_name": p.base.audio_vae_name } }),
    );

    // Optional turbo LoRA + global user LoRA chain + per-segment LoRA chain.
    let seg_loras = p
        .segment_loras
        .get(clip_index as usize)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut lora_pairs: Vec<(String, f64)> = Vec::new();
    if p.base.turbo {
        lora_pairs.push((p.base.turbo_lora_name.clone(), p.base.turbo_strength));
    }
    for lora in p.base.loras.iter().chain(seg_loras.iter()) {
        lora_pairs.push((lora.name.clone(), lora.strength));
    }
    let model_out = chain_loras(&mut graph, &mut new_id, json!([unet_id, 0]), &lora_pairs);

    // Memory management + sparse attention chain (low-VRAM + clean join).
    let chunk_id = new_id();
    graph.insert(
        chunk_id.clone(),
        json!({
            "class_type": "MiniMaxChunkFeedForward",
            "inputs": { "model": model_out, "chunks": 2, "seq_threshold": 4096 }
        }),
    );
    let attn_id = new_id();
    graph.insert(
        attn_id.clone(),
        json!({
            "class_type": "ModelAttentionBackend",
            "inputs": { "model": [chunk_id, 0], "attention": "comfy kitchen attention" }
        }),
    );
    let sparse_id = new_id();
    graph.insert(
        sparse_id.clone(),
        json!({
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": [attn_id, 0],
                "selection": "sol-attn",
                "selection.tau": 1.3,
                "start_percent": 0,
                "end_percent": 1,
                "dense_blocks": "0, 1, 47-49",
                "min_tokens": 12288,
                "extra_tokens": 256,
                "sink_conditioning": "exact_kv_and_rows",
                "verbose": false
            }
        }),
    );

    // Load clip 1's opening frames (and soundtrack) when closing a loop.
    let loop_guide_nodes = active_loop_target.map(|target| {
        let load_loop_vid_id = new_id();
        graph.insert(
            load_loop_vid_id.clone(),
            json!({
                "class_type": "LoadVideo",
                "inputs": { "file": target.server_filename }
            }),
        );
        let loop_comp_id = new_id();
        graph.insert(
            loop_comp_id.clone(),
            json!({
                "class_type": "GetVideoComponents",
                "inputs": { "video": [load_loop_vid_id, 0] }
            }),
        );
        let loop_frames_id = new_id();
        graph.insert(
            loop_frames_id.clone(),
            json!({
                "class_type": "ImageFromBatch",
                "inputs": {
                    "image": [loop_comp_id, 0],
                    "batch_index": 0,
                    "length": p.loop_frames
                }
            }),
        );
        (loop_comp_id, loop_frames_id, target.has_audio)
    });

    // Conditioning + empty AV latent (`ref2va`, or `fl2va` on an opt-in
    // loop-closing final clip).
    let prompt_with_base = append_lora_triggers(&p.prompts[clip_index as usize], &p.base.loras);
    let prompt_text = append_lora_triggers(&prompt_with_base, seg_loras);
    let h3_id = new_id();
    if use_fl2va_closing {
        let mut h3_inputs = serde_json::Map::new();
        h3_inputs.insert("clip".to_string(), json!([clip_id, 0]));
        h3_inputs.insert("vae".to_string(), json!([video_vae_id, 0]));
        h3_inputs.insert("prompt".to_string(), json!(prompt_text));
        h3_inputs.insert("width".to_string(), json!(p.base.width));
        h3_inputs.insert("height".to_string(), json!(p.base.height));
        h3_inputs.insert("length".to_string(), json!(p.base.length));
        if p.loop_frames == 1
            && let Some((_, ref loop_frames_id, _)) = loop_guide_nodes
        {
            h3_inputs.insert("last_frame".to_string(), json!([loop_frames_id, 0]));
        }
        graph.insert(
            h3_id.clone(),
            json!({ "class_type": "MiniMaxH3ImageToVideo", "inputs": h3_inputs }),
        );
    } else {
        let mut h3_inputs = serde_json::Map::new();
        h3_inputs.insert("clip".to_string(), json!([clip_id, 0]));
        h3_inputs.insert("vae".to_string(), json!([video_vae_id, 0]));
        h3_inputs.insert("audio_vae".to_string(), json!([audio_vae_id, 0]));
        h3_inputs.insert("prompt".to_string(), json!(prompt_text));
        h3_inputs.insert("width".to_string(), json!(p.base.width));
        h3_inputs.insert("height".to_string(), json!(p.base.height));
        h3_inputs.insert("length".to_string(), json!(p.base.length));
        h3_inputs.insert("ref_image_size".to_string(), json!(p.ref_image_size));
        for (i, fname) in p.ref_images.iter().enumerate() {
            let load_id = new_id();
            graph.insert(
                load_id.clone(),
                json!({ "class_type": "LoadImage", "inputs": { "image": fname } }),
            );
            h3_inputs.insert(format!("ref_images.ref_image_{i}"), json!([load_id, 0]));
        }
        graph.insert(
            h3_id.clone(),
            json!({ "class_type": "MiniMaxH3ReferenceToVideo", "inputs": h3_inputs }),
        );
    }

    // Anchor clip 1's opening frames (+ audio when multi-frame) at the end of
    // the closing clip via `MiniMaxH3AddGuide` (skipped when `fl2va` already
    // wired `last_frame` for a 1-frame anchor).
    let cond_before_mc_id = if let Some((ref loop_comp_id, ref loop_frames_id, has_audio)) =
        loop_guide_nodes
        && !(use_fl2va_closing && p.loop_frames == 1)
    {
        let mut guide_inputs = serde_json::Map::new();
        guide_inputs.insert("positive".to_string(), json!([h3_id, 0]));
        guide_inputs.insert("vae".to_string(), json!([video_vae_id, 0]));
        guide_inputs.insert("latent".to_string(), json!([h3_id, 1]));
        guide_inputs.insert("image".to_string(), json!([loop_frames_id, 0]));
        guide_inputs.insert("frame_idx".to_string(), json!(-(i64::from(p.loop_frames))));
        if p.loop_frames >= 5 && has_audio {
            guide_inputs.insert("audio_vae".to_string(), json!([audio_vae_id, 0]));
            guide_inputs.insert("audio".to_string(), json!([loop_comp_id, 1]));
        }
        let guide_id = new_id();
        graph.insert(
            guide_id.clone(),
            json!({ "class_type": "MiniMaxH3AddGuide", "inputs": guide_inputs }),
        );
        guide_id
    } else {
        h3_id.clone()
    };

    // Motion context: load the previous clip's latent, carry it into this clip.
    let load_id = new_id();
    graph.insert(
        load_id.clone(),
        json!({
            "class_type": "MiniMaxH3MotionContextLoadLatent",
            "inputs": {
                "latent_path": p.chain_folder,
                "clip_index": clip_index,
                "stock_format": false,
                "folder": "output"
            }
        }),
    );
    let mc_id = new_id();
    graph.insert(
        mc_id.clone(),
        json!({
            "class_type": "MiniMaxH3MotionContext",
            "inputs": {
                "conditioning": [cond_before_mc_id, 0],
                "latent": [h3_id, 1],
                "context_latent": [load_id, 0],
                "context_length": p.context_length.to_string(),
                "audio_context_length": p.audio_context_length,
                "geiru_drop": p.geiru_drop,
                "sound_release": p.sound_release
            }
        }),
    );

    // Sparse hold keeps the join at full attention.
    let hold_id = new_id();
    graph.insert(
        hold_id.clone(),
        json!({
            "class_type": "MiniMaxH3SparseHold",
            "inputs": {
                "model": [sparse_id, 0],
                "hold_frames": [mc_id, 1],
                "dense_after": p.dense_after
            }
        }),
    );

    // Main pass sampler (latent_image = Motion Context's held latent).
    let noise_id = new_id();
    graph.insert(
        noise_id.clone(),
        json!({ "class_type": "RandomNoise", "inputs": { "noise_seed": p.base.seed } }),
    );
    let guider_id = new_id();
    graph.insert(
        guider_id.clone(),
        json!({
            "class_type": "BasicGuider",
            "inputs": { "model": [hold_id, 0], "conditioning": [mc_id, 0] }
        }),
    );
    let kselect_id = new_id();
    graph.insert(
        kselect_id.clone(),
        json!({ "class_type": "KSamplerSelect", "inputs": { "sampler_name": p.base.sampler_name } }),
    );
    let sched_id = new_id();
    graph.insert(
        sched_id.clone(),
        json!({
            "class_type": "BasicScheduler",
            "inputs": {
                "model": [hold_id, 0],
                "scheduler": p.base.scheduler,
                "steps": p.base.steps,
                "denoise": p.base.denoise
            }
        }),
    );
    let main_id = new_id();
    graph.insert(
        main_id.clone(),
        json!({
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": [noise_id, 0],
                "guider": [guider_id, 0],
                "sampler": [kselect_id, 0],
                "sigmas": [sched_id, 0],
                "latent_image": [mc_id, 2]
            }
        }),
    );

    // Refine pass: reuse the main sampler with StartNoise sigmas.
    let refine_guider_id = new_id();
    graph.insert(
        refine_guider_id.clone(),
        json!({
            "class_type": "BasicGuider",
            "inputs": { "model": [hold_id, 0], "conditioning": [mc_id, 0] }
        }),
    );
    let startnoise_id = new_id();
    graph.insert(
        startnoise_id.clone(),
        json!({
            "class_type": "MiniMaxH3StartNoise",
            "inputs": {
                "model": [hold_id, 0],
                "start_noise": p.start_noise,
                "steps": p.refine_steps
            }
        }),
    );
    let refine_id = new_id();
    graph.insert(
        refine_id.clone(),
        json!({
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": [noise_id, 0],
                "guider": [refine_guider_id, 0],
                "sampler": [kselect_id, 0],
                "sigmas": [startnoise_id, 0],
                "latent_image": [main_id, 0]
            }
        }),
    );

    // Split refined video + original audio, recombine.
    let sep_refined_id = new_id();
    graph.insert(
        sep_refined_id.clone(),
        json!({ "class_type": "LTXVSeparateAVLatent", "inputs": { "av_latent": [refine_id, 0] } }),
    );
    let sep_main_id = new_id();
    graph.insert(
        sep_main_id.clone(),
        json!({ "class_type": "LTXVSeparateAVLatent", "inputs": { "av_latent": [main_id, 0] } }),
    );
    let concat_id = new_id();
    graph.insert(
        concat_id.clone(),
        json!({
            "class_type": "LTXVConcatAVLatent",
            "inputs": {
                "video_latent": [sep_refined_id, 0],
                "audio_latent": [sep_main_id, 1]
            }
        }),
    );

    // Save this clip's latent for the next clip.
    let save_latent_id = new_id();
    graph.insert(
        save_latent_id.clone(),
        json!({
            "class_type": "MiniMaxH3MotionContextSaveLatent",
            "inputs": {
                "latent": [concat_id, 0],
                "pin_frames": [mc_id, 1],
                "prompt": prompt_text,
                "geiru_drop": [mc_id, 3],
                "conditioning": [cond_before_mc_id, 0],
                "filename_prefix": format!("{}/clip", p.chain_folder),
                "clip_index": clip_index + 1
            }
        }),
    );

    // Decode, trim, mux, save.
    let dec_video_id = new_id();
    graph.insert(
        dec_video_id.clone(),
        json!({
            "class_type": "VAEDecode",
            "inputs": { "samples": [concat_id, 0], "vae": [video_vae_id, 0] }
        }),
    );
    let dec_audio_id = new_id();
    graph.insert(
        dec_audio_id.clone(),
        json!({
            "class_type": "VAEDecodeAudio",
            "inputs": { "samples": [concat_id, 0], "vae": [audio_vae_id, 0] }
        }),
    );
    let trim_id = new_id();
    graph.insert(
        trim_id.clone(),
        json!({
            "class_type": "MiniMaxH3MotionContextTrim",
            "inputs": {
                "images": [dec_video_id, 0],
                "trim_frames": [mc_id, 1],
                "audio": [dec_audio_id, 0],
                "geiru_drop": [mc_id, 3],
                "last_clip": clip_index + 1 == p.segments,
                "fps": p.base.fps,
                "match_tail": true
            }
        }),
    );
    // When closing a loop, trim the trailing `loop_frames` anchored overlap
    // (picture and sound together) so clip 1's opening frames don't play twice
    // when clips 1..=N are stitched and looped.
    let (final_images_ref, final_audio_ref) = if active_loop_target.is_some() {
        let keep_frames = p.base.length - p.context_length - p.loop_frames;
        let keep_duration_secs = f64::from(keep_frames) / p.base.fps;
        let loop_trim_video_id = new_id();
        graph.insert(
            loop_trim_video_id.clone(),
            json!({
                "class_type": "ImageFromBatch",
                "inputs": {
                    "image": [trim_id, 0],
                    "batch_index": 0,
                    "length": keep_frames
                }
            }),
        );
        let loop_trim_audio_id = new_id();
        graph.insert(
            loop_trim_audio_id.clone(),
            json!({
                "class_type": "TrimAudioDuration",
                "inputs": {
                    "audio": [trim_id, 1],
                    "start_index": 0.0,
                    "duration": keep_duration_secs
                }
            }),
        );
        (
            json!([loop_trim_video_id, 0]),
            json!([loop_trim_audio_id, 0]),
        )
    } else {
        (json!([trim_id, 0]), json!([trim_id, 1]))
    };
    let create_video_id = new_id();
    graph.insert(
        create_video_id.clone(),
        json!({
            "class_type": "CreateVideo",
            "inputs": {
                "images": final_images_ref,
                "audio": final_audio_ref,
                "fps": p.base.fps,
                "bit_depth": 8,
                "chroma_subsampling": "auto",
                "codec": "none",
                "color_space": "sRGB"
            }
        }),
    );
    let save_video_id = new_id();
    graph.insert(
        save_video_id,
        json!({
            "class_type": "SaveVideo",
            "inputs": {
                "video": [create_video_id, 0],
                "filename_prefix": format!("{}_c{:02}", p.base.filename_prefix, clip_index + 1),
                "format": "auto",
                "codec": "auto",
                "format.codec": "auto"
            }
        }),
    );

    Value::Object(graph)
}

struct MotionChainClipOutcome {
    clip_index: u32,
    seed: u64,
    media: Vec<SavedMedia>,
}

fn motion_chain_seed_for_clip(base_seed: Option<u64>, clip_index: u32) -> u64 {
    match base_seed {
        Some(s) => s.wrapping_add(u64::from(clip_index)),
        None => random_seed(),
    }
}

fn format_motion_chain_result(
    base: &Url,
    p: &ResolvedMotionChain,
    outcomes: &[MotionChainClipOutcome],
) -> String {
    let saved_clips = outcomes
        .iter()
        .filter(|o| o.media.iter().any(|m| m.local_path.is_some()))
        .count();
    let has_download_errors = outcomes
        .iter()
        .any(|o| o.media.is_empty() || o.media.iter().any(|m| m.local_path.is_none()));
    let noun = if p.segments == 1 { "" } else { "s" };
    let mut out = if !has_download_errors && outcomes.len() == p.segments as usize {
        format!(
            "Generated {} motion-chain clip{noun} ({}x{}, {} frames @ {}fps, chain folder `{}`).\n",
            p.segments, p.base.width, p.base.height, p.base.length, p.base.fps, p.chain_folder
        )
    } else {
        format!(
            "Completed {} motion-chain clip{noun} with download errors ({saved_clips}/{} saved locally; {}x{}, {} frames @ {}fps, chain folder `{}`).\n",
            p.segments,
            p.segments,
            p.base.width,
            p.base.height,
            p.base.length,
            p.base.fps,
            p.chain_folder
        )
    };
    for outcome in outcomes {
        let seg_loras = p
            .segment_loras
            .get(outcome.clip_index as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if seg_loras.is_empty() {
            let _ = writeln!(
                out,
                "  clip {} (seed={}):",
                outcome.clip_index + 1,
                outcome.seed
            );
        } else {
            let lora_summary = seg_loras
                .iter()
                .map(|l| format!("{}@{}", l.name, l.strength))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "  clip {} (seed={}, segment_loras=[{lora_summary}]):",
                outcome.clip_index + 1,
                outcome.seed
            );
        }
        if outcome.media.is_empty() {
            let _ = writeln!(out, "    (no video outputs returned)");
        } else {
            format_saved_media(&mut out, base, &outcome.media, "video", true);
        }
    }
    if p.loop_close {
        let mode = if p.loop_use_fl2va { "fl2va" } else { "ref2va" };
        let frame_noun = if p.loop_frames == 1 {
            "frame"
        } else {
            "frames"
        };
        let _ = writeln!(
            out,
            "Loop closed: clip {} anchored to clip 1's opening {} {frame_noun} ({mode}) with trailing overlap trimmed — stitch clips 1..={} directly for a seamless loop.",
            p.segments, p.loop_frames, p.segments
        );
    }
    out.trim_end().to_string()
}

fn format_motion_chain_partial_error(
    err: anyhow::Error,
    p: &ResolvedMotionChain,
    failed_clip_index: u32,
    completed: &[MotionChainClipOutcome],
) -> anyhow::Error {
    let mut msg = format!(
        "Motion chain failed on clip {}/{} (chain folder `{}`): {err:#}",
        failed_clip_index + 1,
        p.segments,
        p.chain_folder
    );
    if !completed.is_empty() {
        msg.push_str("\nAlready completed clip(s) before failure:");
        for outcome in completed {
            let local_paths: Vec<String> = outcome
                .media
                .iter()
                .filter_map(|m| m.local_path.as_ref().map(|lp| lp.display().to_string()))
                .collect();
            if !local_paths.is_empty() {
                let _ = write!(
                    msg,
                    "\n  clip {}: {}",
                    outcome.clip_index + 1,
                    local_paths.join(", ")
                );
            } else if let Some(first) = outcome.media.first() {
                let reason = first.download_error.as_deref().unwrap_or("not downloaded");
                let _ = write!(
                    msg,
                    "\n  clip {}: {} (download failed: {reason})",
                    outcome.clip_index + 1,
                    first.filename
                );
            } else {
                let _ = write!(
                    msg,
                    "\n  clip {}: (no video outputs returned)",
                    outcome.clip_index + 1
                );
            }
        }
    }
    anyhow::anyhow!(msg)
}

struct MotionChainBgHandle {
    progress: BackgroundProgress,
    active_prompt_id: Arc<Mutex<Option<String>>>,
}

impl MotionChainBgHandle {
    fn set_active_prompt(&self, base: &Url, prompt_id: Option<&str>) {
        *self
            .active_prompt_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = prompt_id.map(str::to_string);
        self.progress
            .set_external_key(prompt_id.map(|pid| comfy_task_key(base, pid)));
    }
}

fn format_motion_chain_queued(p: &ResolvedMotionChain) -> String {
    let mut out = format!(
        "  segments: {}  size: {}x{}  duration/clip: {:.2}s ({} frames @ {}fps)\n  chain_folder: {}\n  context_length: {}  audio_context_length: {}  geiru_drop: {}  refine_steps: {}  start_noise: {}",
        p.segments,
        p.base.width,
        p.base.height,
        p.base.effective_duration,
        p.base.length,
        p.base.fps,
        p.chain_folder,
        p.context_length,
        p.audio_context_length,
        p.geiru_drop,
        p.refine_steps,
        p.start_noise
    );
    let seg_lora_clips = p.segment_loras.iter().filter(|l| !l.is_empty()).count();
    if seg_lora_clips > 0 {
        let _ = write!(
            out,
            "\n  segment_loras: configured on {seg_lora_clips}/{} clip(s)",
            p.segments
        );
    }
    if p.loop_close {
        let mode = if p.loop_use_fl2va { "fl2va" } else { "ref2va" };
        let _ = write!(
            out,
            "\n  loop_close: true (anchor={} opening frame(s) of clip 1 onto clip {} tail via {mode}; trailing overlap trimmed)",
            p.loop_frames, p.segments
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn execute_motion_chain_loop(
    client: reqwest::Client,
    base: Url,
    mut resolved: ResolvedMotionChain,
    base_seed: Option<u64>,
    timeouts: ComfyTimeouts,
    output_dir: PathBuf,
    session_id: Option<String>,
    first_clip: Option<(String, Option<String>, u64)>,
    bg: Option<MotionChainBgHandle>,
) -> Result<String> {
    let segments = resolved.segments;
    let mut outcomes: Vec<MotionChainClipOutcome> = Vec::with_capacity(segments as usize);
    let mut pending_first = first_clip;
    let mut last_saved_path: Option<PathBuf> = None;
    let mut first_clip_path: Option<PathBuf> = None;
    let report = |status: String| {
        if let Some(bg) = bg.as_ref() {
            bg.progress.report(status);
        } else {
            emit_progress(status);
        }
    };

    for clip_index in 0..segments {
        let (prompt_id, save_video_node_id, clip_seed) = match pending_first.take() {
            Some(first) => first,
            None => {
                if resolved.loop_close && clip_index + 1 == segments {
                    let Some(clip1_path) = first_clip_path.as_ref() else {
                        return Err(format_motion_chain_partial_error(
                            anyhow::anyhow!(
                                "`loop_close=true` requires clip 1 to be downloaded locally so its opening frames can anchor the closing clip, but clip 1 had no saved local file."
                            ),
                            &resolved,
                            clip_index,
                            &outcomes,
                        ));
                    };
                    let has_audio = probe_video(clip1_path, 15, "video_gen", "motion_chain")
                        .await
                        .ok()
                        .is_none_or(|p| p.has_audio);
                    report(format!(
                        "uploading clip 1 for loop-closing anchor on clip {}/{segments}",
                        clip_index + 1
                    ));
                    let server_filename = match upload_source(
                        &client,
                        &base,
                        InputImageSource::LocalUpload(clip1_path.clone()),
                        timeouts.download_secs,
                    )
                    .await
                    {
                        Ok(fname) => fname,
                        Err(e) => {
                            return Err(format_motion_chain_partial_error(
                                e.context("Failed to upload clip 1 video for loop-closing anchor"),
                                &resolved,
                                clip_index,
                                &outcomes,
                            ));
                        }
                    };
                    resolved.loop_target = Some(LoopCloseTarget {
                        server_filename,
                        has_audio,
                    });
                }

                let seed = motion_chain_seed_for_clip(base_seed, clip_index);
                resolved.base.seed = seed;
                let graph = build_motion_chain_graph(&resolved, clip_index);
                let save_id = find_node_id_by_class(&graph, "SaveVideo");
                let pid = match submit_prompt(&client, &base, graph, timeouts.request_secs).await {
                    Ok(pid) => pid,
                    Err(e) => {
                        return Err(format_motion_chain_partial_error(
                            e, &resolved, clip_index, &outcomes,
                        ));
                    }
                };
                (pid, save_id, seed)
            }
        };

        if let Some(bg) = bg.as_ref() {
            bg.set_active_prompt(&base, Some(&prompt_id));
        }
        report(format!(
            "clip {}/{segments} submitted (prompt_id={prompt_id})",
            clip_index + 1
        ));

        let poll_res = poll_history_and_download(
            &client,
            &base,
            &prompt_id,
            timeouts,
            &output_dir,
            VIDEO_OUTPUT_KEYS,
            save_video_node_id.as_deref(),
            "video",
            |status| report(format!("clip {}/{segments}: {status}", clip_index + 1)),
        )
        .await;

        if let Some(bg) = bg.as_ref() {
            bg.set_active_prompt(&base, None);
        }

        let poll = match poll_res {
            Ok(p) => p,
            Err(e) => {
                return Err(format_motion_chain_partial_error(
                    e, &resolved, clip_index, &outcomes,
                ));
            }
        };

        record_video_outputs(
            session_id.as_deref(),
            &resolved.base,
            last_saved_path.as_deref(),
            save_video_node_id.as_deref(),
            &[],
            &poll.media,
        );
        if let Some(primary) = select_primary_video(&poll.media, save_video_node_id.as_deref(), &[])
            && let Some(path) = primary.local_path.as_ref()
        {
            last_saved_path = Some(path.clone());
            if clip_index == 0 {
                first_clip_path = Some(path.clone());
            }
        }

        outcomes.push(MotionChainClipOutcome {
            clip_index,
            seed: clip_seed,
            media: poll.media,
        });

        if clip_index == 0 && resolved.loop_close && first_clip_path.is_none() {
            return Err(format_motion_chain_partial_error(
                anyhow::anyhow!(
                    "`loop_close=true` requires clip 1 to be downloaded locally so its opening frames can anchor the closing clip, but clip 1 had no saved local file."
                ),
                &resolved,
                clip_index,
                &outcomes,
            ));
        }
    }

    Ok(format_motion_chain_result(&base, &resolved, &outcomes))
}

/// Generate a multi-clip video by chaining MiniMax H3 ref2va clips with motion
/// context. Each clip is a separate ComfyUI run: clip N+1 loads clip N's saved
/// latent, so motion and sound carry across the join.
async fn run_motion_chain(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    if args.ref_images.is_empty() {
        bail!(
            "`motion_chain` requires at least one reference image in `ref_images` (ref2va base)."
        );
    }
    if args.ref_images.len() > MAX_REF_IMAGES {
        bail!(
            "Too many `ref_images` ({}; maximum is {MAX_REF_IMAGES}).",
            args.ref_images.len()
        );
    }

    let mut resolved = resolve_motion_chain_params(args)?;

    let mut image_sources = Vec::with_capacity(args.ref_images.len());
    for raw in &args.ref_images {
        image_sources.push(resolve_input_image(raw, ctx).await?);
    }

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    resolved.base.unet_name = resolve_ref_unet(args, &client, &base, timeouts, ctx).await?;

    let mut uploaded_images = Vec::with_capacity(image_sources.len());
    for src in image_sources {
        uploaded_images.push(upload_source(&client, &base, src, timeouts.request_secs).await?);
    }
    resolved.ref_images = uploaded_images;

    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();
    let base_seed = args.seed;
    let run_in_background = !args.wait.unwrap_or(false);

    if run_in_background
        && let Some(spawner) = ctx.bg_tasks.as_ref()
        && let Some(bg_session_id) = session_id.clone()
    {
        let first_seed = motion_chain_seed_for_clip(base_seed, 0);
        resolved.base.seed = first_seed;
        let first_graph = build_motion_chain_graph(&resolved, 0);
        let first_save_node_id = find_node_id_by_class(&first_graph, "SaveVideo");
        let first_prompt_id =
            submit_prompt(&client, &base, first_graph, timeouts.request_secs).await?;

        let active_prompt_id = Arc::new(Mutex::new(Some(first_prompt_id.clone())));
        let cancel_prompt_holder = Arc::clone(&active_prompt_id);
        let cancel_client = client.clone();
        let cancel_base = base.clone();

        let label_prompt = resolved
            .prompts
            .first()
            .map(String::as_str)
            .unwrap_or(resolved.base.prompt.as_str());
        let label = format_prompt_label_str("motion_chain", label_prompt);
        let queued_summary = format_motion_chain_queued(&resolved);
        let segments = resolved.segments;
        let first_prompt_id_bg = first_prompt_id.clone();

        let job_id = spawner.spawn_with_cancel(
            BackgroundTaskSpec {
                session_id: bg_session_id,
                tool_name: "video_gen:motion_chain".to_string(),
                label,
                include_in_context: true,
                external_key: Some(comfy_task_key(&base, &first_prompt_id)),
                quiet_on_success: false,
            },
            Some(cancel_hook(move || {
                let pid = cancel_prompt_holder
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                async move {
                    if let Some(prompt_id) = pid {
                        cancel_comfy_prompt(cancel_client, cancel_base, prompt_id).await;
                    }
                }
            })),
            move |progress| async move {
                execute_motion_chain_loop(
                    client,
                    base,
                    resolved,
                    base_seed,
                    timeouts,
                    output_dir,
                    session_id,
                    Some((first_prompt_id_bg, first_save_node_id, first_seed)),
                    Some(MotionChainBgHandle {
                        progress,
                        active_prompt_id,
                    }),
                )
                .await
            },
        );

        return Ok(format!(
            "Queued MiniMax H3 motion chain ({segments} clip{}) in background (job={job_id}, first prompt_id={first_prompt_id}).\n{queued_summary}\n\nClip paths will appear in chat automatically once the chain finishes (use `/jobs` to monitor or cancel the active clip).",
            if segments == 1 { "" } else { "s" }
        ));
    }

    execute_motion_chain_loop(
        client, base, resolved, base_seed, timeouts, output_dir, session_id, None, None,
    )
    .await
}

/// List installed video-generation models on ComfyUI, strictly scoped to
/// `[comfyui.model_prefixes].video` via the shared `comfyui` model engine.
async fn run_list_models(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    list_models_for_scope(
        &ModelsListRequest {
            scope: ModelScope::Video,
            folder: &args.folder,
            query: &args.query,
            limit: args.limit,
            server_url: &args.server_url,
        },
        ctx,
    )
    .await
}

// ── Output formatting ────────────────────────────────────────────────────────

fn format_video_size(p: &ResolvedVideo) -> String {
    format!("{}x{}", p.width, p.height)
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
    for note in &p.crop_notes {
        let _ = writeln!(out, "  note: {note}");
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} sampler={} scheduler={} denoise={} turbo={}",
        p.steps, p.sampler_name, p.scheduler, p.denoise, p.turbo
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    out.trim_end().to_string()
}

fn format_video_result(base: &Url, p: &ResolvedVideo, videos: &[SavedMedia]) -> String {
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
    for note in &p.crop_notes {
        let _ = writeln!(out, "  note: {note}");
    }
    let _ = writeln!(
        out,
        "  sampling: steps={} sampler={} scheduler={} denoise={} turbo={}",
        p.steps, p.sampler_name, p.scheduler, p.denoise, p.turbo
    );
    let _ = writeln!(out, "  prompt: {}", p.prompt);
    let _ = writeln!(out, "  filename_prefix: {}", p.filename_prefix);
    out.push('\n');
    format_saved_media(&mut out, base, videos, "video", true);
    out.trim_end().to_string()
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "video_gen";
    const DESCRIPTION: &'static str = "Generate videos with native stereo audio via a local or remote ComfyUI server using MiniMax H3 (configured under `[comfyui]` in config). For all local `ffmpeg`/`ffprobe` operations (`info`, `retime` to 24fps, `trim`, `resize`, `crop`, `extract_frame`, `stitch`, etc.), use `video_ops`. Output resolution and aspect ratio are always predetermined (shorter side fixed at 768px, multiple of 32: default 1376x768 for ~16:9 landscape, or pass `aspect_ratio=\"3:4\"` / `width=768, height=1024` for 3:4 portrait) — external input images never dictate output dimensions. Actions: `txt2vid` (text-to-video with audio, t2va; default 1376x768, 5s @ 24fps), `img2vid` (first-frame and/or last-frame image-to-video with audio, fl2va; pass `first_frame=` and/or `last_frame=` — accepts local paths, ComfyUI filenames, or session selectors `i#N`, `attachment`, `attachment:1`, `last_generated`; omitting both uses the latest TUI attachment or last generated image; keyframes are scaled to the predetermined canvas via Lanczos-3 + center-crop without skewing, or bypassed on exact dimension match), `ref2vid` (Full-Reference mode, ref2va via `MiniMaxH3ReferenceToVideo`; accepts up to 9 `ref_images` [`<Picture 1..9>`, passed uncropped with `ref_image_size=\"match\"` or `\"max\"`], up to 3 `ref_videos` [`<Video 1..3>`, 2–15s @ 24fps — use `video_ops retime`/`trim` first if needed; `include_video_audio=true` by default pairs each soundtrack as `<Audio j>`; defaults `duration` to the first local reference video's duration when `duration`/`length` are omitted], and up to 3 standalone `ref_audios` [`<Audio j>` after video soundtracks]; auto-discovers a `*ref2va*` UNET from ComfyUI or uses `[comfyui] ref_unet_name` / `unet_name=`; use the 6-section Full-Reference prompt format from the `video_gen` knowledge collection's Full-Reference Mode Prompt Guide), `motion_chain` (multi-clip chaining via `MiniMaxH3MotionContext`: generates `segments` ref2va clips where each clip continues from the previous clip's saved motion-context latent so motion and sound carry across the join; pass `ref_images` (ref2va base), `prompts` (optional per-segment prompts), `segment_loras` (optional per-segment LoRA stacks stacked after turbo + global `lora_name`/`loras`), `segments` (default 5), `context_length` (default 22), `geiru_drop`, `refine_steps`, `chain_folder` (defaults to a unique subfolder under `h3_context/`); pass `loop_close=true` (alias `loop=true`, requires `segments >= 2`) to close the chain into a seamless loop by anchoring clip 1's opening `loop_frames` frames (default `5`; accepts `1`, `5`, `22`, `39`, `56`, plus audio when `>= 5`) onto the final clip's tail via `MiniMaxH3AddGuide` and trimming that trailing overlap before saving (optionally `loop_use_fl2va=true` for `fl2va` end-frame convergence on the closing clip); each clip is a separate ComfyUI run and all clip paths are returned; supports background execution and `/jobs` cancellation of the active clip unless `wait=true`), `list_models` (list installed video models and LoRAs from ComfyUI, strictly scoped to `[comfyui.model_prefixes].video` and grouped by model family prefix; optionally filter with `folder=` and `query=`). The 8-step turbo LoRA is enabled by default (pass `turbo=false` for full quality at 20 steps), and stack additional LoRAs via `lora_name` or `loras=[...]`. In interactive sessions, generation submits immediately and polls/downloads asynchronously in the background (pass `wait=true` to block until completion). Use `/jobs` to inspect or cancel Archon background tasks, or `comfyui` (`queue`, `history`, `interrupt`) to inspect/control ComfyUI directly.";
    const SUBACTIONS: &'static [&'static str] = &[
        "txt2vid",
        "img2vid",
        "ref2vid",
        "motion_chain",
        "list_models",
    ];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<txt2vid|img2vid|ref2vid|motion_chain|list_models> [prompt=...] [prompts=[...]] [segment_loras=[...]] [first_frame=...] [last_frame=...] [ref_images=[...]] [ref_videos=[...]] [ref_audios=[...]] [include_video_audio=true] [ref_image_size=match|max] [duration=5.0] [width=..] [height=..] [aspect_ratio=16:9] [segments=5] [context_length=22] [geiru_drop=false] [chain_folder=...] [loop_close=false] [loop_frames=5] [loop_use_fl2va=false]";
    const SHORT_SUMMARY: &'static str =
        "Generate videos with native audio via ComfyUI MiniMax H3 (txt2vid, img2vid, ref2vid).";
    type Args = VideoGenArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "txt2vid" | "ref2vid" | "motion_chain" => &["prompt"],
            "img2vid" => &["prompt", "first_frame", "last_frame"],
            "list_models" => &[],
            _ => &["prompt"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        match action {
            "txt2vid" => Some(format_prompt_label("txt2vid", args)),
            "img2vid" => Some(format_prompt_label("img2vid", args)),
            "ref2vid" => Some(format_prompt_label("ref2vid", args)),
            "motion_chain" => Some(format_prompt_label("motion_chain", args)),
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
            VideoGenAction::Txt2Vid => run_txt2vid(&args, ctx).await,
            VideoGenAction::Img2Vid => run_img2vid(&args, ctx).await,
            VideoGenAction::Ref2Vid => run_ref2vid(&args, ctx).await,
            VideoGenAction::MotionChain => run_motion_chain(&args, ctx).await,
            VideoGenAction::ListModels => run_list_models(&args, ctx).await,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{ComfyUiSettings, Config};
    use crate::tools::comfyui::{
        MediaMetadata, extract_outputs, last_generated_video_file, probe_local_image_dims,
        probe_server_image_dims, read_image_dims_with_orientation, record_generated_video,
        session_generated_video_files,
    };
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
    fn derive_ref_video_length_matches_source_motion() {
        // 2.67s @ 24fps = 64 frames → snapped up to 73 on the 17k+5 grid.
        let (len, dur) = derive_ref_video_length(2.67, 24.0).unwrap();
        assert_eq!(len, 73);
        assert!((dur - 73.0 / 24.0).abs() < 1e-9);

        // Exact grid length stays put.
        let (len, _) = derive_ref_video_length(124.0 / 24.0, 24.0).unwrap();
        assert_eq!(len, 124);

        // Invalid inputs fall back to None (caller keeps the default duration).
        assert!(derive_ref_video_length(f64::NAN, 24.0).is_none());
        assert!(derive_ref_video_length(0.0, 24.0).is_none());
        assert!(derive_ref_video_length(31.0, 24.0).is_none());
        assert!(derive_ref_video_length(2.67, 0.0).is_none());
        // 0.1s @ 24fps = 2 frames < MIN_FRAME_LENGTH.
        assert!(derive_ref_video_length(0.1, 24.0).is_none());
        // 20.0s @ 60fps = 1200 frames > MAX_FRAME_LENGTH.
        assert!(derive_ref_video_length(20.0, 60.0).is_none());
    }

    #[test]
    fn resolve_video_dimensions_snaps_to_multiple_of_32_and_matches_minimax_canvas() {
        // Default 768p ~16:9 landscape canvas (1376×768).
        assert_eq!(
            resolve_video_dimensions(None, None, "").unwrap(),
            (1376, 768, false)
        );
        // 3:4 portrait → exact 768×1024 (both multiples of 32).
        assert_eq!(
            resolve_video_dimensions(None, None, "3:4").unwrap(),
            (768, 1024, true)
        );
        // 16:9 → shorter side 768, longer side snapped to ×32.
        assert_eq!(
            resolve_video_dimensions(None, None, "16:9").unwrap(),
            (1376, 768, true)
        );
        // 9:16 → shorter side 768 (width), longer side snapped.
        assert_eq!(
            resolve_video_dimensions(None, None, "9:16").unwrap(),
            (768, 1376, true)
        );
        // 2:3 portrait → width=768, height=snap(768*3/2)=1152.
        assert_eq!(
            resolve_video_dimensions(None, None, "2:3").unwrap(),
            (768, 1152, true)
        );
        // 3:2 landscape → height=768, width=snap(768*3/2)=1152.
        assert_eq!(
            resolve_video_dimensions(None, None, "3:2").unwrap(),
            (1152, 768, true)
        );
        // 1:1 → 768×768.
        assert_eq!(
            resolve_video_dimensions(None, None, "1:1").unwrap(),
            (768, 768, true)
        );
        // Extreme aspect ratios cap the longer edge at MAX_AUTO_DIM (2048) while
        // preserving aspect ratio (clamped to MIN_DIM = 64).
        assert_eq!(
            resolve_video_dimensions(None, None, "4:1").unwrap(),
            (2048, 512, true)
        );
        assert_eq!(
            resolve_video_dimensions(None, None, "1:4").unwrap(),
            (512, 2048, true)
        );
        assert_eq!(
            resolve_video_dimensions(None, None, "64:1").unwrap(),
            (2048, 64, true)
        );
        assert_eq!(
            resolve_video_dimensions(None, None, "1:64").unwrap(),
            (64, 2048, true)
        );
        assert_eq!(
            compute_768p_dims_from_ratio(f64::NAN),
            (DEFAULT_WIDTH, DEFAULT_HEIGHT)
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

    fn jpeg_with_exif_orientation(width: u32, height: u32, orientation: u16) -> Vec<u8> {
        let mut raw_jpeg = Vec::new();
        image::RgbImage::new(width, height)
            .write_to(
                &mut std::io::Cursor::new(&mut raw_jpeg),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        assert_eq!(&raw_jpeg[..2], b"\xff\xd8");

        // Little-endian TIFF IFD containing a single Orientation tag (0x0112).
        let mut exif = Vec::new();
        exif.extend_from_slice(b"Exif\0\0");
        exif.extend_from_slice(b"II*\0");
        exif.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
        exif.extend_from_slice(&1u16.to_le_bytes()); // entry count
        exif.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
        exif.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        exif.extend_from_slice(&1u32.to_le_bytes()); // count
        exif.extend_from_slice(&orientation.to_le_bytes()); // value
        exif.extend_from_slice(&0u16.to_le_bytes()); // padding
        exif.extend_from_slice(&0u32.to_le_bytes()); // next IFD

        let seg_len = (exif.len() + 2) as u16;
        let mut out = Vec::with_capacity(raw_jpeg.len() + exif.len() + 4);
        out.extend_from_slice(&raw_jpeg[..2]); // SOI
        out.extend_from_slice(b"\xff\xe1"); // APP1
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.extend_from_slice(&exif);
        out.extend_from_slice(&raw_jpeg[2..]);
        out
    }

    #[tokio::test]
    async fn probe_image_dims_respects_exif_orientation() {
        let rotated_jpeg = jpeg_with_exif_orientation(64, 48, 6); // Rotate90 -> 48x64
        let unrotated_jpeg = jpeg_with_exif_orientation(64, 48, 1);

        assert_eq!(
            read_image_dims_with_orientation(std::io::Cursor::new(&rotated_jpeg)),
            Some((48, 64))
        );
        assert_eq!(
            read_image_dims_with_orientation(std::io::Cursor::new(&unrotated_jpeg)),
            Some((64, 48))
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rotated.jpg");
        std::fs::write(&path, &rotated_jpeg).unwrap();
        assert_eq!(probe_local_image_dims(&path).await, Some((48, 64)));
    }

    #[tokio::test]
    async fn probe_server_image_dims_reads_view_endpoint_and_handles_errors() {
        use axum::{Router, extract::Query, http::StatusCode, routing::get};
        use std::collections::HashMap;

        let mut png_bytes = Vec::new();
        image::RgbImage::new(800, 1200)
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        let rotated_jpeg = jpeg_with_exif_orientation(64, 48, 6);

        let app = Router::new().route(
            "/api/view",
            get(move |Query(q): Query<HashMap<String, String>>| {
                let bytes = png_bytes.clone();
                let rotated = rotated_jpeg.clone();
                async move {
                    if q.get("type").map(String::as_str) == Some("input")
                        && q.get("subfolder").map(String::as_str) == Some("sub")
                        && q.get("filename").map(String::as_str) == Some("portrait.png")
                    {
                        (StatusCode::OK, bytes)
                    } else if q.get("type").map(String::as_str) == Some("input")
                        && q.get("filename").map(String::as_str) == Some("rotated.jpg")
                    {
                        (StatusCode::OK, rotated)
                    } else {
                        (StatusCode::NOT_FOUND, Vec::new())
                    }
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = Url::parse(&format!("http://{addr}")).unwrap();
        let client = reqwest::Client::new();

        assert_eq!(
            probe_server_image_dims(&client, &base, "sub/portrait.png").await,
            Some((800, 1200))
        );
        assert_eq!(
            probe_server_image_dims(&client, &base, "rotated.jpg").await,
            Some((48, 64))
        );
        assert_eq!(
            probe_server_image_dims(&client, &base, "missing.png").await,
            None
        );

        server.abort();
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
        assert!(p.turbo);
        assert_eq!(p.steps, 8);
        assert_eq!(p.turbo_lora_name, DEFAULT_TURBO_LORA);
        assert_eq!(p.length, 124);
        assert_eq!(p.fps, 24.0);
        assert_eq!(p.width, 1376);
        assert_eq!(p.height, 768);
        assert_eq!(p.sampler_name, "res_multistep");
        assert_eq!(p.scheduler, "simple");
        assert!(
            p.filename_prefix.starts_with("video/")
                && p.filename_prefix
                    .ends_with("_a_slow_dolly_shot_across_a_sunlit"),
            "unexpected default video prefix: {}",
            p.filename_prefix
        );

        // `turbo: false` restores the full-quality 20-step path with no turbo LoRA.
        let full_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "A slow dolly shot.",
            "turbo": false
        }))
        .unwrap();
        let pf = resolve_video_params(&full_args).unwrap();
        assert!(!pf.turbo);
        assert_eq!(pf.steps, 20);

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
            "duration": 3.0,
            "turbo": false
        }))
        .unwrap();
        let p = resolve_video_params(&args).unwrap();
        let g = build_minimax_h3_graph(&p);
        let obj = g.as_object().unwrap();

        // 4 loaders + MiniMaxH3 + 5 sampling + 2 VAE decode + CreateVideo + SaveVideo = 14 nodes.
        assert_eq!(obj.len(), 14);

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
        assert_eq!(h3["inputs"]["width"], 1376);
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
        let save_prefix = obj["14"]["inputs"]["filename_prefix"].as_str().unwrap();
        assert!(
            save_prefix.starts_with("video/")
                && save_prefix.ends_with("_ocean_waves_crashing_at_dusk_with"),
            "unexpected save prefix: {save_prefix}"
        );
        assert!(!obj.values().any(|v| v["class_type"] == "ImageFromBatch"));
        assert!(!obj.values().any(|v| v["class_type"] == "SaveImage"));
    }

    #[test]
    fn build_minimax_h3_graph_img2vid_uses_predetermined_size_and_lanczos_center_scale() {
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

        let g = build_minimax_h3_graph(&p);
        let obj = g.as_object().unwrap();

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

        // Both frames loaded and scaled via Lanczos-3 + center crop to predetermined 1376x768.
        assert_eq!(find_all("LoadImage").len(), 2);
        assert_eq!(find_all("ImageScaleToTotalPixels").len(), 0);
        assert_eq!(find_all("GetImageSize").len(), 0);
        let scales = find_all("ImageScale");
        assert_eq!(scales.len(), 2);
        for (_, node) in &scales {
            assert_eq!(node["inputs"]["upscale_method"], "lanczos");
            assert_eq!(node["inputs"]["crop"], "center");
            assert_eq!(node["inputs"]["width"], 1376);
            assert_eq!(node["inputs"]["height"], 768);
        }

        let (_, h3) = find_all("MiniMaxH3ImageToVideo")[0];
        assert_eq!(h3["inputs"]["width"], 1376);
        assert_eq!(h3["inputs"]["height"], 768);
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
    fn build_minimax_h3_graph_img2vid_bypasses_scale_on_exact_match_and_honors_aspect_ratio() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Portrait motion.",
            "aspect_ratio": "3:4"
        }))
        .unwrap();
        let mut p = resolve_video_params(&args).unwrap();
        p.first_frame = Some("portrait.png".into());

        // When resizing is needed, ImageScale uses lanczos + center to 768x1024.
        let g = build_minimax_h3_graph(&p);
        let obj = g.as_object().unwrap();
        assert!(
            !obj.values()
                .any(|v| v["class_type"] == "ImageScaleToTotalPixels")
        );
        let scale = obj
            .values()
            .find(|v| v["class_type"] == "ImageScale")
            .unwrap();
        assert_eq!(scale["inputs"]["upscale_method"], "lanczos");
        assert_eq!(scale["inputs"]["crop"], "center");
        assert_eq!(scale["inputs"]["width"], 768);
        assert_eq!(scale["inputs"]["height"], 1024);

        let h3 = obj
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ImageToVideo")
            .unwrap();
        assert_eq!(h3["inputs"]["width"], 768);
        assert_eq!(h3["inputs"]["height"], 1024);
        assert!(h3["inputs"].get("first_frame").is_some());
        assert!(h3["inputs"].get("last_frame").is_none());

        // When exact dimensions match, ImageScale is bypassed completely (zero loss).
        p.first_frame_needs_resize = false;
        let g_exact = build_minimax_h3_graph(&p);
        let obj_exact = g_exact.as_object().unwrap();
        assert!(!obj_exact.values().any(|v| v["class_type"] == "ImageScale"));
        let (load_id, _) = obj_exact
            .iter()
            .find(|(_, v)| v["class_type"] == "LoadImage")
            .unwrap();
        let h3_exact = obj_exact
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ImageToVideo")
            .unwrap();
        assert_eq!(h3_exact["inputs"]["first_frame"], json!([load_id, 0]));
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
        assert_eq!(
            Tool::header_label(&json!({ "action": "list_models", "folder": "loras" })).as_deref(),
            Some("list_models [loras]")
        );
        // And it deserializes from JSON.
        let args: VideoGenArgs =
            crate::tools::parse_args(&json!({ "action": "list_models" }), Tool::NAME).unwrap();
        assert_eq!(args.action, VideoGenAction::ListModels);
    }

    #[tokio::test]
    async fn list_models_uses_video_scope_and_hides_other_modalities() {
        use axum::{Json, Router, extract::Path as AxumPath, routing::get};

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
                            "minimax_h3/video_model.safetensors",
                            "krea2/krea2_turbo_fp8_scaled.safetensors"
                        ])),
                        "loras" => Json(json!([
                            "minimax_h3/turbo_lora.safetensors",
                            "krea2/darkbrush.safetensors",
                            "yue2/ar_lora.safetensors"
                        ])),
                        "checkpoints" => Json(json!(["yue2/yue2_3b.safetensors"])),
                        _ => Json(json!([])),
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(None, None, out_dir.path());
        let args: VideoGenArgs = crate::tools::parse_args(
            &json!({ "action": "list_models", "server_url": format!("http://{addr}") }),
            Tool::NAME,
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### minimax_h3/ (2)"), "got:\n{out}");
        assert!(
            out.contains("minimax_h3/video_model.safetensors"),
            "got:\n{out}"
        );
        assert!(
            out.contains("minimax_h3/turbo_lora.safetensors"),
            "got:\n{out}"
        );
        assert!(!out.contains("krea2/"), "image leaked:\n{out}");
        assert!(!out.contains("yue2/"), "audio leaked:\n{out}");
        assert!(
            out.contains("outside configured video prefixes hidden"),
            "got:\n{out}"
        );

        handle.abort();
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
                "/api/prompt",
                post(|| async { axum::Json(json!({ "prompt_id": "h3-prompt-1" })) }),
            )
            .route(
                "/api/history/h3-prompt-1",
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
                "/api/view",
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
                "/api/upload/image",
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
                "/api/prompt",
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
                "/api/history/h3-i2v-1",
                get(|| async { std::future::pending::<axum::Json<Value>>().await }),
            )
            .route(
                "/api/queue",
                post(|| async { axum::http::StatusCode::OK }).get(|| async {
                    axum::Json(json!({
                        "queue_running": [[0, "h3-i2v-1", {}, {}, []]],
                        "queue_pending": []
                    }))
                }),
            )
            .route(
                "/api/interrupt",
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

        // Cancelling the background task via the spawner stops it and signals ComfyUI /interrupt.
        assert!(spawner.cancel("bg-1"));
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

    #[tokio::test]
    async fn resolve_input_image_supports_video_output_dir() {
        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-vid-out-img"), None, out_dir.path());

        let frame_path = out_dir.path().join("clip_frame_last_12345.png");
        std::fs::write(&frame_path, b"\x89PNG\r\n\x1a\nfake").unwrap();

        // Bare filename and explicit path inside `video_output_dir` (e.g. from
        // `video_ops extract_frame`) resolve cleanly.
        let canon = dunce::canonicalize(&frame_path).unwrap();
        assert_eq!(
            resolve_input_image("clip_frame_last_12345.png", &ctx)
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
    async fn txt2vid_records_generated_video_without_capturing_last_frame() {
        use axum::{
            Router,
            routing::{get, post},
        };
        use std::sync::{Arc, Mutex};

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sub_srv = Arc::clone(&submitted_graphs);

        let app = Router::new()
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let sub = Arc::clone(&sub_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        let mut guard = sub.lock().unwrap();
                        guard.push(parsed["prompt"].clone());
                        axum::Json(json!({ "prompt_id": "h3-t2v-1" }))
                    }
                }),
            )
            .route(
                "/api/history/h3-t2v-1",
                get(|| async {
                    axum::Json(json!({
                        "h3-t2v-1": {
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
                                            "width": 1376
                                        }
                                    }]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-t2v-no-lf"), None, out_dir.path());

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "txt2vid",
            "prompt": "A boat glides across a misty harbor at dawn.",
            "seed": 11,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out = run_txt2vid(&args, &ctx).await.unwrap();
        let clip_vid = out_dir.path().join("MiniMax_H3_00001_.mp4");
        assert!(out.contains("Generated 1 video(s) via MiniMax H3"), "{out}");
        assert!(
            out.contains(&format!("video: {}", clip_vid.display())),
            "{out}"
        );
        assert!(!out.contains("last_frame:"), "{out}");
        assert!(clip_vid.is_file());

        let graphs = submitted_graphs.lock().unwrap();
        assert_eq!(graphs.len(), 1);
        let g = graphs[0].as_object().unwrap();
        assert!(!g.values().any(|v| v["class_type"] == "ImageFromBatch"));
        assert!(!g.values().any(|v| v["class_type"] == "SaveImage"));

        let canon_vid = dunce::canonicalize(&clip_vid).unwrap();
        assert_eq!(
            last_generated_video_file("sess-t2v-no-lf"),
            Some(canon_vid.clone())
        );
        let recorded = last_generated_video_entry_for_path("sess-t2v-no-lf", &canon_vid).unwrap();
        assert_eq!(recorded.width, Some(1376));
        assert_eq!(recorded.height, Some(768));
        assert_eq!(recorded.fps, Some(24.0));

        server.abort();
    }

    #[test]
    fn inherit_last_video_settings_respects_explicit_overrides() {
        let prev = LastGeneratedVideo {
            width: Some(1344),
            height: Some(768),
            fps: Some(30.0),
        };

        // Without explicit size or fps, inherits 1344x768 @ 30fps and snaps length to 17k+5.
        let args_inherit: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Continue smoothly.",
            "ref_videos": ["last_video"],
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
            "action": "ref2vid",
            "prompt": "Switch to portrait.",
            "ref_videos": ["last_video"],
            "aspect_ratio": "2:3",
            "fps": 24.0
        }))
        .unwrap();
        let mut p_override = resolve_video_params(&args_override).unwrap();
        inherit_last_video_settings(&args_override, &mut p_override, &prev).unwrap();
        assert_eq!(p_override.width, 768);
        assert_eq!(p_override.height, 1152);
        assert_eq!(p_override.fps, 24.0);
    }

    #[test]
    fn pick_ref2va_unet_prefers_prefixed_and_minimax_ref2va() {
        let unets = vec![
            "other/sdxl.safetensors".to_string(),
            "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
            "minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors".to_string(),
        ];
        assert_eq!(
            pick_ref2va_unet(&unets, &["minimax_h3/".to_string()]).as_deref(),
            Some("minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors")
        );
        assert_eq!(
            pick_ref2va_unet(&unets, &[]).as_deref(),
            Some("minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors")
        );

        // Returns None when only fl2va / non-ref models are installed.
        let fl_only =
            vec!["minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string()];
        assert_eq!(pick_ref2va_unet(&fl_only, &[]), None);
    }

    #[test]
    fn build_minimax_h3_ref_graph_wires_autogrow_keys() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "subject_definitions:\n<Subject 1> ...",
            "seed": 4242,
            "duration": 3.0,
            "ref_image_size": "max"
        }))
        .unwrap();
        let mut base = resolve_video_params(&args).unwrap();
        base.unet_name = "minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors".into();
        base.use_custom_size = true;

        let resolved = ResolvedRefVideo {
            base,
            ref_image_size: resolve_ref_image_size(&args.ref_image_size).unwrap(),
            ref_images: vec!["char.png".into(), "scene.png".into()],
            ref_videos: vec![
                RefVideoSlot {
                    server_filename: "clip1.mp4".into(),
                    include_audio: true,
                },
                RefVideoSlot {
                    server_filename: "silent_cam.mp4".into(),
                    include_audio: false,
                },
            ],
            ref_audios: vec!["voice.wav".into()],
        };

        let g = build_minimax_h3_ref_graph(&resolved);
        let obj = g.as_object().unwrap();

        let h3 = obj
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
            .unwrap();
        let inputs = h3["inputs"].as_object().unwrap();
        assert_eq!(inputs["width"], 1376);
        assert_eq!(inputs["height"], 768);
        assert_eq!(inputs["length"], 73);
        assert_eq!(inputs["ref_image_size"], "max");
        // Video & Audio VAEs are both wired so DiT reference latents are encoded.
        assert_eq!(inputs["vae"], json!(["3", 0]));
        assert_eq!(inputs["audio_vae"], json!(["4", 0]));

        // Verified COMFY_AUTOGROW_V3 dotted keys:
        assert!(inputs.contains_key("ref_images.ref_image_0"));
        assert!(inputs.contains_key("ref_images.ref_image_1"));
        assert!(inputs.contains_key("ref_videos.ref_video_0"));
        assert!(inputs.contains_key("ref_videos.ref_video_1"));
        // Only video 0 has `include_audio: true`, so only `ref_video_audio_0` is wired.
        assert!(inputs.contains_key("ref_video_audios.ref_video_audio_0"));
        assert!(!inputs.contains_key("ref_video_audios.ref_video_audio_1"));
        assert!(inputs.contains_key("ref_audios.ref_audio_0"));

        // Verify LoadImage / LoadVideo / GetVideoComponents / LoadAudio counts.
        let count = |ct: &str| {
            obj.values()
                .filter(|v| v["class_type"].as_str() == Some(ct))
                .count()
        };
        assert_eq!(count("LoadImage"), 2);
        assert_eq!(count("LoadVideo"), 2);
        assert_eq!(count("GetVideoComponents"), 2);
        assert_eq!(count("LoadAudio"), 1);
        assert_eq!(count("SaveVideo"), 1);
        assert_eq!(count("ImageFromBatch"), 0);
        assert_eq!(count("SaveImage"), 0);

        // Verify ordinal reference mapping matches MiniMaxH3ReferenceToVideo's order.
        let mut binding_text = String::new();
        format_ref_bindings(&mut binding_text, &resolved);
        assert!(
            binding_text.contains("<Picture 1>: char.png"),
            "{binding_text}"
        );
        assert!(
            binding_text.contains("<Picture 2>: scene.png"),
            "{binding_text}"
        );
        assert!(
            binding_text.contains("<Video 1>: clip1.mp4 (soundtrack -> <Audio 1>)"),
            "{binding_text}"
        );
        assert!(
            binding_text.contains("<Video 2>: silent_cam.mp4 (video only)"),
            "{binding_text}"
        );
        assert!(
            binding_text.contains("<Audio 2>: voice.wav"),
            "{binding_text}"
        );
    }

    #[test]
    fn build_motion_chain_graph_wires_motion_context_chain() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "a neon cyberpunk street",
            "prompts": ["action A", "action B", "action C"],
            "chain_folder": "h3_context",
            "seed": 42,
            "segments": 3,
            "duration": 3.0,
            "ref_image_size": "match"
        }))
        .unwrap();
        let mut resolved = resolve_motion_chain_params(&args).unwrap();
        resolved.ref_images = vec!["char.png".into(), "scene.png".into()];

        let id_of = |obj: &serde_json::Map<String, Value>, ct: &str| -> String {
            obj.keys()
                .find(|k| obj[*k]["class_type"] == ct)
                .unwrap()
                .clone()
        };

        // First clip (clip_index 0): loads nothing, saves clip 1, not the last.
        let g = build_motion_chain_graph(&resolved, 0);
        let obj = g.as_object().unwrap();

        let load_id = id_of(obj, "MiniMaxH3MotionContextLoadLatent");
        assert_eq!(obj[&load_id]["inputs"]["clip_index"], 0);
        assert_eq!(obj[&load_id]["inputs"]["latent_path"], "h3_context");

        let save_id = id_of(obj, "MiniMaxH3MotionContextSaveLatent");
        assert_eq!(obj[&save_id]["inputs"]["clip_index"], 1);
        assert_eq!(
            obj[&save_id]["inputs"]["filename_prefix"],
            "h3_context/clip"
        );

        let mc_id = id_of(obj, "MiniMaxH3MotionContext");
        let mc_in = obj[&mc_id]["inputs"].as_object().unwrap();
        assert_eq!(mc_in["context_latent"], json!([load_id, 0]));
        assert_eq!(mc_in["context_length"], json!("22"));
        assert_eq!(mc_in["geiru_drop"], false);

        // Per-clip prompt: clip 0 uses prompts[0].
        let h3_id = id_of(obj, "MiniMaxH3ReferenceToVideo");
        assert_eq!(obj[&h3_id]["inputs"]["prompt"], json!("action A"));

        // Sparse hold carries Motion Context's trim_frames as hold_frames.
        let hold_id = id_of(obj, "MiniMaxH3SparseHold");
        assert_eq!(obj[&hold_id]["inputs"]["hold_frames"], json!([mc_id, 1]));

        // Two samplers: main (latent_image = MC held latent) and refine
        // (latent_image = main output, sigmas = StartNoise).
        let samplers: Vec<&Value> = obj
            .values()
            .filter(|v| v["class_type"] == "SamplerCustomAdvanced")
            .collect();
        assert_eq!(samplers.len(), 2);
        let main_id = obj
            .keys()
            .find(|k| {
                obj[*k]["class_type"] == "SamplerCustomAdvanced"
                    && obj[*k]["inputs"]["latent_image"] == json!([mc_id, 2])
            })
            .unwrap()
            .clone();
        let startnoise_id = id_of(obj, "MiniMaxH3StartNoise");
        let refine = samplers
            .iter()
            .find(|v| v["inputs"]["sigmas"] == json!([startnoise_id, 0]))
            .unwrap();
        assert_eq!(refine["inputs"]["latent_image"], json!([main_id, 0]));

        // ConcatAV: refined video + original (main) audio.
        let concat_id = id_of(obj, "LTXVConcatAVLatent");
        let concat_in = obj[&concat_id]["inputs"].as_object().unwrap();
        let sep_ids: Vec<String> = obj
            .keys()
            .filter(|k| obj[*k]["class_type"] == "LTXVSeparateAVLatent")
            .cloned()
            .collect();
        assert_eq!(sep_ids.len(), 2);
        let sep_main = sep_ids
            .iter()
            .find(|k| obj[*k]["inputs"]["av_latent"] == json!([main_id, 0]))
            .unwrap();
        let sep_refined = sep_ids
            .iter()
            .find(|k| k.as_str() != sep_main.as_str())
            .unwrap();
        assert_eq!(concat_in["video_latent"], json!([sep_refined.clone(), 0]));
        assert_eq!(concat_in["audio_latent"], json!([sep_main.clone(), 1]));

        // Trim: not the last clip, so last_clip is false.
        let trim_id = id_of(obj, "MiniMaxH3MotionContextTrim");
        assert_eq!(obj[&trim_id]["inputs"]["last_clip"], false);

        // SaveVideo filename carries the clip ordinal.
        let save_video_id = id_of(obj, "SaveVideo");
        let prefix = obj[&save_video_id]["inputs"]["filename_prefix"]
            .as_str()
            .unwrap();
        assert!(prefix.ends_with("_c01"), "{prefix}");

        // Last clip (clip_index 2 of 3): last_clip is true, saves clip 3.
        let g_last = build_motion_chain_graph(&resolved, 2);
        let obj_last = g_last.as_object().unwrap();
        let trim_last = id_of(obj_last, "MiniMaxH3MotionContextTrim");
        assert_eq!(obj_last[&trim_last]["inputs"]["last_clip"], true);
        let save_last = id_of(obj_last, "MiniMaxH3MotionContextSaveLatent");
        assert_eq!(obj_last[&save_last]["inputs"]["clip_index"], 3);

        // Per-clip prompt: last clip uses prompts[2].
        let h3_last = id_of(obj_last, "MiniMaxH3ReferenceToVideo");
        assert_eq!(obj_last[&h3_last]["inputs"]["prompt"], json!("action C"));
    }

    #[test]
    fn resolve_motion_chain_params_validates_ranges() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "segments": 0
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&args).is_err());

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "context_length": 100
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&args).is_err());

        // prompts length must match segments
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "segments": 3,
            "prompts": ["a", "b"]
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&args).is_err());

        // explicit prompts matching segments are used verbatim
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "segments": 2,
            "prompts": ["a", "b"]
        }))
        .unwrap();
        let ok2 = resolve_motion_chain_params(&args).unwrap();
        assert_eq!(ok2.prompts, vec!["a".to_string(), "b".to_string()]);

        // motion_chain allows an empty prompt when prompts is provided
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "",
            "segments": 2,
            "prompts": ["a", "b"]
        }))
        .unwrap();
        let ok3 = resolve_motion_chain_params(&args).unwrap();
        assert_eq!(ok3.prompts, vec!["a".to_string(), "b".to_string()]);

        // default: single prompt broadcasts to every segment
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x"
        }))
        .unwrap();
        let ok = resolve_motion_chain_params(&args).unwrap();
        assert_eq!(ok.segments, 5);
        assert_eq!(ok.context_length, 22);
        assert_eq!(ok.audio_context_length, 18);
        assert_eq!(ok.sound_release, 12);
        assert_eq!(ok.refine_steps, 4);
        assert_eq!(ok.start_noise, 63.0);
        assert_eq!(ok.dense_after, 12);
        assert!(
            ok.chain_folder.starts_with("h3_context/"),
            "{}",
            ok.chain_folder
        );
        assert!(!ok.geiru_drop);
        assert_eq!(ok.prompts.len(), 5);
        assert!(ok.prompts.iter().all(|p| p == "x"));
        assert_eq!(ok.segment_loras.len(), 5);
        assert!(ok.segment_loras.iter().all(Vec::is_empty));
    }

    #[test]
    fn motion_chain_validates_prompts_chain_folder_and_segment_loras() {
        // Non-motion_chain actions must still reject empty prompt even if prompts is passed.
        for action in ["txt2vid", "img2vid", "ref2vid"] {
            let args: VideoGenArgs = serde_json::from_value(json!({
                "action": action,
                "prompt": "",
                "prompts": ["ignored"]
            }))
            .unwrap();
            assert!(
                resolve_video_params(&args).is_err(),
                "{action} should reject empty prompt even when prompts is present"
            );
        }

        // Blank entries in prompts are rejected and valid entries are trimmed.
        let blank_prompt: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "",
            "segments": 2,
            "prompts": ["first clip", "   "]
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&blank_prompt).is_err());

        let trimmed_prompt: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "",
            "segments": 2,
            "prompts": ["  cyberpunk alley  ", "  rooftop jump "]
        }))
        .unwrap();
        let resolved_trimmed = resolve_motion_chain_params(&trimmed_prompt).unwrap();
        assert_eq!(
            resolved_trimmed.prompts,
            vec!["cyberpunk alley".to_string(), "rooftop jump".to_string()]
        );
        assert!(
            resolved_trimmed
                .base
                .filename_prefix
                .contains("cyberpunk_alley"),
            "expected filename_prefix to derive from prompts[0]: {}",
            resolved_trimmed.base.filename_prefix
        );

        // chain_folder validation.
        for bad in [
            "/abs/path",
            "../escape",
            "ok/../escape",
            "a//b",
            "./rel",
            "foo\\bar",
            "///",
            "bad\0name",
        ] {
            assert!(
                resolve_chain_folder(bad, "test").is_err(),
                "expected chain_folder `{bad}` to be rejected"
            );
        }
        assert_eq!(
            resolve_chain_folder("my_chain/", "test").unwrap(),
            "my_chain"
        );
        assert_eq!(
            resolve_chain_folder("team/run_1", "test").unwrap(),
            "team/run_1"
        );

        // segment_loras length mismatch is rejected.
        let bad_seg_loras: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "scene",
            "segments": 3,
            "segment_loras": [[], [{"name": "a.safetensors"}]]
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&bad_seg_loras).is_err());
    }

    #[test]
    fn build_motion_chain_graph_wires_per_segment_loras_and_triggers() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "base scene",
            "prompts": ["clip one", "clip two", "clip three"],
            "segments": 3,
            "turbo": true,
            "loras": [{"name": "global_char.safetensors", "strength": 0.8, "trigger": "CHAR_TRIG"}],
            "segment_loras": [
                [{"name": "seg0_walk.safetensors", "strength": 0.6, "trigger": "WALK_TRIG"}],
                [],
                [
                    {"name": "seg2_fx.safetensors", "strength": 0.7, "trigger": "FX_TRIG"},
                    {"name": "seg2_cam.safetensors"}
                ]
            ]
        }))
        .unwrap();
        let resolved = resolve_motion_chain_params(&args).unwrap();

        let extract_loras = |clip_index: u32| -> (Vec<(String, f64)>, String) {
            let g = build_motion_chain_graph(&resolved, clip_index);
            let obj = g.as_object().unwrap();
            let h3_id = obj
                .keys()
                .find(|k| obj[*k]["class_type"] == "MiniMaxH3ReferenceToVideo")
                .unwrap();
            let prompt = obj[h3_id]["inputs"]["prompt"].as_str().unwrap().to_string();

            // Walk LoraLoaderModelOnly chain from MiniMaxChunkFeedForward back to UNETLoader.
            let chunk_id = obj
                .keys()
                .find(|k| obj[*k]["class_type"] == "MiniMaxChunkFeedForward")
                .unwrap();
            let mut cur = obj[chunk_id]["inputs"]["model"][0].as_str().unwrap();
            let mut chain = Vec::new();
            while obj[cur]["class_type"] == "LoraLoaderModelOnly" {
                let inputs = &obj[cur]["inputs"];
                chain.push((
                    inputs["lora_name"].as_str().unwrap().to_string(),
                    inputs["strength_model"].as_f64().unwrap(),
                ));
                cur = inputs["model"][0].as_str().unwrap();
            }
            assert_eq!(obj[cur]["class_type"], "UNETLoader");
            chain.reverse();
            (chain, prompt)
        };

        let (loras0, prompt0) = extract_loras(0);
        assert_eq!(
            loras0,
            vec![
                (DEFAULT_TURBO_LORA.to_string(), DEFAULT_TURBO_STRENGTH),
                ("global_char.safetensors".to_string(), 0.8),
                ("seg0_walk.safetensors".to_string(), 0.6),
            ]
        );
        assert_eq!(prompt0, "clip one, CHAR_TRIG, WALK_TRIG");

        let (loras1, prompt1) = extract_loras(1);
        assert_eq!(
            loras1,
            vec![
                (DEFAULT_TURBO_LORA.to_string(), DEFAULT_TURBO_STRENGTH),
                ("global_char.safetensors".to_string(), 0.8),
            ]
        );
        assert_eq!(prompt1, "clip two, CHAR_TRIG");

        let (loras2, prompt2) = extract_loras(2);
        assert_eq!(
            loras2,
            vec![
                (DEFAULT_TURBO_LORA.to_string(), DEFAULT_TURBO_STRENGTH),
                ("global_char.safetensors".to_string(), 0.8),
                ("seg2_fx.safetensors".to_string(), 0.7),
                ("seg2_cam.safetensors".to_string(), DEFAULT_LORA_STRENGTH),
            ]
        );
        assert_eq!(prompt2, "clip three, CHAR_TRIG, FX_TRIG");
    }

    #[test]
    fn motion_chain_formats_download_errors_and_partial_failures_without_misnumbering() {
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "scene",
            "segments": 3,
            "chain_folder": "test_chain",
            "segment_loras": [[], [{"name": "mid.safetensors", "strength": 0.5}], []]
        }))
        .unwrap();
        let resolved = resolve_motion_chain_params(&args).unwrap();
        let base = Url::parse("http://127.0.0.1:8188/").unwrap();

        let outcomes = vec![
            MotionChainClipOutcome {
                clip_index: 0,
                seed: 10,
                media: vec![SavedMedia {
                    node_id: "10".into(),
                    filename: "c01.mp4".into(),
                    subfolder: "".into(),
                    typ: "output".into(),
                    local_path: Some(PathBuf::from("/tmp/c01.mp4")),
                    download_error: None,
                    metadata: None,
                    registry_id: None,
                }],
            },
            MotionChainClipOutcome {
                clip_index: 1,
                seed: 11,
                media: vec![SavedMedia {
                    node_id: "10".into(),
                    filename: "c02.mp4".into(),
                    subfolder: "".into(),
                    typ: "output".into(),
                    local_path: None,
                    download_error: Some("connection reset".into()),
                    metadata: None,
                    registry_id: None,
                }],
            },
            MotionChainClipOutcome {
                clip_index: 2,
                seed: 12,
                media: vec![SavedMedia {
                    node_id: "10".into(),
                    filename: "c03.mp4".into(),
                    subfolder: "".into(),
                    typ: "output".into(),
                    local_path: Some(PathBuf::from("/tmp/c03.mp4")),
                    download_error: None,
                    metadata: None,
                    registry_id: None,
                }],
            },
        ];

        let rendered = format_motion_chain_result(&base, &resolved, &outcomes);
        assert!(
            rendered.contains("with download errors (2/3 saved locally"),
            "{rendered}"
        );
        assert!(rendered.contains("clip 1 (seed=10):"), "{rendered}");
        assert!(rendered.contains("/tmp/c01.mp4"), "{rendered}");
        assert!(
            rendered.contains("clip 2 (seed=11, segment_loras=[mid.safetensors@0.5]):"),
            "{rendered}"
        );
        assert!(rendered.contains("reason: connection reset"), "{rendered}");
        assert!(
            rendered.contains("view: http://127.0.0.1:8188/api/view?"),
            "{rendered}"
        );
        assert!(rendered.contains("clip 3 (seed=12):"), "{rendered}");
        assert!(rendered.contains("/tmp/c03.mp4"), "{rendered}");

        let partial = format_motion_chain_partial_error(
            anyhow::anyhow!("timeout"),
            &resolved,
            2,
            &outcomes[..2],
        )
        .to_string();
        assert!(
            partial.contains("clip 3/3 (chain folder `test_chain`): timeout"),
            "{partial}"
        );
        assert!(partial.contains("clip 1: /tmp/c01.mp4"), "{partial}");
        assert!(
            partial.contains("clip 2: c02.mp4 (download failed: connection reset)"),
            "{partial}"
        );
    }

    #[tokio::test]
    async fn run_motion_chain_foreground_chains_clips_and_registers_all_in_video_registry() {
        use axum::{
            Router,
            extract::Path as AxumPath,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let prompt_seq = Arc::new(AtomicUsize::new(0));
        let graphs_srv = Arc::clone(&submitted_graphs);
        let seq_srv = Arc::clone(&prompt_seq);
        let graphs_hist = Arc::clone(&submitted_graphs);

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(|_body: axum::body::Bytes| async {
                    axum::Json(json!({
                        "name": "uploaded_ref.png",
                        "subfolder": "",
                        "type": "input"
                    }))
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let graphs = Arc::clone(&graphs_srv);
                    let seq = Arc::clone(&seq_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        graphs.lock().unwrap().push(parsed["prompt"].clone());
                        let n = seq.fetch_add(1, Ordering::SeqCst) + 1;
                        axum::Json(json!({ "prompt_id": format!("mc-fg-{n}") }))
                    }
                }),
            )
            .route(
                "/api/history/{pid}",
                get(move |AxumPath(pid): AxumPath<String>| {
                    let graphs = Arc::clone(&graphs_hist);
                    async move {
                        let idx: usize = pid.trim_start_matches("mc-fg-").parse().unwrap();
                        let save_node_id = {
                            let gs = graphs.lock().unwrap();
                            find_node_id_by_class(&gs[idx - 1], "SaveVideo").unwrap()
                        };
                        axum::Json(json!({
                            pid: {
                                "outputs": {
                                    save_node_id: {
                                        "animated": [true],
                                        "images": [{
                                            "filename": format!("chain_c{idx:02}.mp4"),
                                            "subfolder": "video",
                                            "type": "output"
                                        }]
                                    }
                                }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/api/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let src_dir = tempfile::tempdir().unwrap();
        std::fs::write(src_dir.path().join("ref.png"), b"\x89PNG\r\n\x1a\nfake").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let sid = "sess-mc-fg-all-clips";
        let mut ctx = test_video_ctx(Some(sid), None, out_dir.path());
        ctx.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "",
            "prompts": ["step one", "step two", "step three"],
            "segments": 3,
            "seed": 100,
            "chain_folder": "test_fg_chain",
            "ref_images": ["ref.png"],
            "unet_name": "minimax_h3_ref2va.safetensors",
            "segment_loras": [
                [{"name": "seg0.safetensors", "strength": 0.6, "trigger": "TRIG0"}],
                [],
                [{"name": "seg2.safetensors", "strength": 0.8, "trigger": "TRIG2"}]
            ],
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let rendered = run_motion_chain(&args, &ctx).await.unwrap();
        assert!(
            rendered.contains("Generated 3 motion-chain clips"),
            "{rendered}"
        );
        assert!(rendered.contains("chain_c01.mp4"), "{rendered}");
        assert!(rendered.contains("chain_c02.mp4"), "{rendered}");
        assert!(rendered.contains("chain_c03.mp4"), "{rendered}");

        // Verify submitted graphs progressed clip_index, seeds, prompts, and last_clip.
        let graphs = submitted_graphs.lock().unwrap().clone();
        assert_eq!(graphs.len(), 3);
        let expected_prompts = ["step one, TRIG0", "step two", "step three, TRIG2"];
        for (i, g) in graphs.iter().enumerate() {
            let obj = g.as_object().unwrap();
            let load = obj
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3MotionContextLoadLatent")
                .unwrap();
            assert_eq!(load["inputs"]["clip_index"], i);
            let save = obj
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3MotionContextSaveLatent")
                .unwrap();
            assert_eq!(save["inputs"]["clip_index"], i + 1);
            let trim = obj
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3MotionContextTrim")
                .unwrap();
            assert_eq!(trim["inputs"]["last_clip"], i == 2);
            let noise = obj
                .values()
                .find(|v| v["class_type"] == "RandomNoise")
                .unwrap();
            assert_eq!(noise["inputs"]["noise_seed"], 100 + i as u64);
            let h3 = obj
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
                .unwrap();
            assert_eq!(h3["inputs"]["prompt"], expected_prompts[i]);
        }

        // All 3 clips must be registered in chronological order for auto-stitch and v#N handles.
        let registered = session_generated_video_files(sid);
        let expected_paths: Vec<PathBuf> = (1..=3)
            .map(|i| {
                dunce::canonicalize(out_dir.path().join(format!("chain_c{i:02}.mp4"))).unwrap()
            })
            .collect();
        assert_eq!(registered, expected_paths);
        assert_eq!(
            last_generated_video_file(sid).as_deref(),
            Some(expected_paths[2].as_path())
        );
        let entries = crate::video_registry::list_session_videos(sid);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].parent_id, None);
        assert_eq!(entries[1].parent_id, Some(entries[0].id));
        assert_eq!(entries[2].parent_id, Some(entries[1].id));

        server.abort();
    }

    #[tokio::test]
    async fn run_motion_chain_reports_partial_clips_and_preserves_registry_on_mid_chain_error() {
        use axum::{
            Router,
            extract::Path as AxumPath,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let prompt_seq = Arc::new(AtomicUsize::new(0));
        let graphs_srv = Arc::clone(&submitted_graphs);
        let seq_srv = Arc::clone(&prompt_seq);
        let graphs_hist = Arc::clone(&submitted_graphs);

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(|_body: axum::body::Bytes| async {
                    axum::Json(json!({
                        "name": "uploaded_ref.png",
                        "subfolder": "",
                        "type": "input"
                    }))
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let graphs = Arc::clone(&graphs_srv);
                    let seq = Arc::clone(&seq_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        graphs.lock().unwrap().push(parsed["prompt"].clone());
                        let n = seq.fetch_add(1, Ordering::SeqCst) + 1;
                        axum::Json(json!({ "prompt_id": format!("mc-err-{n}") }))
                    }
                }),
            )
            .route(
                "/api/history/{pid}",
                get(move |AxumPath(pid): AxumPath<String>| {
                    let graphs = Arc::clone(&graphs_hist);
                    async move {
                        if pid == "mc-err-1" {
                            let save_node_id = {
                                let gs = graphs.lock().unwrap();
                                find_node_id_by_class(&gs[0], "SaveVideo").unwrap()
                            };
                            axum::Json(json!({
                                pid: {
                                    "outputs": {
                                        save_node_id: {
                                            "animated": [true],
                                            "images": [{
                                                "filename": "partial_c01.mp4",
                                                "subfolder": "video",
                                                "type": "output"
                                            }]
                                        }
                                    }
                                }
                            }))
                        } else {
                            axum::Json(json!({
                                pid: {
                                    "status": {
                                        "status_str": "error",
                                        "completed": false,
                                        "messages": [[
                                            "execution_error",
                                            { "node_type": "SamplerCustomAdvanced", "exception_message": "OOM on clip 2" }
                                        ]]
                                    }
                                }
                            }))
                        }
                    }
                }),
            )
            .route(
                "/api/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let src_dir = tempfile::tempdir().unwrap();
        std::fs::write(src_dir.path().join("ref.png"), b"\x89PNG\r\n\x1a\nfake").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let sid = "sess-mc-partial-err";
        let mut ctx = test_video_ctx(Some(sid), None, out_dir.path());
        ctx.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "city night",
            "segments": 3,
            "chain_folder": "test_partial",
            "ref_images": ["ref.png"],
            "unet_name": "minimax_h3_ref2va.safetensors",
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let err = run_motion_chain(&args, &ctx).await.unwrap_err().to_string();
        assert!(
            err.contains("Motion chain failed on clip 2/3 (chain folder `test_partial`)"),
            "{err}"
        );
        assert!(err.contains("OOM on clip 2"), "{err}");
        assert!(err.contains("clip 1:"), "{err}");
        assert!(err.contains("partial_c01.mp4"), "{err}");

        let expected_c1 = dunce::canonicalize(out_dir.path().join("partial_c01.mp4")).unwrap();
        assert_eq!(session_generated_video_files(sid), vec![expected_c1]);

        server.abort();
    }

    #[tokio::test]
    async fn run_motion_chain_background_updates_external_key_and_cancels_active_clip() {
        use crate::engine::BackgroundTaskSpawner;
        use axum::{
            Router,
            extract::Path as AxumPath,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        async fn spawn_chain_server(
            prefix: &'static str,
            clip2_polling: Arc<tokio::sync::Notify>,
            interrupted_ids: Arc<Mutex<Vec<String>>>,
        ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
            let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
            let prompt_seq = Arc::new(AtomicUsize::new(0));
            let graphs_srv = Arc::clone(&submitted_graphs);
            let seq_srv = Arc::clone(&prompt_seq);
            let graphs_hist = Arc::clone(&submitted_graphs);
            let clip2_pid = format!("{prefix}-2");
            let clip2_pid_queue = clip2_pid.clone();

            let app = Router::new()
                .route(
                    "/api/upload/image",
                    post(|_body: axum::body::Bytes| async {
                        axum::Json(json!({
                            "name": "uploaded_ref.png",
                            "subfolder": "",
                            "type": "input"
                        }))
                    }),
                )
                .route(
                    "/api/prompt",
                    post(move |body: String| {
                        let graphs = Arc::clone(&graphs_srv);
                        let seq = Arc::clone(&seq_srv);
                        async move {
                            let parsed: Value = serde_json::from_str(&body).unwrap();
                            graphs.lock().unwrap().push(parsed["prompt"].clone());
                            let n = seq.fetch_add(1, Ordering::SeqCst) + 1;
                            axum::Json(json!({ "prompt_id": format!("{prefix}-{n}") }))
                        }
                    }),
                )
                .route(
                    "/api/history/{pid}",
                    get(move |AxumPath(pid): AxumPath<String>| {
                        let graphs = Arc::clone(&graphs_hist);
                        let notify = Arc::clone(&clip2_polling);
                        let clip2_pid = clip2_pid.clone();
                        async move {
                            if pid == clip2_pid {
                                notify.notify_one();
                                std::future::pending::<axum::Json<Value>>().await
                            } else {
                                let save_node_id = {
                                    let gs = graphs.lock().unwrap();
                                    find_node_id_by_class(&gs[0], "SaveVideo").unwrap()
                                };
                                axum::Json(json!({
                                    pid: {
                                        "outputs": {
                                            save_node_id: {
                                                "animated": [true],
                                                "images": [{
                                                    "filename": format!("{prefix}_c01.mp4"),
                                                    "subfolder": "video",
                                                    "type": "output"
                                                }]
                                            }
                                        }
                                    }
                                }))
                            }
                        }
                    }),
                )
                .route(
                    "/api/view",
                    get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
                )
                .route(
                    "/api/queue",
                    post(|_body: axum::body::Bytes| async { axum::http::StatusCode::OK }).get(
                        move || {
                            let pid = clip2_pid_queue.clone();
                            async move {
                                axum::Json(json!({
                                    "queue_running": [[0, pid, {}, {}, []]],
                                    "queue_pending": []
                                }))
                            }
                        },
                    ),
                )
                .route(
                    "/api/interrupt",
                    post(move |body: String| {
                        let ids = Arc::clone(&interrupted_ids);
                        async move {
                            if let Ok(parsed) = serde_json::from_str::<Value>(&body)
                                && let Some(pid) = parsed["prompt_id"].as_str()
                            {
                                ids.lock().unwrap().push(pid.to_string());
                            }
                            axum::http::StatusCode::OK
                        }
                    }),
                );

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            (addr, handle)
        }

        let src_dir = tempfile::tempdir().unwrap();
        std::fs::write(src_dir.path().join("ref.png"), b"\x89PNG\r\n\x1a\nfake").unwrap();

        // 1) `/jobs` cancel while clip 2 is active interrupts clip 2 and preserves clip 1 in registry.
        let clip2_notify = Arc::new(tokio::sync::Notify::new());
        let interrupted = Arc::new(Mutex::new(Vec::new()));
        let (addr1, server1) =
            spawn_chain_server("mc-bg", Arc::clone(&clip2_notify), Arc::clone(&interrupted)).await;

        let out_dir1 = tempfile::tempdir().unwrap();
        let (spawner1, _rx1) = BackgroundTaskSpawner::new();
        let sid1 = "sess-mc-bg-cancel";
        let mut ctx1 = test_video_ctx(Some(sid1), Some(spawner1.clone()), out_dir1.path());
        ctx1.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args1: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "ocean waves",
            "segments": 3,
            "ref_images": ["ref.png"],
            "unet_name": "minimax_h3_ref2va.safetensors",
            "server_url": format!("http://{addr1}")
        }))
        .unwrap();

        let ack1 = run_motion_chain(&args1, &ctx1).await.unwrap();
        assert!(ack1.contains("first prompt_id=mc-bg-1"), "{ack1}");

        tokio::time::timeout(Duration::from_secs(5), clip2_notify.notified())
            .await
            .expect("clip 2 should start polling");

        assert!(spawner1.cancel("bg-1"));
        assert_eq!(spawner1.active_count(), 0);

        for _ in 0..50 {
            if !interrupted.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(*interrupted.lock().unwrap(), vec!["mc-bg-2".to_string()]);
        let expected_c1 = dunce::canonicalize(out_dir1.path().join("mc-bg_c01.mp4")).unwrap();
        assert_eq!(session_generated_video_files(sid1), vec![expected_c1]);
        server1.abort();

        // 2) `comfyui interrupt` (`cancel_by_external_key_without_hook`) matches updated clip 2 key.
        let clip2_notify2 = Arc::new(tokio::sync::Notify::new());
        let interrupted2 = Arc::new(Mutex::new(Vec::new()));
        let (addr2, server2) = spawn_chain_server(
            "mc-ext",
            Arc::clone(&clip2_notify2),
            Arc::clone(&interrupted2),
        )
        .await;

        let out_dir2 = tempfile::tempdir().unwrap();
        let (spawner2, _rx2) = BackgroundTaskSpawner::new();
        let sid2 = "sess-mc-bg-ext-key";
        let mut ctx2 = test_video_ctx(Some(sid2), Some(spawner2.clone()), out_dir2.path());
        ctx2.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args2: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "forest rain",
            "segments": 3,
            "ref_images": ["ref.png"],
            "unet_name": "minimax_h3_ref2va.safetensors",
            "server_url": format!("http://{addr2}")
        }))
        .unwrap();

        let _ack2 = run_motion_chain(&args2, &ctx2).await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), clip2_notify2.notified())
            .await
            .expect("clip 2 should start polling");

        let base2 = Url::parse(&format!("http://{addr2}/")).unwrap();
        let stale_key = comfy_task_key(&base2, "mc-ext-1");
        let active_key = comfy_task_key(&base2, "mc-ext-2");
        assert!(
            spawner2
                .cancel_by_external_key_without_hook(|k| k == stale_key)
                .is_empty()
        );
        assert_eq!(
            spawner2.cancel_by_external_key_without_hook(|k| k == active_key),
            vec!["bg-1".to_string()]
        );
        assert_eq!(spawner2.active_count(), 0);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(interrupted2.lock().unwrap().is_empty());
        let expected_ext_c1 = dunce::canonicalize(out_dir2.path().join("mc-ext_c01.mp4")).unwrap();
        assert_eq!(session_generated_video_files(sid2), vec![expected_ext_c1]);

        server2.abort();
    }

    #[test]
    fn motion_chain_loop_close_validates_params_and_alias() {
        // `loop` alias deserializes into `loop_close`.
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "orbiting lantern",
            "segments": 3,
            "loop": true
        }))
        .unwrap();
        let resolved = resolve_motion_chain_params(&args).unwrap();
        assert!(resolved.loop_close);
        assert_eq!(resolved.loop_frames, 5);
        assert!(!resolved.loop_use_fl2va);
        assert_eq!(resolved.loop_fl2va_unet_name, DEFAULT_UNET);

        // `loop_close=true` requires segments >= 2.
        let bad_segs: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "segments": 1,
            "loop_close": true
        }))
        .unwrap();
        let err = resolve_motion_chain_params(&bad_segs)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("at least 2 `segments`"), "{err}");

        // Invalid `loop_frames` rejected.
        for bad in [0u32, 2, 10, 17, 73] {
            let bad_lf: VideoGenArgs = serde_json::from_value(json!({
                "action": "motion_chain",
                "prompt": "x",
                "segments": 3,
                "loop_close": true,
                "loop_frames": bad
            }))
            .unwrap();
            assert!(
                resolve_motion_chain_params(&bad_lf).is_err(),
                "expected loop_frames={bad} to fail"
            );
        }

        // Valid `loop_frames` values accepted (with sufficient clip length).
        for good in [1u32, 5, 22, 39, 56] {
            let ok_lf: VideoGenArgs = serde_json::from_value(json!({
                "action": "motion_chain",
                "prompt": "x",
                "segments": 3,
                "length": 124,
                "context_length": 22,
                "loop_close": true,
                "loop_frames": good
            }))
            .unwrap();
            let r = resolve_motion_chain_params(&ok_lf).unwrap();
            assert_eq!(r.loop_frames, good);
        }

        // Clip length must exceed context_length + loop_frames (+ 17 when geiru_drop).
        let too_short: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "segments": 3,
            "length": 39,
            "context_length": 22,
            "loop_close": true,
            "loop_frames": 22
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&too_short).is_err());

        let too_short_geiru: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "x",
            "segments": 3,
            "length": 56,
            "context_length": 22,
            "geiru_drop": true,
            "loop_close": true,
            "loop_frames": 22
        }))
        .unwrap();
        assert!(resolve_motion_chain_params(&too_short_geiru).is_err());
    }

    #[test]
    fn build_motion_chain_graph_wires_loop_close_ref2va_and_fl2va() {
        let id_of = |obj: &serde_json::Map<String, Value>, ct: &str| -> String {
            obj.keys()
                .find(|k| obj[*k]["class_type"] == ct)
                .unwrap_or_else(|| panic!("missing class_type `{ct}` in graph"))
                .clone()
        };

        // 1. Default ref2va closing clip with 5-frame + audio guide.
        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "spinning carousel",
            "segments": 3,
            "length": 124,
            "fps": 24.0,
            "context_length": 22,
            "loop_close": true,
            "loop_frames": 5
        }))
        .unwrap();
        let mut resolved = resolve_motion_chain_params(&args).unwrap();
        resolved.base.unet_name = "minimax_h3_ref2va.safetensors".into();
        resolved.ref_images = vec!["char.png".into()];
        resolved.loop_target = Some(LoopCloseTarget {
            server_filename: "clip1_loop.mp4".into(),
            has_audio: true,
        });

        // Non-final clips (0 and 1) must NOT include loop-closing guide or trim nodes.
        for non_final in [0u32, 1] {
            let g = build_motion_chain_graph(&resolved, non_final);
            let obj = g.as_object().unwrap();
            assert!(!obj.values().any(|v| v["class_type"] == "MiniMaxH3AddGuide"));
            assert!(!obj.values().any(|v| v["class_type"] == "LoadVideo"));
            assert!(!obj.values().any(|v| v["class_type"] == "TrimAudioDuration"));
        }

        // Final clip (2): ref2va UNET + LoadVideo -> GetVideoComponents -> ImageFromBatch(5)
        // -> MiniMaxH3AddGuide(frame_idx=-5, with audio) -> MiniMaxH3MotionContext
        // -> MotionContextTrim -> ImageFromBatch(97) + TrimAudioDuration(97/24) -> CreateVideo.
        let g_last = build_motion_chain_graph(&resolved, 2);
        let obj = g_last.as_object().unwrap();
        let unet_id = id_of(obj, "UNETLoader");
        assert_eq!(
            obj[&unet_id]["inputs"]["unet_name"],
            "minimax_h3_ref2va.safetensors"
        );
        let load_vid_id = id_of(obj, "LoadVideo");
        assert_eq!(obj[&load_vid_id]["inputs"]["file"], "clip1_loop.mp4");
        let comp_id = id_of(obj, "GetVideoComponents");
        assert_eq!(obj[&comp_id]["inputs"]["video"], json!([load_vid_id, 0]));

        let guide_id = id_of(obj, "MiniMaxH3AddGuide");
        let h3_id = id_of(obj, "MiniMaxH3ReferenceToVideo");
        let guide_in = obj[&guide_id]["inputs"].as_object().unwrap();
        assert_eq!(guide_in["positive"], json!([h3_id, 0]));
        assert_eq!(guide_in["latent"], json!([h3_id, 1]));
        assert_eq!(guide_in["frame_idx"], json!(-5));
        assert_eq!(guide_in["audio"], json!([comp_id, 1]));
        assert!(guide_in.contains_key("audio_vae"));
        let guide_img_id = guide_in["image"][0].as_str().unwrap();
        assert_eq!(obj[guide_img_id]["class_type"], "ImageFromBatch");
        assert_eq!(obj[guide_img_id]["inputs"]["batch_index"], 0);
        assert_eq!(obj[guide_img_id]["inputs"]["length"], 5);

        let mc_id = id_of(obj, "MiniMaxH3MotionContext");
        assert_eq!(obj[&mc_id]["inputs"]["conditioning"], json!([guide_id, 0]));

        let trim_id = id_of(obj, "MiniMaxH3MotionContextTrim");
        assert_eq!(obj[&trim_id]["inputs"]["last_clip"], true);

        let create_id = id_of(obj, "CreateVideo");
        let trimmed_vid_id = obj[&create_id]["inputs"]["images"][0].as_str().unwrap();
        let trimmed_aud_id = obj[&create_id]["inputs"]["audio"][0].as_str().unwrap();
        assert_eq!(obj[trimmed_vid_id]["class_type"], "ImageFromBatch");
        assert_eq!(obj[trimmed_vid_id]["inputs"]["image"], json!([trim_id, 0]));
        assert_eq!(obj[trimmed_vid_id]["inputs"]["batch_index"], 0);
        assert_eq!(obj[trimmed_vid_id]["inputs"]["length"], 97); // 124 - 22 - 5
        assert_eq!(obj[trimmed_aud_id]["class_type"], "TrimAudioDuration");
        assert_eq!(obj[trimmed_aud_id]["inputs"]["audio"], json!([trim_id, 1]));
        assert_eq!(obj[trimmed_aud_id]["inputs"]["start_index"], 0.0);
        let dur = obj[trimmed_aud_id]["inputs"]["duration"].as_f64().unwrap();
        assert!((dur - (97.0 / 24.0)).abs() < 1e-9, "duration={dur}");

        // 2. Single-frame ref2va guide (`loop_frames = 1`): frame_idx = -1, no audio on AddGuide.
        resolved.loop_frames = 1;
        let g_1f = build_motion_chain_graph(&resolved, 2);
        let obj_1f = g_1f.as_object().unwrap();
        let guide_1f = id_of(obj_1f, "MiniMaxH3AddGuide");
        assert_eq!(obj_1f[&guide_1f]["inputs"]["frame_idx"], json!(-1));
        assert!(obj_1f[&guide_1f]["inputs"].get("audio").is_none());
        let create_1f = id_of(obj_1f, "CreateVideo");
        let tv_1f = obj_1f[&create_1f]["inputs"]["images"][0].as_str().unwrap();
        assert_eq!(obj_1f[tv_1f]["inputs"]["length"], 101); // 124 - 22 - 1

        // 3. Opt-in `loop_use_fl2va = true` with `loop_frames = 1`: uses fl2va UNET +
        //    MiniMaxH3ImageToVideo.last_frame (no duplicate AddGuide) + MotionContext.
        resolved.loop_use_fl2va = true;
        resolved.loop_fl2va_unet_name = "custom_fl2va.safetensors".into();
        let g_fl1 = build_motion_chain_graph(&resolved, 2);
        let obj_fl1 = g_fl1.as_object().unwrap();
        let unet_fl1 = id_of(obj_fl1, "UNETLoader");
        assert_eq!(
            obj_fl1[&unet_fl1]["inputs"]["unet_name"],
            "custom_fl2va.safetensors"
        );
        let i2v_id = id_of(obj_fl1, "MiniMaxH3ImageToVideo");
        assert!(obj_fl1[&i2v_id]["inputs"].get("last_frame").is_some());
        assert!(
            !obj_fl1
                .values()
                .any(|v| v["class_type"] == "MiniMaxH3AddGuide")
        );
        assert!(
            !obj_fl1
                .values()
                .any(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
        );
        let mc_fl1 = id_of(obj_fl1, "MiniMaxH3MotionContext");
        assert_eq!(
            obj_fl1[&mc_fl1]["inputs"]["conditioning"],
            json!([i2v_id, 0])
        );

        // 4. Opt-in `loop_use_fl2va = true` with `loop_frames = 5`: MiniMaxH3ImageToVideo
        //    without `last_frame`, plus MiniMaxH3AddGuide(frame_idx=-5, with audio).
        resolved.loop_frames = 5;
        let g_fl5 = build_motion_chain_graph(&resolved, 2);
        let obj_fl5 = g_fl5.as_object().unwrap();
        let i2v_5 = id_of(obj_fl5, "MiniMaxH3ImageToVideo");
        assert!(obj_fl5[&i2v_5]["inputs"].get("last_frame").is_none());
        let guide_fl5 = id_of(obj_fl5, "MiniMaxH3AddGuide");
        assert_eq!(obj_fl5[&guide_fl5]["inputs"]["positive"], json!([i2v_5, 0]));
        assert_eq!(obj_fl5[&guide_fl5]["inputs"]["frame_idx"], json!(-5));
        assert!(obj_fl5[&guide_fl5]["inputs"].get("audio").is_some());
    }

    #[tokio::test]
    async fn run_motion_chain_loop_close_uploads_clip1_and_anchors_final_clip() {
        use axum::{
            Router,
            extract::Path as AxumPath,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let upload_count = Arc::new(AtomicUsize::new(0));
        let prompt_seq = Arc::new(AtomicUsize::new(0));
        let graphs_srv = Arc::clone(&submitted_graphs);
        let seq_srv = Arc::clone(&prompt_seq);
        let graphs_hist = Arc::clone(&submitted_graphs);
        let uploads_srv = Arc::clone(&upload_count);

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(move |_body: axum::body::Bytes| {
                    let uploads = Arc::clone(&uploads_srv);
                    async move {
                        let n = uploads.fetch_add(1, Ordering::SeqCst) + 1;
                        let name = if n == 1 {
                            "uploaded_ref.png".to_string()
                        } else {
                            format!("uploaded_clip1_{n}.mp4")
                        };
                        axum::Json(json!({
                            "name": name,
                            "subfolder": "",
                            "type": "input"
                        }))
                    }
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let graphs = Arc::clone(&graphs_srv);
                    let seq = Arc::clone(&seq_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        graphs.lock().unwrap().push(parsed["prompt"].clone());
                        let n = seq.fetch_add(1, Ordering::SeqCst) + 1;
                        axum::Json(json!({ "prompt_id": format!("mc-loop-{n}") }))
                    }
                }),
            )
            .route(
                "/api/history/{pid}",
                get(move |AxumPath(pid): AxumPath<String>| {
                    let graphs = Arc::clone(&graphs_hist);
                    async move {
                        let idx: usize = pid.trim_start_matches("mc-loop-").parse().unwrap();
                        let save_node_id = {
                            let gs = graphs.lock().unwrap();
                            find_node_id_by_class(&gs[idx - 1], "SaveVideo").unwrap()
                        };
                        axum::Json(json!({
                            pid: {
                                "outputs": {
                                    save_node_id: {
                                        "animated": [true],
                                        "images": [{
                                            "filename": format!("loop_c{idx:02}.mp4"),
                                            "subfolder": "video",
                                            "type": "output"
                                        }]
                                    }
                                }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/api/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let src_dir = tempfile::tempdir().unwrap();
        std::fs::write(src_dir.path().join("ref.png"), b"\x89PNG\r\n\x1a\nfake").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let sid = "sess-mc-loop-close";
        let mut ctx = test_video_ctx(Some(sid), None, out_dir.path());
        ctx.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "seamless neon orbit",
            "segments": 3,
            "seed": 77,
            "ref_images": ["ref.png"],
            "unet_name": "minimax_h3_ref2va.safetensors",
            "loop": true,
            "loop_frames": 5,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let rendered = run_motion_chain(&args, &ctx).await.unwrap();
        assert!(
            rendered.contains("Loop closed: clip 3 anchored to clip 1's opening 5 frames"),
            "{rendered}"
        );
        // Upload #1 = ref.png, Upload #2 = clip 1 video right before clip 3.
        assert_eq!(upload_count.load(Ordering::SeqCst), 2);

        let graphs = submitted_graphs.lock().unwrap().clone();
        assert_eq!(graphs.len(), 3);
        // Clips 1 and 2 have no loop guide; clip 3 loads uploaded clip 1 and anchors -5 frames.
        for g in &graphs[..2] {
            let obj = g.as_object().unwrap();
            assert!(!obj.values().any(|v| v["class_type"] == "MiniMaxH3AddGuide"));
        }
        let g3 = graphs[2].as_object().unwrap();
        let load_vid = g3
            .values()
            .find(|v| v["class_type"] == "LoadVideo")
            .unwrap();
        assert_eq!(load_vid["inputs"]["file"], "uploaded_clip1_2.mp4");
        let guide = g3
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3AddGuide")
            .unwrap();
        assert_eq!(guide["inputs"]["frame_idx"], -5);
        assert!(g3.values().any(|v| v["class_type"] == "TrimAudioDuration"));

        assert_eq!(session_generated_video_files(sid).len(), 3);
        server.abort();
    }

    #[tokio::test]
    async fn run_motion_chain_loop_close_fails_fast_when_clip1_download_fails() {
        use axum::{
            Router,
            extract::Path as AxumPath,
            http::StatusCode,
            routing::{get, post},
        };
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let prompt_seq = Arc::new(AtomicUsize::new(0));
        let graphs_srv = Arc::clone(&submitted_graphs);
        let seq_srv = Arc::clone(&prompt_seq);
        let graphs_hist = Arc::clone(&submitted_graphs);

        let app = Router::new()
            .route(
                "/api/upload/image",
                post(|_body: axum::body::Bytes| async {
                    axum::Json(
                        json!({ "name": "uploaded_ref.png", "subfolder": "", "type": "input" }),
                    )
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let graphs = Arc::clone(&graphs_srv);
                    let seq = Arc::clone(&seq_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        graphs.lock().unwrap().push(parsed["prompt"].clone());
                        let n = seq.fetch_add(1, Ordering::SeqCst) + 1;
                        axum::Json(json!({ "prompt_id": format!("mc-fail-{n}") }))
                    }
                }),
            )
            .route(
                "/api/history/{pid}",
                get(move |AxumPath(pid): AxumPath<String>| {
                    let graphs = Arc::clone(&graphs_hist);
                    async move {
                        let save_node_id = {
                            let gs = graphs.lock().unwrap();
                            find_node_id_by_class(&gs[0], "SaveVideo").unwrap()
                        };
                        axum::Json(json!({
                            pid: {
                                "outputs": {
                                    save_node_id: {
                                        "animated": [true],
                                        "images": [{
                                            "filename": "clip1_missing.mp4",
                                            "subfolder": "video",
                                            "type": "output"
                                        }]
                                    }
                                }
                            }
                        }))
                    }
                }),
            )
            .route(
                "/api/view",
                get(|| async { (StatusCode::NOT_FOUND, "missing") }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let src_dir = tempfile::tempdir().unwrap();
        std::fs::write(src_dir.path().join("ref.png"), b"\x89PNG\r\n\x1a\nfake").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let mut ctx = test_video_ctx(Some("sess-mc-loop-fail"), None, out_dir.path());
        ctx.root = dunce::canonicalize(src_dir.path()).unwrap();

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "motion_chain",
            "prompt": "test",
            "segments": 3,
            "ref_images": ["ref.png"],
            "unet_name": "minimax_h3_ref2va.safetensors",
            "loop_close": true,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let err = run_motion_chain(&args, &ctx).await.unwrap_err().to_string();
        assert!(
            err.contains("requires clip 1 to be downloaded locally"),
            "{err}"
        );
        // Stopped immediately after clip 1 without submitting clip 2 or clip 3.
        assert_eq!(submitted_graphs.lock().unwrap().len(), 1);
        server.abort();
    }

    #[tokio::test]
    async fn ref2vid_validates_reference_counts_and_ref_image_size() {
        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-ref-val"), None, out_dir.path());

        // No references at all fails fast.
        let empty_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Continue the scene."
        }))
        .unwrap();
        assert!(run_ref2vid(&empty_args, &ctx).await.is_err());

        // Bad `ref_image_size` fails fast.
        let bad_size: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Continue.",
            "ref_images": ["a.png"],
            "ref_image_size": "ultra"
        }))
        .unwrap();
        assert!(run_ref2vid(&bad_size, &ctx).await.is_err());

        // Excess ref_videos (> 3) fails fast.
        let too_many_vids: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Continue.",
            "ref_videos": ["1.mp4", "2.mp4", "3.mp4", "4.mp4"]
        }))
        .unwrap();
        assert!(run_ref2vid(&too_many_vids, &ctx).await.is_err());
    }

    #[tokio::test]
    async fn ref2vid_auto_discovers_unet_uploads_refs_and_inherits_dims() {
        use axum::{
            Router,
            routing::{get, post},
        };
        use std::sync::{Arc, Mutex};

        let submitted_graphs: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let upload_count: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
        let sub_srv = Arc::clone(&submitted_graphs);
        let up_srv = Arc::clone(&upload_count);

        let app = Router::new()
            .route(
                "/api/object_info/UNETLoader",
                get(|| async {
                    axum::Json(json!({
                        "UNETLoader": {
                            "input": {
                                "required": {
                                    "unet_name": [
                                        [
                                            "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                                            "minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors"
                                        ],
                                        {}
                                    ]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/upload/image",
                post(move |_body: axum::body::Bytes| {
                    let up = Arc::clone(&up_srv);
                    async move {
                        let mut c = up.lock().unwrap();
                        *c += 1;
                        let idx = *c;
                        axum::Json(json!({
                            "name": format!("uploaded_{idx}.bin"),
                            "subfolder": "",
                            "type": "input"
                        }))
                    }
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let sub = Arc::clone(&sub_srv);
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        let mut guard = sub.lock().unwrap();
                        guard.push(parsed["prompt"].clone());
                        let prompt_id = format!("h3-ref-{}", guard.len());
                        axum::Json(json!({ "prompt_id": prompt_id }))
                    }
                }),
            )
            .route(
                "/api/history/h3-ref-1",
                get(|| async {
                    axum::Json(json!({
                        "h3-ref-1": {
                            "outputs": {
                                "18": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_00001_.mp4",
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
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/history/h3-ref-2",
                get(|| async {
                    axum::Json(json!({
                        "h3-ref-2": {
                            "outputs": {
                                "17": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_00002_.mp4",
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
                "/api/history/h3-ref-3",
                get(|| async {
                    axum::Json(json!({
                        "h3-ref-3": {
                            "outputs": {
                                "17": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_00003_.mp4",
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
                "/api/history/h3-ref-4",
                get(|| async {
                    axum::Json(json!({
                        "h3-ref-4": {
                            "outputs": {
                                "17": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_00004_.mp4",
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
                "/api/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let prev_clip = out_dir.path().join("prev_portrait.mp4");
        let ref_img = out_dir.path().join("ref_char.png");
        let ref_aud = out_dir.path().join("ref_voice.wav");
        std::fs::write(&prev_clip, b"fake-mp4").unwrap();
        std::fs::write(&ref_img, b"\x89PNG\r\n\x1a\nfake").unwrap();
        std::fs::write(&ref_aud, b"RIFFfakewav").unwrap();

        let mut ctx = test_video_ctx(Some("sess-ref2vid-e2e"), None, out_dir.path());
        ctx.config.comfyui.model_prefixes.video = Some(vec!["minimax_h3/".into()]);

        record_generated_video(
            Some("sess-ref2vid-e2e"),
            prev_clip.clone(),
            LastGeneratedVideo {
                width: Some(832),
                height: Some(1248),
                fps: Some(24.0),
            },
        );

        // Run 1: auto-discovers `ref2va` UNET, uploads image + video + audio, preserves recorded 832x1248.
        let args1: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "subject_definitions:\n<Video 1> continues from the portrait clip.",
            "ref_images": ["ref_char.png"],
            "ref_videos": ["last_video"],
            "ref_audios": ["ref_voice.wav"],
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out1 = run_ref2vid(&args1, &ctx).await.unwrap();
        assert!(
            out1.contains("Generated 1 video(s) via MiniMax H3 (ref2vid / ref2va)."),
            "{out1}"
        );
        assert!(out1.contains("size: 832x1248"), "{out1}");
        assert!(
            out1.contains("minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors"),
            "{out1}"
        );
        assert!(out1.contains("<Picture 1>: uploaded_1.bin"), "{out1}");
        assert!(
            out1.contains("<Video 1>: uploaded_2.bin (soundtrack -> <Audio 1>)"),
            "{out1}"
        );
        assert!(out1.contains("<Audio 2>: uploaded_3.bin"), "{out1}");

        // Verify submitted graph #1.
        {
            let graphs = submitted_graphs.lock().unwrap();
            let g1 = graphs[0].as_object().unwrap();
            let unet = g1
                .values()
                .find(|v| v["class_type"] == "UNETLoader")
                .unwrap();
            assert_eq!(
                unet["inputs"]["unet_name"],
                "minimax_h3/10Eros_Max_raw_v1.0_ref2va_int8.safetensors"
            );
            let h3 = g1
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
                .unwrap();
            assert_eq!(h3["inputs"]["width"], 832);
            assert_eq!(h3["inputs"]["height"], 1248);
            assert!(h3["inputs"].get("ref_images.ref_image_0").is_some());
            assert!(h3["inputs"].get("ref_videos.ref_video_0").is_some());
            assert!(
                h3["inputs"]
                    .get("ref_video_audios.ref_video_audio_0")
                    .is_some()
            );
            assert!(h3["inputs"].get("ref_audios.ref_audio_0").is_some());
        }

        // Generated ref2vid clip was recorded for further `ref_videos: ["last_video"]` chaining.
        let rec_path = last_generated_video_file("sess-ref2vid-e2e").unwrap();
        assert_eq!(
            rec_path,
            dunce::canonicalize(out_dir.path().join("MiniMax_H3_ref_00001_.mp4")).unwrap()
        );

        // Run 2: configured `[comfyui] ref_unet_name` takes precedence over auto-discovery,
        // and `include_video_audio: false` omits `ref_video_audios`.
        ctx.config.comfyui.ref_unet_name = "minimax_h3/custom_ref2va.safetensors".into();
        let args2: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Visual continuation only.",
            "ref_videos": ["last_video"],
            "include_video_audio": false,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out2 = run_ref2vid(&args2, &ctx).await.unwrap();
        assert!(
            out2.contains("minimax_h3/custom_ref2va.safetensors"),
            "{out2}"
        );
        assert!(out2.contains("(video only)"), "{out2}");
        {
            let graphs = submitted_graphs.lock().unwrap();
            let g2 = graphs[1].as_object().unwrap();
            let unet = g2
                .values()
                .find(|v| v["class_type"] == "UNETLoader")
                .unwrap();
            assert_eq!(
                unet["inputs"]["unet_name"],
                "minimax_h3/custom_ref2va.safetensors"
            );
            let h3 = g2
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
                .unwrap();
            assert!(
                h3["inputs"]
                    .get("ref_video_audios.ref_video_audio_0")
                    .is_none()
            );
        }

        // Run 3: external (unrecorded) portrait reference video does NOT dictate
        // output dimensions — keeps the predetermined default 1376x768 canvas.
        let ext_clip = out_dir.path().join("external_portrait.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=600x800:r=24:d=0.2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                &ext_clip.to_string_lossy(),
            ])
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed to synthesize external portrait clip"
        );
        let args3: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Follow motion from external portrait clip.",
            "ref_videos": [ext_clip.to_string_lossy()],
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out3 = run_ref2vid(&args3, &ctx).await.unwrap();
        assert!(out3.contains("size: 1376x768"), "{out3}");
        {
            let graphs = submitted_graphs.lock().unwrap();
            let g3 = graphs[2].as_object().unwrap();
            let h3 = g3
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
                .unwrap();
            assert_eq!(h3["inputs"]["width"], 1376);
            assert_eq!(h3["inputs"]["height"], 768);
            // Derived from the 0.2s @ 24fps reference clip (5 frames on the 17k+5 grid).
            assert_eq!(h3["inputs"]["length"], 5);
        }

        // Run 4: explicit `duration` overrides the reference video's derived length.
        let args4: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Extend beyond the short reference clip.",
            "ref_videos": [ext_clip.to_string_lossy()],
            "duration": 5.0,
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let _out4 = run_ref2vid(&args4, &ctx).await.unwrap();
        {
            let graphs = submitted_graphs.lock().unwrap();
            let g4 = graphs[3].as_object().unwrap();
            let h3 = g4
                .values()
                .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
                .unwrap();
            assert_eq!(h3["inputs"]["length"], 124);
        }

        server.abort();
    }

    #[tokio::test]
    async fn run_img2vid_honors_predetermined_size_bypass_and_crop_notes() {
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
                    Json(json!({ "name": "frame.png", "subfolder": "", "type": "input" }))
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: axum::body::Bytes| {
                    let cap = cap_post.clone();
                    async move {
                        let parsed: Value = serde_json::from_slice(&body).unwrap();
                        cap.lock().unwrap().push(parsed["prompt"].clone());
                        Json(json!({ "prompt_id": "v-img-1" }))
                    }
                }),
            )
            .route(
                "/api/history/v-img-1",
                get(|| async {
                    Json(json!({
                        "v-img-1": {
                            "status": { "completed": true, "status_str": "success" },
                            "outputs": {
                                "14": {
                                    "animated": [true],
                                    "images": [{
                                        "filename": "clip.mp4",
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
                "/api/view",
                get(|| async { b"\x00\x00\x00\x18ftypmp42".to_vec() }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-vid-predetermined"), None, out_dir.path());

        let portrait_png = out_dir.path().join("portrait_1200x1600.png");
        image::RgbImage::new(1200, 1600)
            .save(&portrait_png)
            .unwrap();
        let exact_portrait_png = out_dir.path().join("exact_768x1024.png");
        image::RgbImage::new(768, 1024)
            .save(&exact_portrait_png)
            .unwrap();
        let hd_16_9_png = out_dir.path().join("hd_1920x1080.png");
        image::RgbImage::new(1920, 1080).save(&hd_16_9_png).unwrap();

        // 1. Portrait 1200x1600 input without explicit sizing -> stays on default 1376x768,
        //    scales with Lanczos-3 + center crop, and emits a crop note.
        let args_mismatch: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Slow pan across the scene.",
            "first_frame": portrait_png.to_string_lossy(),
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out_mismatch = run_img2vid(&args_mismatch, &ctx).await.unwrap();
        assert!(out_mismatch.contains("size: 1376x768"), "{out_mismatch}");
        assert!(
            out_mismatch.contains("center-cropping ~58% of height"),
            "{out_mismatch}"
        );
        {
            let g0 = captured.lock().unwrap()[0].clone();
            let obj = g0.as_object().unwrap();
            let scale = obj
                .values()
                .find(|v| v["class_type"] == "ImageScale")
                .expect("expected ImageScale for mismatched keyframe");
            assert_eq!(scale["inputs"]["upscale_method"], "lanczos");
            assert_eq!(scale["inputs"]["crop"], "center");
            assert_eq!(scale["inputs"]["width"], 1376);
            assert_eq!(scale["inputs"]["height"], 768);
        }

        // 2. Exact 768x1024 input with aspect_ratio="3:4" -> bypasses ImageScale, no crop note.
        let args_exact: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Gentle breathing motion.",
            "first_frame": exact_portrait_png.to_string_lossy(),
            "aspect_ratio": "3:4",
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out_exact = run_img2vid(&args_exact, &ctx).await.unwrap();
        assert!(out_exact.contains("size: 768x1024"), "{out_exact}");
        assert!(
            !out_exact.contains("note:"),
            "unexpected note:\n{out_exact}"
        );
        {
            let g1 = captured.lock().unwrap()[1].clone();
            assert!(
                !g1.as_object()
                    .unwrap()
                    .values()
                    .any(|v| v["class_type"] == "ImageScale"),
                "exact-size keyframe must bypass ImageScale"
            );
        }

        // 3. True 16:9 1920x1080 input onto default 1376x768 -> scales with Lanczos-3,
        //    tiny ~0.78% snapping trim is ignored (no crop note).
        let args_snap: VideoGenArgs = serde_json::from_value(json!({
            "action": "img2vid",
            "prompt": "Static wide shot.",
            "first_frame": hd_16_9_png.to_string_lossy(),
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();
        let out_snap = run_img2vid(&args_snap, &ctx).await.unwrap();
        assert!(out_snap.contains("size: 1376x768"), "{out_snap}");
        assert!(
            !out_snap.contains("note:"),
            "tiny snapping trim must not emit a crop note:\n{out_snap}"
        );

        server.abort();
    }

    #[test]
    fn select_primary_video_excludes_reference_and_prefers_save_node() {
        let tmp = tempfile::tempdir().unwrap();
        let gen_path = tmp.path().join("MiniMax_H3_00002_.mp4");
        let ref_path = tmp.path().join("MiniMax_H3_00022_.mp4");
        std::fs::write(&gen_path, b"gen").unwrap();
        std::fs::write(&ref_path, b"ref").unwrap();

        // Lexicographical BTreeMap ordering puts SaveVideo ("18") before LoadVideo ("6"),
        // so `.last()` used to pick the reference clip.
        let videos = vec![
            SavedMedia {
                node_id: "18".into(),
                filename: "MiniMax_H3_00002_.mp4".into(),
                subfolder: "video".into(),
                typ: "output".into(),
                local_path: Some(gen_path.clone()),
                download_error: None,
                metadata: None,
                registry_id: None,
            },
            SavedMedia {
                node_id: "6".into(),
                filename: "MiniMax_H3_00022_.mp4".into(),
                subfolder: String::new(),
                typ: "output".into(),
                local_path: Some(ref_path.clone()),
                download_error: None,
                metadata: None,
                registry_id: None,
            },
        ];

        // 1. Exact SaveVideo node ID picks node "18".
        let by_node = select_primary_video(&videos, Some("18"), &[]).unwrap();
        assert_eq!(by_node.local_path.as_deref(), Some(gen_path.as_path()));

        // 2. Even without node ID match, excluding the reference path picks the generated clip.
        let by_excl =
            select_primary_video(&videos, Some("999"), std::slice::from_ref(&ref_path)).unwrap();
        assert_eq!(by_excl.local_path.as_deref(), Some(gen_path.as_path()));

        // 3. `type == "input"` is never selected.
        let input_only = vec![SavedMedia {
            node_id: "6".into(),
            filename: "MiniMax_H3_00022_.mp4".into(),
            subfolder: String::new(),
            typ: "input".into(),
            local_path: Some(ref_path),
            download_error: None,
            metadata: None,
            registry_id: None,
        }];
        assert!(select_primary_video(&input_only, Some("6"), &[]).is_none());
    }

    #[tokio::test]
    async fn run_ref2vid_registers_generated_clip_not_loadvideo_reference() {
        use axum::{
            Json, Router,
            extract::Query,
            routing::{get, post},
        };
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};

        let tmp = tempfile::tempdir().unwrap();
        let video_out_dir = tmp.path().join("videos");
        std::fs::create_dir_all(&video_out_dir).unwrap();

        // Pre-existing v#1 source clip inside the video output directory.
        let src_clip = video_out_dir.join("MiniMax_H3_00022_.mp4");
        let original_src_bytes = b"ORIGINAL-SOURCE-VIDEO-BYTES-00022";
        std::fs::write(&src_clip, original_src_bytes).unwrap();

        let session_id = "test-ref2vid-save-node-selection";
        let v1 = crate::video_registry::register_generated_video(
            Some(session_id),
            src_clip.clone(),
            None,
            crate::video_registry::VideoMetadata {
                width: Some(1376),
                height: Some(768),
                fps: Some(24.0),
                duration: Some(5.0),
                frame_count: Some(124),
                has_audio: Some(true),
                is_vfr: false,
            },
        )
        .unwrap();
        assert_eq!(v1.id, 1);

        let last_ids: Arc<Mutex<(String, String)>> =
            Arc::new(Mutex::new((String::new(), String::new())));
        let viewed_files: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let ids_for_prompt = last_ids.clone();
        let ids_for_hist = last_ids.clone();
        let viewed_for_view = viewed_files.clone();

        let app = Router::new()
            .route(
                "/api/object_info/UNETLoader",
                get(|| async {
                    Json(json!({
                        "UNETLoader": {
                            "input": {
                                "required": {
                                    "unet_name": [["minimax_h3/minimax_h3_ref2va.safetensors"]]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/api/upload/image",
                post(|_body: axum::body::Bytes| async {
                    Json(json!({ "name": "MiniMax_H3_00022_.mp4", "subfolder": "" }))
                }),
            )
            .route(
                "/api/prompt",
                post(move |body: String| {
                    let ids = ids_for_prompt.clone();
                    async move {
                        let parsed: Value = serde_json::from_str(&body).unwrap();
                        let prompt = parsed.get("prompt").unwrap();
                        let load_id = find_node_id_by_class(prompt, "LoadVideo").unwrap();
                        let save_id = find_node_id_by_class(prompt, "SaveVideo").unwrap();
                        *ids.lock().unwrap() = (load_id, save_id);
                        Json(json!({ "prompt_id": "h3-ref-bug" }))
                    }
                }),
            )
            .route(
                "/api/history/h3-ref-bug",
                get(move || {
                    let ids = ids_for_hist.clone();
                    async move {
                        let (load_id, save_id) = ids.lock().unwrap().clone();
                        // Emit BOTH LoadVideo (source clip, smaller numeric ID -> sorts AFTER
                        // two-digit SaveVideo ID in BTreeMap!) AND SaveVideo (generated clip).
                        let mut outputs = serde_json::Map::new();
                        outputs.insert(
                            load_id,
                            json!({
                                "images": [{
                                    "filename": "MiniMax_H3_00022_.mp4",
                                    "subfolder": "",
                                    "type": "input"
                                }]
                            }),
                        );
                        outputs.insert(
                            save_id,
                            json!({
                                "animated": [true],
                                "images": [{
                                    "filename": "MiniMax_H3_00002_.mp4",
                                    "subfolder": "video",
                                    "type": "output",
                                    "metadata": {
                                        "duration": 5.166666666666667,
                                        "fps": 24.0,
                                        "frame_count": 124,
                                        "width": 1376,
                                        "height": 768
                                    }
                                }]
                            }),
                        );
                        Json(json!({
                            "h3-ref-bug": {
                                "status": { "completed": true, "status_str": "success" },
                                "outputs": Value::Object(outputs)
                            }
                        }))
                    }
                }),
            )
            .route(
                "/api/view",
                get(move |Query(params): Query<HashMap<String, String>>| {
                    let viewed = viewed_for_view.clone();
                    async move {
                        let fname = params.get("filename").cloned().unwrap_or_default();
                        viewed.lock().unwrap().push(fname);
                        b"GENERATED-VIDEO-BYTES-00002".to_vec()
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = Config::default();
        cfg.comfyui.server_url = format!("http://{addr}");
        cfg.comfyui.allow_private = true;
        cfg.comfyui.video_output_dir = video_out_dir.to_string_lossy().into_owned();
        let ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            active_skill: None,
            session_id: Some(session_id.to_string()),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 16_384,
        };

        let args: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Transfer the motion from <Video 1> onto a new scene.",
            "ref_videos": ["v#1"],
            "wait": true,
            "server_url": format!("http://{addr}")
        }))
        .unwrap();

        let out = run_ref2vid(&args, &ctx).await.unwrap();
        assert!(
            out.contains("Generated 1 video(s) via MiniMax H3 (ref2vid / ref2va)."),
            "expected only the SaveVideo clip:\n{out}"
        );
        assert!(out.contains("MiniMax_H3_00002_.mp4"), "{out}");
        assert_eq!(
            *viewed_files.lock().unwrap(),
            vec!["MiniMax_H3_00002_.mp4".to_string()],
            "must never re-download LoadVideo reference clip"
        );
        assert_eq!(
            std::fs::read(&src_clip).unwrap(),
            original_src_bytes,
            "source reference clip on disk must remain untouched"
        );

        let expected_gen =
            dunce::canonicalize(video_out_dir.join("MiniMax_H3_00002_.mp4")).unwrap();
        let expected_src = dunce::canonicalize(&src_clip).unwrap();
        let v1_after = crate::video_registry::get_by_id(session_id, 1).unwrap();
        let v2 = crate::video_registry::get_by_id(session_id, 2).unwrap();
        assert_eq!(v1_after.path, expected_src);
        assert_eq!(v2.path, expected_gen);
        assert_eq!(v2.parent_id, Some(1));
        assert_eq!(
            last_generated_video_file(session_id).as_deref(),
            Some(expected_gen.as_path())
        );

        server.abort();
    }
}
