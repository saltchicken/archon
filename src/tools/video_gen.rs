//! `video_gen` — generate videos (with native stereo audio) via a local or
//! remote ComfyUI server using MiniMax H3, plus local `ffmpeg` helpers for
//! extracting arbitrary frames and stitching continuation clips cleanly.
//!
//! Encapsulates MiniMax H3 workflows & local video utilities:
//! - `txt2vid` (t2va): text-to-video with joint stereo audio + lossless last-frame capture
//! - `img2vid` (fl2va): first-frame and/or last-frame image-to-video with joint
//!   stereo audio + `"last_video"` continuation support
//! - `ref2vid` (ref2va): full-reference video+audio generation/continuation/editing
//!   via `MiniMaxH3ReferenceToVideo` (`<Picture i>`, `<Video k>`, `<Audio j>`)
//! - `extract_frame`: extract any frame (`last`, `first`, `-N`, index, or `timestamp`) from a local video via `ffmpeg`
//! - `stitch`: join 2+ video clips into one `.mp4` with duplicate seam-frame trimming and sync-locked stereo audio crossfade via `ffmpeg`
//! - `list_models`: list ComfyUI models

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        ComfyTimeouts, InputImageSource, LastGeneratedVideo, LoraSpec, ResolvedLora, SavedMedia,
        SubmitSpec, api_url, append_lora_triggers, build_client, chain_loras, format_prompt_label,
        format_prompt_label_str, format_saved_media, has_image_extension, is_last_video_selector,
        last_generated_video, last_generated_video_entry_for_path, parse_aspect_ratio, random_seed,
        record_generated_image_path, record_generated_video, resolve_input_audio_or_server,
        resolve_input_image, resolve_input_video, resolve_input_video_or_server,
        resolve_lora_specs, resolve_video_output_dir, session_generated_video_files, snap_dim,
        str_or_default, submit_with_bg_support, upload_source, view_url,
    },
};
use anyhow::{Context, Result, bail};
use reqwest::Url;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::process::Command;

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
/// Upper bound on either edge for auto-derived 768p dimensions (aspect_ratio /
/// img2vid frame matching) so extreme aspect ratios cannot blow up VRAM.
const MAX_AUTO_DIM: u32 = 2048;
/// Cap downloaded bytes when probing a server-side input image's dimensions.
const MAX_PROBE_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const AUTO_SIZE_MEGAPIXELS: f64 = 0.9;
const DEFAULT_FILENAME_PREFIX: &str = "video/MiniMax_H3";
const VIDEO_OUTPUT_KEYS: &[&str] = &["images", "videos", "gifs"];
const DEFAULT_FFMPEG_TIMEOUT_SECS: u64 = 180;
const DEFAULT_TRIM_SEAM_FRAMES: u32 = 1;
const MAX_AUDIO_CROSSFADE_MS: u32 = 2000;
const MAX_STITCH_INPUTS: usize = 32;
const MAX_REF_IMAGES: usize = 9;
const MAX_REF_VIDEOS: usize = 3;
const MAX_REF_AUDIOS: usize = 3;
const DEFAULT_REF_IMAGE_SIZE: &str = "match";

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
    /// Extract a frame (`last`, `first`, `-N` from end, 0-based index, or `timestamp`) from any local video as a PNG via `ffmpeg`.
    #[serde(rename = "extract_frame")]
    ExtractFrame,
    /// Stitch 2 or more local video clips into a single continuous MP4 via `ffmpeg`, trimming duplicate seam frames and applying a sync-locked stereo audio crossfade.
    Stitch,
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
    /// The `video_gen` action to run (`txt2vid`, `img2vid`, `ref2vid`, `extract_frame`, `stitch`, or `list_models`).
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
    /// `img2vid`, uses the most recent TUI attachment or the most recently
    /// generated image in this session.
    #[serde(default, alias = "image")]
    first_frame: String,
    /// Optional last-frame keyframe image for `img2vid` (first/last-frame
    /// interpolation or end-frame conditioning). Accepts the same paths and
    /// session selectors as `first_frame` (including `"last_video"`).
    #[serde(default)]
    last_frame: String,
    /// Output video width in pixels (snapped to a multiple of 32; default 1344
    /// for `txt2vid`, or matched to the input frame's aspect ratio with the
    /// shorter side fixed at 768px — capped at 2048px on the longer side,
    /// falling back to ~0.9 MP if dimensions cannot be probed — for `img2vid`
    /// when omitted).
    #[serde(default)]
    width: Option<u32>,
    /// Output video height in pixels (snapped to a multiple of 32; default 768
    /// for `txt2vid`, or matched to the input frame's aspect ratio with the
    /// shorter side fixed at 768px — capped at 2048px on the longer side,
    /// falling back to ~0.9 MP if dimensions cannot be probed — for `img2vid`
    /// when omitted).
    #[serde(default)]
    height: Option<u32>,
    /// Aspect ratio to generate at, e.g. `"16:9"`, `"9:16"`, `"2:3"`, `"3:2"`,
    /// `"1:1"` (or a bare number like `"1.78"`). When set and no explicit
    /// `width`/`height` are given, dimensions are derived with the shorter side
    /// fixed at 768px (capped at 2048px on the longer side; e.g. 1376×768 for
    /// 16:9, 768×1152 for 2:3) and snapped to a multiple of 32. Explicit
    /// `width`/`height` take precedence.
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
    /// Input video for `extract_frame`: a local path, a bare filename inside
    /// `video_output_dir`, or a session selector (`"last_video"`, `"video:1"`,
    /// `"video:last"`). Omitting defaults to `"last_video"`.
    #[serde(default)]
    video: String,
    /// Ordered list of 2 or more input videos for `stitch` (paths, bare
    /// filenames inside `video_output_dir`, or selectors like `"video:1"`,
    /// `"video:2"`, `"last_video"`). Omitting stitches all clips generated in
    /// the current session in chronological order.
    #[serde(default)]
    videos: Vec<String>,
    /// Which frame to extract for `extract_frame`: `"last"` (default), `"first"`,
    /// a negative offset from the end (e.g. `"-2"`, `"-3"` to skip motion-blurred
    /// final frames), or a 0-based frame index (e.g. `"0"`, `"42"`). Mutually
    /// exclusive with `timestamp`.
    #[serde(default)]
    frame: String,
    /// Timestamp in seconds for `extract_frame` (non-negative from start, or
    /// negative from end such as `-0.5`). Mutually exclusive with `frame`.
    #[serde(default)]
    timestamp: Option<f64>,
    /// Leading frames to trim from each continuation clip (clips 2..N) during
    /// `stitch` to eliminate the duplicate boundary frame stutter (default `1`;
    /// set `0` for unrelated hard cuts).
    #[serde(default)]
    trim_seam_frames: Option<u32>,
    /// Audio crossfade duration in milliseconds across each `stitch` seam
    /// (`0..=2000`). When omitted and `trim_seam_frames >= 1`, defaults to the
    /// exact duration of `trim_seam_frames` at the clip's fps (e.g. ~42ms for 1
    /// frame @ 24fps) so video and audio stay in exact sync with zero drift.
    /// Pass `0` for a hard audio concat.
    #[serde(default)]
    audio_crossfade_ms: Option<u32>,
    /// Optional workspace-relative output path for `extract_frame` (`.png`) or
    /// `stitch` (`.mp4`). When omitted, writes a timestamped file into
    /// `comfyui.video_output_dir`.
    #[serde(default)]
    output: String,
    /// Reference images for `ref2vid` (0 to 9 entries, mapped in order to
    /// `<Picture 1>`, `<Picture 2>`, ...). Accepts local image paths, ComfyUI
    /// filenames, or session selectors (`"attachment"`, `"attachment:N"`,
    /// `"last_generated"`, `"last_video"`).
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
/// 2. `aspect_ratio` with the **shorter side fixed at 768px** and the longer side
///    derived from the ratio, capped at `MAX_AUTO_DIM` (2048px) and snapped to a
///    multiple of 32 (e.g. `16:9` → `1376×768`, `2:3` → `768×1152`, `1:1` → `768×768`).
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

/// Compute target video dimensions from an input image's pixel dimensions,
/// fixing the shorter side at 768px (capped at `MAX_AUTO_DIM` on the longer
/// side) and preserving the input aspect ratio.
fn compute_768p_dims(input_w: u32, input_h: u32) -> (u32, u32) {
    if input_w == 0 || input_h == 0 {
        return (DEFAULT_WIDTH, DEFAULT_HEIGHT);
    }
    let ratio = input_w as f64 / input_h as f64;
    compute_768p_dims_from_ratio(ratio)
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
        && entry
            .last_frame_path
            .as_deref()
            .is_some_and(|lf| paths_match(path, lf))
    {
        return Some(entry);
    }
    None
}

/// Apply the previous video's exact dimensions and fps when continuing from
/// `last_video` and the caller did not specify explicit `width`/`height`,
/// `aspect_ratio`, or `fps`. Prevents the 768p auto-sizing from
/// altering a previously generated clip's dimensions across continuations.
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
    attachments: Option<&crate::attachments::SessionImageRegistry>,
    params: &ResolvedVideo,
    videos: &[&SavedMedia],
    last_frames: &[&SavedMedia],
) -> Option<u64> {
    let last_frame_path = last_frames
        .iter()
        .rev()
        .find_map(|img| img.local_path.as_ref())
        .cloned();
    let registered_frame_id =
        if let (Some(reg), Some(frame_path)) = (attachments, last_frame_path.as_ref()) {
            reg.register_external_for_session(
                session_id,
                frame_path,
                crate::attachments::ImageKind::VideoFrame,
                None,
            )
            .map(|entry| entry.id)
        } else {
            None
        };
    let primary_video = videos.last().copied();
    let video_path = primary_video.and_then(|v| v.local_path.clone());
    if video_path.is_none() && last_frame_path.is_none() {
        return registered_frame_id;
    }
    let meta = primary_video.and_then(|v| v.metadata.as_ref());

    let (width, height) = match (meta.and_then(|m| m.width), meta.and_then(|m| m.height)) {
        (Some(w), Some(h)) => (Some(w), Some(h)),
        _ => match last_frame_path
            .as_deref()
            .and_then(|p| image::image_dimensions(p).ok())
        {
            Some((w, h)) => (Some(w), Some(h)),
            None if params.use_custom_size
                || (params.first_frame.is_none() && params.last_frame.is_none()) =>
            {
                (Some(params.width), Some(params.height))
            }
            None => (None, None),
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
    registered_frame_id
}

// ── Local ffmpeg / ffprobe helpers (`extract_frame` & `stitch`) ──────────────

/// Video & audio stream metadata probed from a local file via `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
struct VideoProbeInfo {
    width: Option<u32>,
    height: Option<u32>,
    fps: Option<f64>,
    frame_count: Option<u64>,
    duration: Option<f64>,
    has_audio: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FrameSelector {
    First,
    Last,
    /// 0-based frame index from the start of the video.
    Index(u64),
    /// 1-based offset from the end of the video (`FromEnd(1)` == `Last`,
    /// `FromEnd(2)` == 2nd-to-last frame, etc.).
    FromEnd(u64),
    /// Timestamp in seconds (non-negative from start; negative from end).
    Timestamp(f64),
}

impl FrameSelector {
    fn filename_tag(self) -> String {
        match self {
            Self::First => "first".to_string(),
            Self::Last => "last".to_string(),
            Self::Index(n) => format!("f{n}"),
            Self::FromEnd(k) => format!("end{k}"),
            Self::Timestamp(t) => {
                let sign = if t < 0.0 { "m" } else { "" };
                let ms = (t.abs() * 1000.0).round() as u64;
                format!("t{sign}{ms}ms")
            }
        }
    }

    fn describe(self) -> String {
        match self {
            Self::First => "first frame (index 0)".to_string(),
            Self::Last => "last frame".to_string(),
            Self::Index(n) => format!("frame index {n}"),
            Self::FromEnd(k) => format!("frame -{k} from end"),
            Self::Timestamp(t) => format!("timestamp {t:.3}s"),
        }
    }
}

fn parse_frame_selector(frame: &str, timestamp: Option<f64>) -> Result<FrameSelector> {
    let trimmed = frame.trim();
    if let Some(ts) = timestamp {
        if !trimmed.is_empty() {
            bail!("Pass either `frame` or `timestamp` for `extract_frame`, not both.");
        }
        if !ts.is_finite() {
            bail!("Invalid `timestamp`: {ts}. Expected a finite number of seconds.");
        }
        return Ok(FrameSelector::Timestamp(ts));
    }

    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("last") {
        return Ok(FrameSelector::Last);
    }
    if trimmed.eq_ignore_ascii_case("first") {
        return Ok(FrameSelector::First);
    }
    if let Ok(signed) = trimmed.parse::<i64>() {
        if signed < 0 {
            let from_end = signed.unsigned_abs();
            return Ok(if from_end == 1 {
                FrameSelector::Last
            } else {
                FrameSelector::FromEnd(from_end)
            });
        }
        return Ok(if signed == 0 {
            FrameSelector::First
        } else {
            FrameSelector::Index(signed as u64)
        });
    }

    bail!(
        "Invalid `frame` selector '{trimmed}'. Expected \"last\", \"first\", a negative offset from the end (e.g. \"-2\"), or a 0-based frame index (e.g. \"42\")."
    );
}

fn parse_ffprobe_rate(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() || s == "0/0" {
        return None;
    }
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.trim().parse().ok()?;
        let d: f64 = den.trim().parse().ok()?;
        if d > 0.0 && n > 0.0 && (n / d).is_finite() {
            return Some(n / d);
        }
        return None;
    }
    s.parse::<f64>()
        .ok()
        .filter(|&v| v.is_finite() && v > 0.0)
}

fn parse_ffprobe_json(raw: &str) -> Result<VideoProbeInfo> {
    let parsed: Value = serde_json::from_str(raw)
        .with_context(|| "Failed to parse JSON output from ffprobe")?;
    let streams = parsed
        .get("streams")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let video_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"));
    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"));

    let width = video_stream
        .and_then(|s| s.get("width"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let height = video_stream
        .and_then(|s| s.get("height"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let fps = video_stream.and_then(|s| {
        s.get("avg_frame_rate")
            .and_then(Value::as_str)
            .and_then(parse_ffprobe_rate)
            .or_else(|| {
                s.get("r_frame_rate")
                    .and_then(Value::as_str)
                    .and_then(parse_ffprobe_rate)
            })
    });
    let frame_count = video_stream.and_then(|s| {
        s.get("nb_frames")
            .and_then(Value::as_str)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
    });
    let stream_dur = video_stream
        .and_then(|s| s.get("duration"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&d| d.is_finite() && d > 0.0);
    let format_dur = parsed
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&d| d.is_finite() && d > 0.0);

    Ok(VideoProbeInfo {
        width,
        height,
        fps,
        frame_count,
        duration: stream_dur.or(format_dur),
        has_audio,
    })
}

async fn run_media_process(
    program: &str,
    args: &[String],
    timeout_secs: u64,
    action_label: &str,
) -> Result<std::process::Output> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = cmd.spawn().map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            anyhow::anyhow!(
                "`{program}` is required for `video_gen {action_label}` but was not found on PATH. Install ffmpeg (e.g. `sudo pacman -S ffmpeg`) and retry."
            )
        } else {
            anyhow::anyhow!("Failed to spawn `{program}` for `video_gen {action_label}`: {err}")
        }
    })?;

    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output())
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "`{program}` timed out after {timeout_secs}s during `video_gen {action_label}`."
            )
        })?
        .with_context(|| format!("Failed waiting for `{program}` during `video_gen {action_label}`"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        bail!("`{program}` failed during `video_gen {action_label}`: {detail}");
    }

    Ok(output)
}

async fn probe_video(path: &Path, timeout_secs: u64, action_label: &str) -> Result<VideoProbeInfo> {
    let args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-print_format".to_string(),
        "json".to_string(),
        "-show_format".to_string(),
        "-show_streams".to_string(),
        path.to_string_lossy().into_owned(),
    ];
    let output = run_media_process("ffprobe", &args, timeout_secs, action_label).await?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_ffprobe_json(&stdout)
}

async fn count_video_frames(path: &Path, timeout_secs: u64) -> Result<u64> {
    let args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-count_packets".to_string(),
        "-select_streams".to_string(),
        "v:0".to_string(),
        "-show_entries".to_string(),
        "stream=nb_read_packets".to_string(),
        "-of".to_string(),
        "csv=p=0".to_string(),
        path.to_string_lossy().into_owned(),
    ];
    let output = run_media_process("ffprobe", &args, timeout_secs, "extract_frame").await?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .trim()
        .lines()
        .next()
        .and_then(|line| line.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Could not determine frame count for video '{}'.",
                path.display()
            )
        })
}

fn unique_timestamp_micros() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0)
}

fn resolve_local_output_path(
    raw_output: &str,
    default_filename: &str,
    ctx: &ToolContext,
) -> Result<PathBuf> {
    let trimmed = raw_output.trim();
    if !trimmed.is_empty() {
        let (path, _) = ctx.resolve_writable_path(trimmed, true)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Cannot create output directory {}", parent.display()))?;
        }
        return Ok(path);
    }

    let out_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("Cannot create video output directory {}", out_dir.display()))?;
    Ok(out_dir.join(default_filename))
}

/// Build the `ffmpeg` CLI argument vector for `extract_frame`. Pure & testable.
fn build_extract_frame_args(
    video: &Path,
    output: &Path,
    selector: FrameSelector,
    probe: &VideoProbeInfo,
    exact_frame_count: Option<u64>,
) -> Result<Vec<String>> {
    let video_s = video.to_string_lossy().into_owned();
    let out_s = output.to_string_lossy().into_owned();
    let mut args = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];

    match selector {
        FrameSelector::First => {
            args.extend([
                "-i".to_string(),
                video_s,
                "-frames:v".to_string(),
                "1".to_string(),
                "-update".to_string(),
                "1".to_string(),
                out_s,
            ]);
        }
        FrameSelector::Last => {
            // Seeking near EOF avoids decoding long videos from frame 0 while
            // `-update 1` overwrites the PNG with each decoded frame until the
            // true final frame (resilient even when container `nb_frames` is off).
            if probe.duration.is_some_and(|d| d > 3.0) {
                args.extend(["-sseof".to_string(), "-2".to_string()]);
            }
            args.extend([
                "-i".to_string(),
                video_s,
                "-fps_mode".to_string(),
                "passthrough".to_string(),
                "-update".to_string(),
                "1".to_string(),
                out_s,
            ]);
        }
        FrameSelector::Index(idx) => {
            if let Some(total) = exact_frame_count.or(probe.frame_count)
                && idx >= total
            {
                bail!(
                    "Requested frame index {idx} is out of range for video '{}' (total frames: {total}, valid range: 0..={}).",
                    video.display(),
                    total.saturating_sub(1)
                );
            }
            args.extend([
                "-i".to_string(),
                video_s,
                "-vf".to_string(),
                format!("select=eq(n\\,{idx})"),
                "-fps_mode".to_string(),
                "passthrough".to_string(),
                "-frames:v".to_string(),
                "1".to_string(),
                "-update".to_string(),
                "1".to_string(),
                out_s,
            ]);
        }
        FrameSelector::FromEnd(offset) => {
            let total = exact_frame_count.or(probe.frame_count).ok_or_else(|| {
                anyhow::anyhow!(
                    "Cannot resolve frame offset `-{offset}`: total frame count unknown."
                )
            })?;
            if offset > total {
                bail!(
                    "Requested frame offset `-{offset}` exceeds video length ({total} frame(s))."
                );
            }
            let target_idx = total - offset;
            args.extend([
                "-i".to_string(),
                video_s,
                "-vf".to_string(),
                format!("select=eq(n\\,{target_idx})"),
                "-fps_mode".to_string(),
                "passthrough".to_string(),
                "-frames:v".to_string(),
                "1".to_string(),
                "-update".to_string(),
                "1".to_string(),
                out_s,
            ]);
        }
        FrameSelector::Timestamp(ts) => {
            if ts >= 0.0 {
                if let Some(dur) = probe.duration
                    && ts > dur + 0.05
                {
                    bail!(
                        "Requested timestamp {ts:.3}s exceeds video duration ({dur:.3}s) for '{}'.",
                        video.display()
                    );
                }
                args.extend([
                    "-ss".to_string(),
                    format!("{ts:.6}"),
                    "-i".to_string(),
                    video_s,
                    "-frames:v".to_string(),
                    "1".to_string(),
                    "-update".to_string(),
                    "1".to_string(),
                    out_s,
                ]);
            } else {
                // Negative timestamp seeks backward from EOF; clamp to start if
                // its magnitude exceeds the video's duration.
                if probe.duration.is_some_and(|d| ts.abs() >= d) {
                    args.extend(["-ss".to_string(), "0".to_string()]);
                } else {
                    args.extend(["-sseof".to_string(), format!("{ts:.6}")]);
                }
                args.extend([
                    "-i".to_string(),
                    video_s,
                    "-frames:v".to_string(),
                    "1".to_string(),
                    "-update".to_string(),
                    "1".to_string(),
                    out_s,
                ]);
            }
        }
    }

    Ok(args)
}

struct StitchPlan {
    filter_complex: String,
    has_audio: bool,
    target_width: u32,
    target_height: u32,
    target_fps: f64,
    trim_seam_frames: u32,
    effective_crossfade_ms: f64,
}

/// Build the `ffmpeg` `filter_complex` for stitching 2+ clips cleanly with
/// optional leading seam-frame trimming and sync-locked stereo audio crossfade.
/// Pure and unit-testable.
fn build_stitch_filter_complex(
    probes: &[VideoProbeInfo],
    trim_seam_frames: u32,
    audio_crossfade_ms: Option<u32>,
) -> Result<StitchPlan> {
    if probes.len() < 2 {
        bail!("`stitch` requires at least 2 input videos.");
    }
    if let Some(ms) = audio_crossfade_ms
        && ms > MAX_AUDIO_CROSSFADE_MS
    {
        bail!(
            "Invalid `audio_crossfade_ms`: {ms}. Expected between 0 and {MAX_AUDIO_CROSSFADE_MS} ms."
        );
    }

    let target_width = probes[0].width.ok_or_else(|| {
        anyhow::anyhow!("Could not determine width of first input video.")
    })?;
    let target_height = probes[0].height.ok_or_else(|| {
        anyhow::anyhow!("Could not determine height of first input video.")
    })?;
    let target_fps = probes[0].fps.unwrap_or(DEFAULT_FPS);

    // Validate seam trimming against known clip frame counts.
    if trim_seam_frames > 0 {
        for (i, probe) in probes.iter().enumerate().skip(1) {
            if let Some(frames) = probe.frame_count
                && u64::from(trim_seam_frames) >= frames
            {
                bail!(
                    "Cannot trim {trim_seam_frames} seam frame(s) from clip {} (it only has {frames} frame(s)).",
                    i + 1
                );
            }
        }
    }

    let mut filters: Vec<String> = Vec::new();
    let mut v_labels: Vec<String> = Vec::with_capacity(probes.len());

    for (i, probe) in probes.iter().enumerate() {
        let mut chain: Vec<String> = Vec::new();
        if i > 0 && trim_seam_frames > 0 {
            chain.push(format!("trim=start_frame={trim_seam_frames}"));
        }
        chain.push("setpts=PTS-STARTPTS".to_string());

        let needs_scale = probe.width != Some(target_width) || probe.height != Some(target_height);
        if needs_scale {
            chain.push(format!(
                "scale={target_width}:{target_height}:force_original_aspect_ratio=decrease"
            ));
            chain.push(format!(
                "pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2"
            ));
        }

        let clip_fps = probe.fps.unwrap_or(target_fps);
        if (clip_fps - target_fps).abs() > 1e-3 {
            chain.push(format!("fps={target_fps:.6}"));
        }

        chain.push("setsar=1".to_string());
        chain.push("format=yuv420p".to_string());

        let label = format!("[v{i}]");
        filters.push(format!("[{i}:v]{}{label}", chain.join(",")));
        v_labels.push(label);
    }

    filters.push(format!(
        "{}concat=n={}:v=1:a=0[vout]",
        v_labels.join(""),
        probes.len()
    ));

    let any_audio = probes.iter().any(|p| p.has_audio);
    let mut effective_crossfade_ms = 0.0;

    if any_audio {
        let min_dur = probes
            .iter()
            .filter_map(|p| p.duration)
            .fold(f64::INFINITY, f64::min);
        let max_safe_cf = if min_dur.is_finite() && min_dur > 0.0 {
            (min_dur * 0.45).max(0.0)
        } else {
            MAX_AUDIO_CROSSFADE_MS as f64 / 1000.0
        };

        // When `audio_crossfade_ms` is omitted and `trim_seam_frames > 0`, match
        // the crossfade overlap to the exact trimmed seam duration (`k / fps`)
        // so audio and video remain in exact lockstep with zero A/V drift.
        let default_seam_secs = if trim_seam_frames > 0 {
            trim_seam_frames as f64 / target_fps
        } else {
            0.0
        };
        let requested_cf_secs = match audio_crossfade_ms {
            Some(0) => 0.0,
            Some(ms) => ms as f64 / 1000.0,
            None => default_seam_secs,
        };
        let cf_secs = requested_cf_secs.min(max_safe_cf);
        effective_crossfade_ms = cf_secs * 1000.0;

        for (i, probe) in probes.iter().enumerate() {
            let clip_fps = probe.fps.unwrap_or(target_fps);
            let trim_secs = if i > 0 && trim_seam_frames > 0 {
                trim_seam_frames as f64 / clip_fps
            } else {
                0.0
            };
            // Subtract the crossfade overlap from the leading audio trim so
            // total audio consumed at each seam equals `trim_secs` whenever
            // `cf_secs <= trim_secs` (zero A/V drift across arbitrary N clips).
            let audio_trim_secs = if i > 0 {
                (trim_secs - cf_secs).max(0.0)
            } else {
                0.0
            };

            if probe.has_audio {
                let mut achain: Vec<String> = Vec::new();
                if audio_trim_secs > 1e-6 {
                    achain.push(format!("atrim=start={audio_trim_secs:.6}"));
                }
                achain.push("asetpts=PTS-STARTPTS".to_string());
                achain.push(
                    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
                        .to_string(),
                );
                filters.push(format!("[{i}:a]{}[a{i}]", achain.join(",")));
            } else {
                // Synthesize matching silence for any clip without an audio stream.
                let base_dur = probe.duration.unwrap_or_else(|| {
                    probe
                        .frame_count
                        .map(|n| n as f64 / clip_fps)
                        .unwrap_or(1.0)
                });
                let sil_dur = (base_dur - audio_trim_secs).max(0.05);
                filters.push(format!(
                    "anullsrc=channel_layout=stereo:sample_rate=48000,atrim=duration={sil_dur:.6},asetpts=PTS-STARTPTS[a{i}]"
                ));
            }
        }

        if cf_secs > 1e-6 {
            let n = probes.len();
            for i in 1..n {
                let prev = if i == 1 {
                    "[a0]".to_string()
                } else {
                    format!("[am{}]", i - 1)
                };
                let next = if i == n - 1 {
                    "[aout]".to_string()
                } else {
                    format!("[am{i}]")
                };
                filters.push(format!(
                    "{prev}[a{i}]acrossfade=d={cf_secs:.6}:c1=tri:c2=tri{next}"
                ));
            }
        } else {
            let a_labels: String = (0..probes.len()).map(|i| format!("[a{i}]")).collect();
            filters.push(format!("{a_labels}concat=n={}:v=0:a=1[aout]", probes.len()));
        }
    }

    Ok(StitchPlan {
        filter_complex: filters.join(";"),
        has_audio: any_audio,
        target_width,
        target_height,
        target_fps,
        trim_seam_frames,
        effective_crossfade_ms,
    })
}

async fn run_extract_frame(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let video_path = resolve_input_video(&args.video, ctx)?;
    let selector = parse_frame_selector(&args.frame, args.timestamp)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);

    let probe = probe_video(&video_path, timeout_secs, "extract_frame").await?;
    let exact_frame_count = match selector {
        FrameSelector::FromEnd(_) if probe.frame_count.is_none() => {
            Some(count_video_frames(&video_path, timeout_secs).await?)
        }
        _ => probe.frame_count,
    };

    let stem = video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("video");
    let default_name = format!(
        "{stem}_frame_{}_{}.png",
        selector.filename_tag(),
        unique_timestamp_micros()
    );
    let out_path = resolve_local_output_path(&args.output, &default_name, ctx)?;

    let ffmpeg_args =
        build_extract_frame_args(&video_path, &out_path, selector, &probe, exact_frame_count)?;
    run_media_process("ffmpeg", &ffmpeg_args, timeout_secs, "extract_frame").await?;

    let meta = std::fs::metadata(&out_path).with_context(|| {
        format!(
            "ffmpeg did not produce output frame at '{}' (the requested frame or timestamp may be past EOF).",
            out_path.display()
        )
    })?;
    if meta.len() == 0 {
        bail!(
            "ffmpeg produced an empty frame file at '{}'.",
            out_path.display()
        );
    }

    let dims = image::image_dimensions(&out_path).ok();
    record_generated_image_path(ctx.session_id.as_deref(), out_path.clone());
    let handle = ctx.attachments.as_deref().and_then(|reg| {
        reg.register_external_for_session(
            ctx.session_id.as_deref(),
            &out_path,
            crate::attachments::ImageKind::VideoFrame,
            None,
        )
    });

    let mut out = String::new();
    let handle_suffix = handle
        .as_ref()
        .map(|h| format!(" (#{})", h.id))
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "Extracted {} from {}{handle_suffix}.",
        selector.describe(),
        video_path.display()
    );
    if let Some((w, h)) = dims {
        let _ = writeln!(out, "  dimensions: {w}x{h}");
    }
    if let Some(total) = exact_frame_count {
        if let Some(fps) = probe.fps {
            let _ = writeln!(out, "  source: {total} frames @ {fps:.2}fps");
        } else {
            let _ = writeln!(out, "  source: {total} frames");
        }
    }
    let _ = writeln!(out, "  image: {}", out_path.display());
    Ok(out.trim_end().to_string())
}

async fn run_stitch(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let input_paths: Vec<PathBuf> = if args.videos.is_empty() {
        let session_clips = ctx
            .session_id
            .as_deref()
            .map(session_generated_video_files)
            .unwrap_or_default();
        if session_clips.len() < 2 {
            bail!(
                "`stitch` requires at least 2 videos. Found {} generated video(s) in this session — generate another clip first, or pass explicit paths in `videos=[...]`.",
                session_clips.len()
            );
        }
        session_clips
    } else {
        if args.videos.len() < 2 {
            bail!("`stitch` requires at least 2 videos in `videos=[...]`.");
        }
        if args.videos.len() > MAX_STITCH_INPUTS {
            bail!(
                "Too many videos for `stitch` ({}; maximum is {MAX_STITCH_INPUTS}).",
                args.videos.len()
            );
        }
        let mut resolved = Vec::with_capacity(args.videos.len());
        for raw in &args.videos {
            resolved.push(resolve_input_video(raw, ctx)?);
        }
        resolved
    };

    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let mut probes = Vec::with_capacity(input_paths.len());
    for path in &input_paths {
        probes.push(probe_video(path, timeout_secs, "stitch").await?);
    }

    let trim_seam_frames = args.trim_seam_frames.unwrap_or(DEFAULT_TRIM_SEAM_FRAMES);
    let plan = build_stitch_filter_complex(&probes, trim_seam_frames, args.audio_crossfade_ms)?;

    let default_name = format!("MiniMax_H3_stitched_{}.mp4", unique_timestamp_micros());
    let out_path = resolve_local_output_path(&args.output, &default_name, ctx)?;

    let mut ffmpeg_args = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    for path in &input_paths {
        ffmpeg_args.push("-i".to_string());
        ffmpeg_args.push(path.to_string_lossy().into_owned());
    }
    ffmpeg_args.extend([
        "-filter_complex".to_string(),
        plan.filter_complex.clone(),
        "-map".to_string(),
        "[vout]".to_string(),
    ]);
    if plan.has_audio {
        ffmpeg_args.extend(["-map".to_string(), "[aout]".to_string()]);
    }
    ffmpeg_args.extend([
        "-c:v".to_string(),
        "libx264".to_string(),
        "-preset".to_string(),
        "medium".to_string(),
        "-crf".to_string(),
        "18".to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
    ]);
    if plan.has_audio {
        ffmpeg_args.extend([
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            "192k".to_string(),
        ]);
    }
    ffmpeg_args.extend([
        "-movflags".to_string(),
        "+faststart".to_string(),
        out_path.to_string_lossy().into_owned(),
    ]);

    run_media_process("ffmpeg", &ffmpeg_args, timeout_secs, "stitch").await?;

    let meta = std::fs::metadata(&out_path)
        .with_context(|| format!("ffmpeg did not produce stitched output '{}'", out_path.display()))?;
    if meta.len() == 0 {
        bail!("ffmpeg produced an empty stitched video '{}'.", out_path.display());
    }

    let out_probe = probe_video(&out_path, timeout_secs, "stitch").await.ok();

    let mut out = String::new();
    let _ = writeln!(out, "Stitched {} video(s) into a single MP4.", input_paths.len());
    for (i, path) in input_paths.iter().enumerate() {
        let _ = writeln!(out, "  clip {}: {}", i + 1, path.display());
    }
    let _ = writeln!(
        out,
        "  seam: trim_seam_frames={}  audio_crossfade={:.1}ms  audio={}",
        plan.trim_seam_frames,
        plan.effective_crossfade_ms,
        if plan.has_audio { "stereo" } else { "none" }
    );
    let _ = writeln!(
        out,
        "  canvas: {}x{} @ {:.2}fps",
        plan.target_width, plan.target_height, plan.target_fps
    );
    if let Some(p) = out_probe {
        let mut parts = Vec::new();
        if let (Some(w), Some(h)) = (p.width, p.height) {
            parts.push(format!("{w}x{h}"));
        }
        if let Some(dur) = p.duration {
            parts.push(format!("{dur:.2}s"));
        }
        if let Some(frames) = p.frame_count {
            if let Some(fps) = p.fps {
                parts.push(format!("{frames} frames @ {fps:.2}fps"));
            } else {
                parts.push(format!("{frames} frames"));
            }
        }
        if !parts.is_empty() {
            let _ = writeln!(out, "  output_metadata: {}", parts.join(", "));
        }
    }
    let _ = writeln!(out, "  video: {}", out_path.display());
    Ok(out.trim_end().to_string())
}

// ── Actions: txt2vid / img2vid / ref2vid / list_models ───────────────────────

async fn run_txt2vid(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let params = resolve_video_params(args)?;
    let built = build_minimax_h3_graph(&params);

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;
    let label = format_prompt_label_str("txt2vid", &params.prompt);
    let queued_summary = format_video_queued(&params);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();
    let attachments = ctx.attachments.clone();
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
            parent_image_id: None,
        },
        move |base, saved| {
            let (videos, last_frames) =
                partition_video_outputs(saved, &save_video_node_id, &save_last_frame_node_id);
            let frame_id = record_video_outputs(
                session_id.as_deref(),
                attachments.as_deref(),
                &params,
                &videos,
                &last_frames,
            );
            format_video_result(base, &params, &videos, &last_frames, frame_id)
        },
    )
    .await
}

/// Read an image's display pixel dimensions, applying EXIF orientation so
/// rotated portrait JPEGs/WebPs/TIFFs swap width and height (matching
/// ComfyUI's `LoadImage` transpose).
fn read_image_dims_with_orientation<R: std::io::BufRead + std::io::Seek>(
    reader: R,
) -> Option<(u32, u32)> {
    use image::ImageDecoder as _;
    use image::metadata::Orientation;

    let mut decoder = image::ImageReader::new(reader)
        .with_guessed_format()
        .ok()?
        .into_decoder()
        .ok()?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let orient = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    match orient {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => Some((h, w)),
        _ => Some((w, h)),
    }
}

async fn probe_local_image_dims(path: &Path) -> Option<(u32, u32)> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let file = std::fs::File::open(path).ok()?;
        read_image_dims_with_orientation(std::io::BufReader::new(file))
    })
    .await
    .ok()?
}

async fn probe_server_image_dims(
    client: &reqwest::Client,
    base: &Url,
    server_name: &str,
) -> Option<(u32, u32)> {
    let (subfolder, filename) = server_name
        .rsplit_once(['/', '\\'])
        .unwrap_or(("", server_name));
    let url = view_url(base, filename, subfolder, "input");
    let mut resp = client
        .get(url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    if resp
        .content_length()
        .is_some_and(|len| len > MAX_PROBE_IMAGE_BYTES as u64)
    {
        return None;
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = resp.chunk().await.ok()? {
        if bytes.len().saturating_add(chunk.len()) > MAX_PROBE_IMAGE_BYTES {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    read_image_dims_with_orientation(std::io::Cursor::new(&bytes))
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

    // When no explicit dimensions or aspect ratio were provided, probe the
    // local input image (if available) and compute target dimensions with the
    // shorter side fixed at 768px (capped at MAX_AUTO_DIM), preserving the
    // input aspect ratio.
    if !params.use_custom_size {
        let probe_src = first_source.as_ref().or(last_source.as_ref());
        if let Some(InputImageSource::LocalUpload(path)) = probe_src
            && let Some((w, h)) = probe_local_image_dims(path).await
        {
            let (tw, th) = compute_768p_dims(w, h);
            params.width = tw;
            params.height = th;
            params.use_custom_size = true;
        }
    }

    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    // For server-side input filenames (when local probing did not apply),
    // fetch the image from ComfyUI's `/view` endpoint to read its dimensions
    // so it follows the same shorter-side-768 sizing; falls back to ~0.9 MP
    // in the graph if probing fails or exceeds MAX_PROBE_IMAGE_BYTES.
    if !params.use_custom_size {
        let probe_src = first_source.as_ref().or(last_source.as_ref());
        if let Some(InputImageSource::ServerFilename(name)) = probe_src
            && let Some((w, h)) = probe_server_image_dims(&client, &base, name).await
        {
            let (tw, th) = compute_768p_dims(w, h);
            params.width = tw;
            params.height = th;
            params.use_custom_size = true;
        }
    }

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
    let attachments = ctx.attachments.clone();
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
            parent_image_id: None,
        },
        move |base, saved| {
            let (videos, last_frames) =
                partition_video_outputs(saved, &save_video_node_id, &save_last_frame_node_id);
            let frame_id = record_video_outputs(
                session_id.as_deref(),
                attachments.as_deref(),
                &params,
                &videos,
                &last_frames,
            );
            format_video_result(base, &params, &videos, &last_frames, frame_id)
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
/// model list, honoring `video_model_prefixes` when configured.
fn pick_ref2va_unet(unets: &[String], prefixes: &[String]) -> Option<String> {
    let matches_prefix = |name: &str| {
        prefixes.is_empty() || prefixes.iter().any(|p| name.starts_with(p.as_str()))
    };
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
        .with_context(|| "Failed to GET ComfyUI /object_info/UNETLoader for ref2va auto-discovery")?;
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

    if let Some(found) = pick_ref2va_unet(&unets, &ctx.config.comfyui.video_model_prefixes) {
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
fn build_minimax_h3_ref_graph(p: &ResolvedRefVideo) -> BuiltVideoGraph {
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

    // Video + audio decoding, muxing, and lossless final-frame capture.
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
        save_video_id.clone(),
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

    let last_frame_slice_id = new_id();
    graph.insert(
        last_frame_slice_id.clone(),
        json!({
            "class_type": "ImageFromBatch",
            "inputs": {
                "image": [decode_video_id, 0],
                "batch_index": p.base.length.saturating_sub(1),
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
                "filename_prefix": last_frame_filename_prefix(&p.base.filename_prefix)
            }
        }),
    );

    BuiltVideoGraph {
        graph: Value::Object(graph),
        save_video_node_id: save_video_id,
        save_last_frame_node_id: save_last_frame_id,
    }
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

fn format_ref_video_result(
    base: &Url,
    p: &ResolvedRefVideo,
    videos: &[&SavedMedia],
    last_frames: &[&SavedMedia],
    last_frame_id: Option<u64>,
) -> String {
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
    for item in videos {
        format_saved_media(&mut out, base, std::slice::from_ref(item), "video", true);
    }
    if last_frames.iter().any(|item| item.local_path.is_some()) {
        let handle = last_frame_id
            .map(|id| format!(", handle: #{id}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "  last_frame: saved for continuation (selector: \"last_video\"{handle})"
        );
    }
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
            InputImageSource::LocalUpload(path) => probe_video(path, 15, "ref2vid").await.ok(),
            InputImageSource::ServerFilename(_) => None,
        };
        video_probes.push(probe);
    }

    // Inherit dimensions & fps from the first reference video when the caller
    // did not specify explicit `width`/`height`/`aspect_ratio`/`fps`.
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
        // (matching `img2vid` continuation and keeping `stitch` seamless). For
        // external/unrecorded reference videos, derive 768p dimensions from the
        // video's aspect ratio (shorter side fixed at 768px, capped at
        // MAX_AUTO_DIM, snapped to ×32).
        if let Some((w, h)) = recorded.as_ref().and_then(|r| r.width.zip(r.height)) {
            let prev = LastGeneratedVideo {
                video_path: Some(first_vid_path.clone()),
                last_frame_path: None,
                width: Some(w),
                height: Some(h),
                fps: prev_fps,
            };
            inherit_last_video_settings(args, &mut base_params, &prev)?;
        } else {
            if !base_params.use_custom_size
                && let Some(p) = probed
                && let (Some(w), Some(h)) = (p.width, p.height)
                && w >= MIN_DIM
                && h >= MIN_DIM
            {
                let (tw, th) = compute_768p_dims(w, h);
                base_params.width = tw;
                base_params.height = th;
                base_params.use_custom_size = true;
            }
            let prev_fps_only = LastGeneratedVideo {
                video_path: Some(first_vid_path.clone()),
                last_frame_path: None,
                width: None,
                height: None,
                fps: prev_fps,
            };
            inherit_last_video_settings(args, &mut base_params, &prev_fps_only)?;
        }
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
        let server_filename =
            upload_source(&client, &base, src, timeouts.download_secs).await?;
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

    let built = build_minimax_h3_ref_graph(&resolved);
    let label = format_prompt_label_str("ref2vid", &resolved.base.prompt);
    let queued_summary = format_ref_video_queued(&resolved);
    let output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let session_id = ctx.session_id.clone();
    let attachments = ctx.attachments.clone();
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
            tool_name: "video_gen:ref2vid",
            label,
            queued_header: "MiniMax H3 full-reference video generation",
            queued_summary,
            completion_notice: "The generated video path will appear in chat automatically once rendering finishes.",
            output_dir,
            output_keys: VIDEO_OUTPUT_KEYS,
            media_noun: "video",
            record_last_image: false,
            parent_image_id: None,
        },
        move |base, saved| {
            let (videos, last_frames) =
                partition_video_outputs(saved, &save_video_node_id, &save_last_frame_node_id);
            let frame_id = record_video_outputs(
                session_id.as_deref(),
                attachments.as_deref(),
                &resolved.base,
                &videos,
                &last_frames,
            );
            format_ref_video_result(base, &resolved, &videos, &last_frames, frame_id)
        },
    )
    .await
}

/// Query ComfyUI's live `/object_info` endpoint and report every available
/// model-file option exposed by the loader nodes used in the MiniMax H3
/// pipeline (UNET / CLIP / VAE / LoRA). This lets the tool discover what is
/// actually installed on the server instead of relying only on the hardcoded
/// `DEFAULT_*` filenames.
async fn run_list_models(args: &VideoGenArgs, ctx: &ToolContext) -> Result<String> {
    let timeouts = ComfyTimeouts::for_videos(args.timeout_secs, &ctx.config.comfyui);
    let (client, base) = build_client(&args.server_url, ctx).await?;

    let url = api_url(&base, "object_info")?;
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
        "auto (matches input frame, ~0.9 MP fallback)".to_string()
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
    last_frame_id: Option<u64>,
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
    if last_frames.iter().any(|item| item.local_path.is_some()) {
        let handle = last_frame_id
            .map(|id| format!(", handle: #{id}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "  last_frame: saved for continuation (selector: \"last_video\"{handle})"
        );
    }
    out.trim_end().to_string()
}

// ── Tool wiring ──────────────────────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "video_gen";
    const DESCRIPTION: &'static str = "Generate videos with native stereo audio via a local or remote ComfyUI server using MiniMax H3 (configured under `[comfyui]` in config), plus local `ffmpeg` helpers for frame extraction and stitching. Every `txt2vid`, `img2vid`, and `ref2vid` run also captures a lossless PNG of the video's final frame so it can be inspected (e.g. with `image_analyze`) or used directly to continue the video. Actions: `txt2vid` (text-to-video with audio, t2va; default 1344x768, 5s @ 24fps), `img2vid` (first-frame and/or last-frame image-to-video with audio, fl2va; pass `first_frame=` and/or `last_frame=` — accepts local paths, ComfyUI filenames, or session selectors `attachment`, `attachment:1`, `last_generated`, `last_video` / `last_video:last_frame`; passing `last_video` continues from the previous video's captured final frame while preserving its exact dimensions and fps unless overridden; omitting both uses the latest TUI attachment or last generated image; auto-matches the input aspect ratio with the shorter side fixed at 768px (capped at 2048px on the longer side; falls back to ~0.9 MP if dimensions cannot be probed) unless `width`/`height`/`aspect_ratio` are specified), `ref2vid` (Full-Reference mode, ref2va via `MiniMaxH3ReferenceToVideo`; accepts up to 9 `ref_images` [`<Picture 1..9>`], up to 3 `ref_videos` [`<Video 1..3>`, 2–15s @ 24fps; `include_video_audio=true` by default pairs each soundtrack as `<Audio j>`], and up to 3 standalone `ref_audios` [`<Audio j>` after video soundtracks]; auto-discovers a `*ref2va*` UNET from ComfyUI or uses `[comfyui] ref_unet_name` / `unet_name=`; use the 6-section Full-Reference prompt format from the `video_gen` knowledge collection's Full-Reference Mode Prompt Guide), `extract_frame` (extract `frame=\"last\"|\"first\"|\"-N\"|\"<index>\"` or `timestamp=<secs>` from any local video or `last_video`/`video:N` into a PNG via `ffmpeg`), `stitch` (concatenate 2+ clips from `videos=[...]` or all clips generated in this session into one MP4 via `ffmpeg`, trimming `trim_seam_frames` duplicate leading frames — default 1; use `0` for `ref2vid` continuations or hard cuts — and applying a sync-locked stereo audio crossfade), `list_models` (query ComfyUI's live `/object_info` endpoint and report every available model grouped by UNET / CLIP / VAE / LoRA). Set `turbo=true` to enable the 8-step turbo LoRA (default `false`, 20 steps), and stack additional LoRAs via `lora_name` or `loras=[...]`. In interactive sessions, generation submits immediately and polls/downloads asynchronously in the background (pass `wait=true` to block until completion). Use `/jobs` to inspect or cancel Archon background tasks, or `comfyui` (`queue`, `history`, `interrupt`) to inspect/control ComfyUI directly.";
    const SUBACTIONS: &'static [&'static str] = &[
        "txt2vid",
        "img2vid",
        "ref2vid",
        "extract_frame",
        "stitch",
        "list_models",
    ];
    const DEFAULT_ACTION: Option<&'static str> = None;
    const PARAM_HINT: &'static str = "<txt2vid|img2vid|ref2vid|extract_frame|stitch|list_models> [prompt=...|video=...|videos=[...]] [first_frame=...] [last_frame=...] [ref_images=[...]] [ref_videos=[...]] [ref_audios=[...]] [include_video_audio=true] [ref_image_size=match|max] [frame=last|-2|0|timestamp=..] [trim_seam_frames=1] [audio_crossfade_ms=..] [output=..] [duration=5.0] [width=..] [height=..] [aspect_ratio=16:9]";
    const SHORT_SUMMARY: &'static str = "Generate videos with native audio via ComfyUI MiniMax H3 (txt2vid, img2vid, ref2vid), extract frames, and stitch clips.";
    type Args = VideoGenArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("") {
            "txt2vid" | "ref2vid" => &["prompt"],
            "img2vid" => &["prompt", "first_frame", "last_frame"],
            "extract_frame" => &["video", "frame"],
            "stitch" => &["output"],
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
            "extract_frame" => {
                let frame = args
                    .get("frame")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(ts) = args.get("timestamp").and_then(Value::as_f64) {
                    Some(format!("extract_frame @{ts:.2}s"))
                } else if let Some(f) = frame {
                    Some(format!("extract_frame [{f}]"))
                } else {
                    Some("extract_frame [last]".to_string())
                }
            }
            "stitch" => {
                let count = args
                    .get("videos")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                if count > 0 {
                    Some(format!("stitch ({count} clips)"))
                } else {
                    Some("stitch".to_string())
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
            VideoGenAction::Ref2Vid => run_ref2vid(&args, ctx).await,
            VideoGenAction::ExtractFrame => run_extract_frame(&args, ctx).await,
            VideoGenAction::Stitch => run_stitch(&args, ctx).await,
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
        assert_eq!(compute_768p_dims(2000, 20), (2048, 64));
        assert_eq!(compute_768p_dims(20, 2000), (64, 2048));
        assert_eq!(compute_768p_dims(0, 100), (DEFAULT_WIDTH, DEFAULT_HEIGHT));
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
        assert_eq!(resize["inputs"]["resize_type.width"], 768);
        assert_eq!(resize["inputs"]["resize_type.height"], 1152);

        let h3 = obj
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ImageToVideo")
            .unwrap();
        assert_eq!(h3["inputs"]["width"], 768);
        assert_eq!(h3["inputs"]["height"], 1152);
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
                registry_id: None,
            },
            SavedMedia {
                node_id: "16".into(),
                filename: "MiniMax_H3_lastframe_00001_.png".into(),
                subfolder: "video".into(),
                typ: "output".into(),
                local_path: Some(PathBuf::from("/tmp/MiniMax_H3_lastframe_00001_.png")),
                download_error: None,
                metadata: None,
                registry_id: None,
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
                registry_id: None,
            },
            SavedMedia {
                node_id: "100".into(),
                filename: "extra_clip.mp4".into(),
                subfolder: "".into(),
                typ: "output".into(),
                local_path: None,
                download_error: None,
                metadata: None,
                registry_id: None,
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
                last_frame_path: Some(frame_path.clone()),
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
                "/api/upload/image",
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
                "/api/prompt",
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
                "/api/history/h3-chain-1",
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
                "/api/history/h3-chain-2",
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
                "/api/view",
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
            clip1_out.contains("last_frame: saved for continuation"),
            "{clip1_out}"
        );
        assert!(
            !clip1_out.contains(&clip1_frame.display().to_string()),
            "last_frame PNG path should not be emitted inline: {clip1_out}"
        );
        assert!(clip1_vid.is_file());
        assert!(clip1_frame.is_file());

        let recorded = last_generated_video("sess-chain-e2e").unwrap();
        assert_eq!(recorded.video_path.as_deref(), Some(clip1_vid.as_path()));
        assert_eq!(
            recorded.last_frame_path.as_deref(),
            Some(clip1_frame.as_path())
        );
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
            clip2_out.contains("last_frame: saved for continuation"),
            "{clip2_out}"
        );
        assert!(
            !clip2_out.contains(&clip2_frame.display().to_string()),
            "last_frame PNG path should not be emitted inline: {clip2_out}"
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
            "continuation should inherit exact dimensions instead of 768p auto-size"
        );
        let h3 = g2
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ImageToVideo")
            .unwrap();
        assert_eq!(h3["inputs"]["width"], 1344);
        assert_eq!(h3["inputs"]["height"], 768);

        // Session now tracks clip 2's last frame for clip 3 chaining!
        let recorded2 = last_generated_video("sess-chain-e2e").unwrap();
        assert_eq!(
            recorded2.last_frame_path.as_deref(),
            Some(clip2_frame.as_path())
        );

        server.abort();
    }

    #[test]
    fn inherit_last_video_settings_respects_explicit_overrides() {
        let prev = LastGeneratedVideo {
            video_path: None,
            last_frame_path: Some(PathBuf::from("/tmp/last.png")),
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
        assert_eq!(p_override.width, 768);
        assert_eq!(p_override.height, 1152);
        assert_eq!(p_override.fps, 24.0);
    }

    #[test]
    fn parse_frame_selector_covers_keywords_offsets_indices_timestamps_and_errors() {
        assert_eq!(parse_frame_selector("", None).unwrap(), FrameSelector::Last);
        assert_eq!(
            parse_frame_selector("last", None).unwrap(),
            FrameSelector::Last
        );
        assert_eq!(
            parse_frame_selector("-1", None).unwrap(),
            FrameSelector::Last
        );
        assert_eq!(
            parse_frame_selector("FIRST", None).unwrap(),
            FrameSelector::First
        );
        assert_eq!(
            parse_frame_selector("0", None).unwrap(),
            FrameSelector::First
        );
        assert_eq!(
            parse_frame_selector("-3", None).unwrap(),
            FrameSelector::FromEnd(3)
        );
        assert_eq!(
            parse_frame_selector("42", None).unwrap(),
            FrameSelector::Index(42)
        );
        assert_eq!(
            parse_frame_selector("", Some(2.5)).unwrap(),
            FrameSelector::Timestamp(2.5)
        );
        assert_eq!(
            parse_frame_selector("", Some(-0.5)).unwrap(),
            FrameSelector::Timestamp(-0.5)
        );

        // Mutually exclusive `frame` + `timestamp`, non-finite timestamp, and garbage frame fail.
        assert!(parse_frame_selector("last", Some(1.0)).is_err());
        assert!(parse_frame_selector("", Some(f64::NAN)).is_err());
        assert!(parse_frame_selector("middle", None).is_err());
    }

    #[test]
    fn parse_ffprobe_json_extracts_video_and_audio_metadata() {
        let payload = json!({
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1344,
                    "height": 768,
                    "avg_frame_rate": "24/1",
                    "r_frame_rate": "24/1",
                    "nb_frames": "124",
                    "duration": "5.166667"
                },
                {
                    "codec_type": "audio",
                    "sample_rate": "48000",
                    "channels": 2
                }
            ],
            "format": {
                "duration": "5.170000"
            }
        });
        let info = parse_ffprobe_json(&payload.to_string()).unwrap();
        assert_eq!(info.width, Some(1344));
        assert_eq!(info.height, Some(768));
        assert_eq!(info.fps, Some(24.0));
        assert_eq!(info.frame_count, Some(124));
        assert!((info.duration.unwrap() - 5.166667).abs() < 1e-6);
        assert!(info.has_audio);

        // Video-only stream without nb_frames falls back to format duration.
        let silent = json!({
            "streams": [{
                "codec_type": "video",
                "width": 640,
                "height": 360,
                "avg_frame_rate": "30000/1001"
            }],
            "format": { "duration": "4.0" }
        });
        let info2 = parse_ffprobe_json(&silent.to_string()).unwrap();
        assert!(!info2.has_audio);
        assert_eq!(info2.frame_count, None);
        assert_eq!(info2.duration, Some(4.0));
        assert!((info2.fps.unwrap() - 29.97002997).abs() < 1e-4);
    }

    #[test]
    fn build_extract_frame_args_handles_all_selector_modes() {
        let probe = VideoProbeInfo {
            width: Some(1344),
            height: Some(768),
            fps: Some(24.0),
            frame_count: Some(124),
            duration: Some(5.167),
            has_audio: true,
        };
        let vid = Path::new("/tmp/clip.mp4");
        let out = Path::new("/tmp/frame.png");

        // Last frame on >3s clip seeks near EOF with `-sseof -2`.
        let last_args =
            build_extract_frame_args(vid, out, FrameSelector::Last, &probe, Some(124)).unwrap();
        assert!(last_args.windows(2).any(|w| w == ["-sseof", "-2"]));
        assert!(last_args.windows(2).any(|w| w == ["-update", "1"]));

        // Negative offset `-3` resolves to frame index 124 - 3 = 121.
        let end3_args =
            build_extract_frame_args(vid, out, FrameSelector::FromEnd(3), &probe, Some(124))
                .unwrap();
        assert!(end3_args.iter().any(|a| a == "select=eq(n\\,121)"));

        // Out-of-range index or timestamp fails cleanly.
        assert!(
            build_extract_frame_args(vid, out, FrameSelector::Index(124), &probe, Some(124))
                .is_err()
        );
        assert!(
            build_extract_frame_args(vid, out, FrameSelector::FromEnd(125), &probe, Some(124))
                .is_err()
        );
        assert!(
            build_extract_frame_args(vid, out, FrameSelector::Timestamp(9.0), &probe, Some(124))
                .is_err()
        );
    }

    #[test]
    fn build_stitch_filter_complex_handles_sync_locked_crossfade_scale_and_mixed_audio() {
        let clip1 = VideoProbeInfo {
            width: Some(1344),
            height: Some(768),
            fps: Some(24.0),
            frame_count: Some(124),
            duration: Some(5.166667),
            has_audio: true,
        };
        let clip2 = VideoProbeInfo {
            width: Some(1280),
            height: Some(704),
            fps: Some(24.0),
            frame_count: Some(124),
            duration: Some(5.166667),
            has_audio: true,
        };

        // Default seam trim = 1 frame, auto crossfade = 1/24s ≈ 41.67ms → zero audio pre-trim.
        let plan = build_stitch_filter_complex(&[clip1.clone(), clip2.clone()], 1, None).unwrap();
        assert!(plan.has_audio);
        assert!((plan.effective_crossfade_ms - 1000.0 / 24.0).abs() < 1e-6);
        assert!(plan.filter_complex.contains("[1:v]trim=start_frame=1,setpts=PTS-STARTPTS"));
        // Clip 2 differs in resolution → auto-scaled & padded to Clip 1's 1344x768 canvas.
        assert!(plan.filter_complex.contains("scale=1344:768:force_original_aspect_ratio=decrease"));
        assert!(plan.filter_complex.contains("pad=1344:768:(ow-iw)/2:(oh-ih)/2"));
        assert!(plan.filter_complex.contains("[v0][v1]concat=n=2:v=1:a=0[vout]"));
        assert!(plan.filter_complex.contains("[a0][a1]acrossfade=d=0.041667:c1=tri:c2=tri[aout]"));
        assert!(!plan.filter_complex.contains("atrim=start="));

        // Hard cut (`audio_crossfade_ms = Some(0)`) trims audio by 1/24s to keep sync and uses concat.
        let hard = build_stitch_filter_complex(&[clip1.clone(), clip2.clone()], 1, Some(0)).unwrap();
        assert_eq!(hard.effective_crossfade_ms, 0.0);
        assert!(hard.filter_complex.contains("atrim=start=0.041667"));
        assert!(hard.filter_complex.contains("[a0][a1]concat=n=2:v=0:a=1[aout]"));

        // Mixed audio + silent clip synthesizes silence for the silent clip.
        let silent = VideoProbeInfo {
            has_audio: false,
            ..clip1.clone()
        };
        let mixed = build_stitch_filter_complex(&[clip1.clone(), silent], 1, None).unwrap();
        assert!(mixed.has_audio);
        assert!(mixed.filter_complex.contains("anullsrc=channel_layout=stereo:sample_rate=48000"));

        // Video-only clips skip all audio filters.
        let s1 = VideoProbeInfo {
            has_audio: false,
            ..clip1.clone()
        };
        let s2 = VideoProbeInfo {
            has_audio: false,
            ..clip1.clone()
        };
        let vid_only = build_stitch_filter_complex(&[s1, s2], 1, None).unwrap();
        assert!(!vid_only.has_audio);
        assert!(!vid_only.filter_complex.contains("[aout]"));

        // Validation: <2 clips, crossfade > max, or trimming >= frame_count fails cleanly.
        assert!(build_stitch_filter_complex(std::slice::from_ref(&clip1), 1, None).is_err());
        assert!(build_stitch_filter_complex(&[clip1.clone(), clip2.clone()], 1, Some(5000)).is_err());
        assert!(build_stitch_filter_complex(&[clip1, clip2], 124, None).is_err());
    }

    #[test]
    fn resolve_input_video_handles_selectors_bare_names_and_paths() {
        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_video_ctx(Some("sess-vid-resolve"), None, out_dir.path());

        assert!(resolve_input_video("", &ctx).is_err());
        assert!(resolve_input_video("last_video", &ctx).is_err());

        let v1 = out_dir.path().join("clip1.mp4");
        let v2 = out_dir.path().join("clip2.mp4");
        std::fs::write(&v1, b"mp4-1").unwrap();
        std::fs::write(&v2, b"mp4-2").unwrap();

        record_generated_video(
            Some("sess-vid-resolve"),
            LastGeneratedVideo {
                video_path: Some(v1.clone()),
                last_frame_path: None,
                width: Some(640),
                height: Some(360),
                fps: Some(24.0),
            },
        );
        record_generated_video(
            Some("sess-vid-resolve"),
            LastGeneratedVideo {
                video_path: Some(v2.clone()),
                last_frame_path: None,
                width: Some(640),
                height: Some(360),
                fps: Some(24.0),
            },
        );

        assert_eq!(resolve_input_video("", &ctx).unwrap(), v2);
        assert_eq!(resolve_input_video("last_video", &ctx).unwrap(), v2);
        assert_eq!(resolve_input_video("@video:last", &ctx).unwrap(), v2);
        assert_eq!(resolve_input_video("video:1", &ctx).unwrap(), v1);
        assert_eq!(resolve_input_video("video:2", &ctx).unwrap(), v2);
        assert!(resolve_input_video("video:3", &ctx).is_err());
        assert!(resolve_input_video("video:0", &ctx).is_err());

        let canon_v1 = dunce::canonicalize(&v1).unwrap();
        assert_eq!(resolve_input_video("clip1.mp4", &ctx).unwrap(), canon_v1);
        assert_eq!(
            resolve_input_video(&v1.to_string_lossy(), &ctx).unwrap(),
            canon_v1
        );

        // Non-video extensions are rejected.
        let txt = out_dir.path().join("notes.txt");
        std::fs::write(&txt, b"hello").unwrap();
        assert!(resolve_input_video("notes.txt", &ctx).is_err());
    }

    #[test]
    fn extract_frame_and_stitch_metadata_and_positional_keys() {
        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("extract_frame", &map), &["action"]);
        assert_eq!(Tool::positional_keys("stitch", &map), &["action"]);
        map.insert("action".into(), json!("extract_frame"));
        assert_eq!(Tool::positional_keys("clip.mp4", &map), &["video", "frame"]);

        assert_eq!(
            Tool::header_label(&json!({ "action": "extract_frame", "frame": "-2" })).as_deref(),
            Some("extract_frame [-2]")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "extract_frame", "timestamp": 1.25 })).as_deref(),
            Some("extract_frame @1.25s")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "stitch", "videos": ["a.mp4", "b.mp4"] }))
                .as_deref(),
            Some("stitch (2 clips)")
        );
    }

    #[tokio::test]
    async fn ffmpeg_extract_frame_and_stitch_end_to_end() {
        // Verify ffmpeg & ffprobe are installed before running real media tests.
        let has_ffmpeg = std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        let has_ffprobe = std::process::Command::new("ffprobe")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !has_ffmpeg || !has_ffprobe {
            return;
        }

        let out_dir = tempfile::tempdir().unwrap();
        let clip1 = out_dir.path().join("clip1.mp4");
        let clip2 = out_dir.path().join("clip2.mp4");

        // Synthesize two 1.0s @ 24fps (24-frame) 160x128 clips with stereo audio:
        // clip1 is solid red (440 Hz tone), clip2 is solid blue (550 Hz tone).
        for (path, color, freq) in [
            (&clip1, "red", "440"),
            (&clip2, "blue", "550"),
        ] {
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=c={color}:s=160x128:r=24:d=1.0"),
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("sine=frequency={freq}:sample_rate=48000:duration=1.0"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-ac",
                    "2",
                    &path.to_string_lossy(),
                ])
                .status()
                .unwrap();
            assert!(status.success(), "failed to synthesize test clip");
        }

        let ctx = test_video_ctx(Some("sess-ffmpeg-e2e"), None, out_dir.path());
        for path in [&clip1, &clip2] {
            record_generated_video(
                Some("sess-ffmpeg-e2e"),
                LastGeneratedVideo {
                    video_path: Some(path.clone()),
                    last_frame_path: None,
                    width: Some(160),
                    height: Some(128),
                    fps: Some(24.0),
                },
            );
        }

        // 1. Extract last frame of `last_video` (clip2, solid blue).
        let ex_last_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": "last_video",
            "frame": "last"
        }))
        .unwrap();
        let ex_out = run_extract_frame(&ex_last_args, &ctx).await.unwrap();
        assert!(ex_out.contains("dimensions: 160x128"), "{ex_out}");
        let png_line = ex_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .expect("expected image: path");
        let extracted = image::open(png_line).unwrap().to_rgb8();
        assert_eq!(extracted.dimensions(), (160, 128));
        // Solid blue pixel (allow minor YUV420p conversion variance).
        let px = extracted.get_pixel(80, 64);
        assert!(px[2] > 200 && px[0] < 40, "expected blue pixel, got {px:?}");

        // 2. Extract `-3` frame from clip1 (`video:1`, solid red).
        let ex_end3_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": "video:1",
            "frame": "-3"
        }))
        .unwrap();
        let ex_red_out = run_extract_frame(&ex_end3_args, &ctx).await.unwrap();
        let red_png = ex_red_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .expect("expected image: path");
        let red_img = image::open(red_png).unwrap().to_rgb8();
        let rpx = red_img.get_pixel(80, 64);
        assert!(rpx[0] > 200 && rpx[2] < 40, "expected red pixel, got {rpx:?}");

        // 3. Stitch session videos (omitting `videos` auto-selects clip1 + clip2).
        // Default `trim_seam_frames = 1` → 24 + (24 - 1) = 47 frames total!
        let stitch_args: VideoGenArgs = serde_json::from_value(json!({
            "action": "stitch"
        }))
        .unwrap();
        let stitch_out = run_stitch(&stitch_args, &ctx).await.unwrap();
        assert!(
            stitch_out.contains("Stitched 2 video(s) into a single MP4."),
            "{stitch_out}"
        );
        assert!(stitch_out.contains("trim_seam_frames=1"), "{stitch_out}");
        assert!(stitch_out.contains("audio=stereo"), "{stitch_out}");

        let stitched_path = stitch_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .expect("expected video: path");
        let stitched_probe = probe_video(Path::new(stitched_path), 30, "test").await.unwrap();
        assert_eq!(stitched_probe.width, Some(160));
        assert_eq!(stitched_probe.height, Some(128));
        assert_eq!(stitched_probe.frame_count, Some(47));
        assert!(stitched_probe.has_audio);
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
        let fl_only = vec![
            "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors".to_string(),
        ];
        assert_eq!(pick_ref2va_unet(&fl_only, &[]), None);
    }

    #[test]
    fn build_minimax_h3_ref_graph_wires_autogrow_keys_and_lossless_last_frame() {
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

        let built = build_minimax_h3_ref_graph(&resolved);
        let obj = built.graph.as_object().unwrap();

        let h3 = obj
            .values()
            .find(|v| v["class_type"] == "MiniMaxH3ReferenceToVideo")
            .unwrap();
        let inputs = h3["inputs"].as_object().unwrap();
        assert_eq!(inputs["width"], 1344);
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

        // Verify lossless last-frame capture branch is attached.
        let slice = obj
            .values()
            .find(|v| v["class_type"] == "ImageFromBatch")
            .unwrap();
        assert_eq!(slice["inputs"]["batch_index"], 72);
        assert_eq!(slice["inputs"]["length"], 1);
        assert_eq!(obj[&built.save_video_node_id]["class_type"], "SaveVideo");
        assert_eq!(
            obj[&built.save_last_frame_node_id]["class_type"],
            "SaveImage"
        );

        // Verify ordinal reference mapping matches MiniMaxH3ReferenceToVideo's order.
        let mut binding_text = String::new();
        format_ref_bindings(&mut binding_text, &resolved);
        assert!(binding_text.contains("<Picture 1>: char.png"), "{binding_text}");
        assert!(binding_text.contains("<Picture 2>: scene.png"), "{binding_text}");
        assert!(
            binding_text.contains("<Video 1>: clip1.mp4 (soundtrack -> <Audio 1>)"),
            "{binding_text}"
        );
        assert!(
            binding_text.contains("<Video 2>: silent_cam.mp4 (video only)"),
            "{binding_text}"
        );
        assert!(binding_text.contains("<Audio 2>: voice.wav"), "{binding_text}");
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
    async fn ref2vid_auto_discovers_unet_uploads_refs_inherits_dims_and_captures_last_frame() {
        use axum::{
            Router,
            extract::Query,
            routing::{get, post},
        };
        use std::collections::HashMap;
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
                                },
                                "20": {
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_lastframe_00001_.png",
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
                                },
                                "19": {
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_lastframe_00002_.png",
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
                                },
                                "19": {
                                    "images": [{
                                        "filename": "MiniMax_H3_ref_lastframe_00003_.png",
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
                get(|Query(params): Query<HashMap<String, String>>| async move {
                    let fname = params.get("filename").cloned().unwrap_or_default();
                    if fname.ends_with(".png") {
                        b"\x89PNG\r\n\x1a\nref_lastframe".to_vec()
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
        let prev_clip = out_dir.path().join("prev_portrait.mp4");
        let ref_img = out_dir.path().join("ref_char.png");
        let ref_aud = out_dir.path().join("ref_voice.wav");
        std::fs::write(&prev_clip, b"fake-mp4").unwrap();
        std::fs::write(&ref_img, b"\x89PNG\r\n\x1a\nfake").unwrap();
        std::fs::write(&ref_aud, b"RIFFfakewav").unwrap();

        let mut ctx = test_video_ctx(Some("sess-ref2vid-e2e"), None, out_dir.path());
        ctx.config.comfyui.video_model_prefixes = vec!["minimax_h3/".into()];

        record_generated_video(
            Some("sess-ref2vid-e2e"),
            LastGeneratedVideo {
                video_path: Some(prev_clip.clone()),
                last_frame_path: None,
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
            let unet = g1.values().find(|v| v["class_type"] == "UNETLoader").unwrap();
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

        // Lossless last frame from ref2vid was captured & recorded for further chaining!
        let rec = last_generated_video("sess-ref2vid-e2e").unwrap();
        assert_eq!(
            rec.last_frame_path.as_deref(),
            Some(out_dir.path().join("MiniMax_H3_ref_lastframe_00001_.png").as_path())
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
        assert!(out2.contains("minimax_h3/custom_ref2va.safetensors"), "{out2}");
        assert!(out2.contains("(video only)"), "{out2}");
        {
            let graphs = submitted_graphs.lock().unwrap();
            let g2 = graphs[1].as_object().unwrap();
            let unet = g2.values().find(|v| v["class_type"] == "UNETLoader").unwrap();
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

        // Run 3: external (unrecorded) 1280x720 reference video derives 768p dims (1376x768).
        let ext_clip = out_dir.path().join("external_720p.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=1280x720:r=24:d=0.2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                &ext_clip.to_string_lossy(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "failed to synthesize external 720p clip");
        let args3: VideoGenArgs = serde_json::from_value(json!({
            "action": "ref2vid",
            "prompt": "Follow motion from external 720p clip.",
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
        }

        server.abort();
    }
}
