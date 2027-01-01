//! `video_ops` — deterministic, offline local video manipulation via `ffmpeg` / `ffprobe`.
//!
//! This is the local-processing counterpart to [`super::video_gen`] (which runs
//! ComfyUI generative workflows). All `ffmpeg` operations live here:
//! - `info`: inspect resolution, fps (including VFR detection), frames, duration, codecs, and audio via `ffprobe`
//! - `retime`: convert frame rate to CFR (default 24 fps, drop/dup or motion-interpolated), with optional single-pass trim/resize/mute
//! - `trim`: cut a segment (`accurate` frame-exact re-encode or `fast` stream-copy)
//! - `resize`: scale to target dimensions with even-pixel snapping (`contain`, `cover`, `pad`, `stretch`)
//! - `crop`: crop an exact rectangular region
//! - `transform`: rotate (90/180/270°) and/or flip (horizontal/vertical)
//! - `speed`: speed up or slow down playback with pitch-synced `atempo` audio
//! - `audio`: `extract` soundtrack (`.wav`/`.mp3`/`.flac`/`.aac`/`.ogg`), `strip` audio (lossless video copy), or `replace` audio track
//! - `transcode`: single-pass container/codec conversion (`mp4`/`webm`/`mkv`/`mov`/`gif`) with optional trim/fps/resize/crf/mute
//! - `extract_frame`: extract any frame (`last`, `first`, `-N`, 0-based index, or `timestamp`) as a lossless PNG
//! - `stitch`: join 2+ clips with duplicate seam-frame trimming and sync-locked stereo audio crossfade
//! - `encode_frames`: encode an image sequence (directory or glob pattern) into a video at a target fps — alpha-preserving (`mkv` default [FFV1], plus `webm`/`mov`, and `gif` by default) or background-flattened (`mp4`, or `gif` with explicit `background`), with optional audio mux

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{
        canonical_if_under_root, create_media_temp_dir, record_generated_image_path,
        resolve_image_output_dir, resolve_input_audio_local, resolve_input_video,
        resolve_media_temp_dir, resolve_video_output_dir, session_generated_video_files,
        unique_derived_output_path, unique_tagged_output_path,
    },
    video_media::{
        DEFAULT_FFMPEG_TIMEOUT_SECS, VideoProbeInfo, count_video_frames, pix_fmt_has_alpha,
        probe_video, resolve_local_audio_output_path, resolve_local_output_path, run_media_process,
        unique_timestamp_micros,
    },
};
use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

pub struct Tool;

const DEFAULT_TARGET_FPS: f64 = 24.0;
const DEFAULT_CRF_H264: u32 = 18;
const DEFAULT_CRF_VP9: u32 = 24;
const DEFAULT_PRESET: &str = "medium";
const DEFAULT_TRIM_SEAM_FRAMES: u32 = 1;
const MAX_AUDIO_CROSSFADE_MS: u32 = 2000;
const MAX_STITCH_INPUTS: usize = 32;
const MAX_ENCODE_FRAMES: usize = 100_000;
const ENCODE_FRAMES_TIMEOUT_SECS: u64 = 600;
const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];

// ── Actions & Args ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum VideoOpsAction {
    /// Inspect video/audio metadata via `ffprobe` (resolution, fps, VFR check,
    /// frame count, duration, codecs, pixel format, audio stream, file size).
    #[default]
    Info,
    /// Convert frame rate to CFR (defaults to `24` fps; supports `drop` or
    /// `interpolate` modes plus optional single-pass `start`/`end`/`duration`,
    /// `width`/`height`, `crf`, and `mute`).
    Retime,
    /// Cut a time segment (`start`, `end`, or `duration`) using frame-exact
    /// `accurate` re-encoding (default) or `fast` stream-copy.
    Trim,
    /// Scale video dimensions (even-pixel snapped for x264/yuv420p; supports
    /// `contain`, `cover`, `pad`, or `stretch` fit modes).
    Resize,
    /// Crop an exact rectangular region (`x`, `y`, `width`, `height`).
    Crop,
    /// Rotate (`90`, `180`, `270` degrees) and/or flip (`horizontal`, `vertical`).
    Transform,
    /// Change playback speed (`factor` in `0.1..=10.0`) with synced `atempo` audio.
    Speed,
    /// Manage audio tracks: `extract` soundtrack to audio file, `strip` audio
    /// losslessly, or `replace` audio track with `audio_input`.
    Audio,
    /// Single-pass format/codec transcode (`mp4`, `webm`, `mkv`, `mov`, `gif`)
    /// with optional `start`/`end`/`duration`, `fps`, `width`/`height`, `crf`, `mute`.
    Transcode,
    /// Extract a single frame (`last`, `first`, `-N`, 0-based index, or
    /// `timestamp`) from a local video as a lossless PNG.
    #[serde(rename = "extract_frame")]
    ExtractFrame,
    /// Stitch 2+ local video clips into one MP4 with duplicate seam-frame
    /// trimming and sync-locked stereo audio crossfade.
    Stitch,
    /// Encode an image sequence (directory or glob pattern) into a video at a
    /// target fps. `mkv` (default, FFV1 `yuva420p`), `webm`, `mov` (and `gif` by
    /// default) preserve alpha; `mp4` (and `gif` when `background` is set) flatten
    /// onto `background`. Optional `audio_input` mux.
    EncodeFrames,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoOpsArgs {
    /// The `video_ops` action to run (`info`, `retime`, `trim`, `resize`,
    /// `crop`, `transform`, `speed`, `audio`, `transcode`, `extract_frame`,
    /// `stitch`, or `encode_frames`). Defaults to `info`.
    #[serde(default)]
    action: VideoOpsAction,
    /// Input video: a local path (workspace, configured video/audio output
    /// directory, temp dir, `read_roots`, or an attached session video), a bare
    /// filename inside `video_output_dir`, or a session selector (`"v#1"`,
    /// `"last_video"`, `"video:1"`, `"last_edited_video"`, `"last_attached_video"`).
    /// Omitting defaults to `"last_video"`.
    #[serde(default)]
    video: String,
    /// Ordered list of 2+ input videos for `stitch` (paths, bare filenames, or
    /// session selectors). Omitting stitches all `video_gen` clips generated in
    /// this session in chronological order.
    #[serde(default)]
    videos: Vec<String>,
    /// Output file path — omit for normal outputs so files go to the
    /// configured video output directory (`~/.cache/archon/videos` by default;
    /// audio output dir for `audio` extraction). For multi-file scratch batches
    /// (e.g. `extract_frame` → `image_ops` → `encode_frames`), pass an
    /// **absolute** path under `/tmp/<subdir>/` (e.g. `/tmp/vidbg/f000.png`).
    /// Relative paths resolve against the workspace root — never use them for
    /// temp/scratch files. Ignored for `info`.
    #[serde(default)]
    output: String,
    /// Overwrite the input video in place (via atomic temp-file swap) instead
    /// of writing a new file. Only valid for single-input video transforms
    /// (`retime`, `trim`, `resize`, `crop`, `transform`, `speed`, `transcode`,
    /// and `audio` `strip`/`replace`).
    #[serde(default)]
    in_place: bool,

    // ── retime / transcode / trim ───────────────────────────────────────────
    /// Target frame rate for `retime` (default `24.0`) or optional CFR rate
    /// during `trim` (`accurate`) / `transcode`.
    #[serde(default)]
    fps: Option<f64>,
    /// Frame-rate conversion method for `retime` / `transcode`: `"drop"`
    /// (default — `fps=N` + CFR) or `"interpolate"` (motion-compensated
    /// `minterpolate`, slower).
    #[serde(default)]
    fps_mode: String,
    /// Segment start time in seconds (`>= 0`) for `trim` (or optional single-pass
    /// trim during `retime` / `transcode`).
    #[serde(default)]
    start: Option<f64>,
    /// Segment end time in seconds (`> start`) for `trim` / `retime` /
    /// `transcode`. Mutually exclusive with `duration`.
    #[serde(default)]
    end: Option<f64>,
    /// Segment duration in seconds (`> 0`) for `trim` / `retime` / `transcode`.
    /// Mutually exclusive with `end`.
    #[serde(default)]
    duration: Option<f64>,
    /// Trim mode for `trim`: `"accurate"` (default — frame-exact re-encode) or
    /// `"fast"` (`-c copy`, instant/lossless, keyframe-snapped).
    #[serde(default)]
    mode: String,

    // ── resize / crop ───────────────────────────────────────────────────────
    /// Target width in pixels for `resize`/`retime`/`transcode`, or crop width
    /// for `crop`.
    #[serde(default)]
    width: Option<u32>,
    /// Target height in pixels for `resize`/`retime`/`transcode`, or crop
    /// height for `crop`.
    #[serde(default)]
    height: Option<u32>,
    /// Preserve aspect ratio for `resize` (default `true`; `false` stretches to
    /// exact `width`×`height`).
    #[serde(default)]
    keep_aspect: Option<bool>,
    /// Fit mode for `resize`: `"contain"` (default — fit within bounds),
    /// `"cover"` (scale + center-crop), `"pad"` (scale + letterbox/pillarbox),
    /// or `"stretch"`.
    #[serde(default)]
    fit: String,
    /// Crop top-left X coordinate for `crop` (default `0`).
    #[serde(default)]
    x: Option<u32>,
    /// Crop top-left Y coordinate for `crop` (default `0`).
    #[serde(default)]
    y: Option<u32>,

    // ── transform ───────────────────────────────────────────────────────────
    /// Clockwise rotation in degrees for `transform`: `90`, `180`, or `270`.
    #[serde(default)]
    degrees: Option<u32>,
    /// Mirror direction for `transform`: `"horizontal"` or `"vertical"`.
    #[serde(default)]
    flip: String,

    // ── speed ───────────────────────────────────────────────────────────────
    /// Playback speed multiplier for `speed` (`0.1..=10.0`; e.g. `2.0` = 2×
    /// faster, `0.5` = half-speed slow motion).
    #[serde(default)]
    factor: Option<f64>,

    // ── audio ───────────────────────────────────────────────────────────────
    /// Audio operation for `audio`: `"extract"` (default — save soundtrack),
    /// `"strip"` (remove audio losslessly), or `"replace"` (mux `audio_input`).
    #[serde(default)]
    audio_mode: String,
    /// Replacement audio (or video-with-audio) source for `audio` with
    /// `audio_mode="replace"` (local path or `last_audio`/`audio:N`/`last_video`).
    #[serde(default)]
    audio_input: String,
    /// Output audio format for `audio` `extract`: `"wav"` (default), `"mp3"`,
    /// `"flac"`, `"aac"`, or `"ogg"`.
    #[serde(default)]
    audio_format: String,
    /// For `audio` `replace`: stop at the shorter of video or replacement audio
    /// (default `true`).
    #[serde(default)]
    shortest: Option<bool>,

    // ── transcode / encoding quality ────────────────────────────────────────
    /// Target container/format for `transcode`: `"mp4"` (default), `"webm"`,
    /// `"mkv"`, `"mov"`, or `"gif"`.
    #[serde(default)]
    format: String,
    /// Constant Rate Factor quality for H.264 (`0..=51`, default `18`) or VP9
    /// (`0..=63`, default `24`). Lower = higher quality.
    #[serde(default)]
    crf: Option<u32>,
    /// x264 encoding preset (`ultrafast`, `superfast`, `veryfast`, `faster`,
    /// `fast`, `medium`, `slow`, `slower`, `veryslow`; default `"medium"`).
    #[serde(default)]
    preset: String,
    /// Drop audio stream during `retime`, `trim`, `speed`, or `transcode`.
    #[serde(default)]
    mute: bool,

    // ── extract_frame ───────────────────────────────────────────────────────
    /// Frame selector for `extract_frame`: `"last"` (default), `"first"`,
    /// negative offset from end (`"-2"`, `"-3"`), or 0-based frame index
    /// (`"0"`, `"42"`). Mutually exclusive with `timestamp`.
    #[serde(default)]
    frame: String,
    /// Timestamp in seconds for `extract_frame` (non-negative from start, or
    /// negative from end such as `-0.5`). Mutually exclusive with `frame`.
    #[serde(default)]
    timestamp: Option<f64>,

    // ── stitch ──────────────────────────────────────────────────────────────
    /// Leading frames to trim from each continuation clip (clips 2..N) during
    /// `stitch` (default `1`; use `0` for unrelated hard cuts or `ref2vid`
    /// continuations).
    #[serde(default)]
    trim_seam_frames: Option<u32>,
    /// Audio crossfade duration in milliseconds across each `stitch` seam
    /// (`0..=2000`). Omitting matches the exact trimmed seam duration for zero
    /// A/V drift; `0` performs a hard audio concat.
    #[serde(default)]
    audio_crossfade_ms: Option<u32>,

    // ── encode_frames ───────────────────────────────────────────────────────
    /// Input image sequence for `encode_frames`: a directory of images or a
    /// glob pattern (e.g. `frames/*.png`, `renders/shot_*/frame_*.png`).
    /// Files are matched by image extension and sorted in natural
    /// (numeric-aware) order.
    #[serde(default)]
    frames: String,
    /// Background color used to flatten alpha for `mp4` (default `black`) or
    /// optionally for `gif` (omitting preserves 1-bit GIF transparency): a hex
    /// color (`#RRGGBB` / `0xRRGGBB`) or `black`/`white`/`gray`. Ignored for
    /// alpha-preserving `webm`/`mov`/`mkv`.
    #[serde(default)]
    background: String,
    /// For `encode_frames`: zero out RGB channels wherever `alpha <= alpha_threshold`
    /// so no trace of the original background remains even in alpha-ignoring viewers.
    /// Defaults to `true` (applies to alpha-preserving `webm`/`mkv`/`mov`/`gif`).
    #[serde(default)]
    zero_transparent_rgb: Option<bool>,
    /// For `encode_frames`: automatically crop the video canvas to the union
    /// bounding box of non-transparent content (`alpha > alpha_threshold`)
    /// across all frames. Defaults to `true` (no-op for opaque frames or when
    /// content already fills the frame).
    #[serde(default)]
    crop_to_content: Option<bool>,
    /// For `encode_frames` with `crop_to_content=true`: extra margin in pixels
    /// around the union content bounding box (default `0`, clamped to source
    /// bounds).
    #[serde(default)]
    crop_padding: Option<u32>,
    /// For `encode_frames`: alpha cutoff in `0..=254` (default `0`). Pixels with
    /// `alpha <= alpha_threshold` are treated as transparent for
    /// `zero_transparent_rgb` and `crop_to_content`.
    #[serde(default)]
    alpha_threshold: Option<u8>,

    // ── timeout ─────────────────────────────────────────────────────────────
    /// Timeout in seconds for `ffmpeg`/`ffprobe` execution (default `180`).
    #[serde(default)]
    timeout_secs: Option<u64>,
}

// ── Shared pure helpers ──────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoContainer {
    Mp4,
    Webm,
    Mkv,
    Mov,
    Gif,
}

impl VideoContainer {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "mp4" | "m4v" => Ok(Self::Mp4),
            "webm" => Ok(Self::Webm),
            "mkv" => Ok(Self::Mkv),
            "mov" => Ok(Self::Mov),
            "gif" => Ok(Self::Gif),
            other => bail!("Unsupported video format '{other}'. Use: mp4, webm, mkv, mov, gif."),
        }
    }

    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "mp4" | "m4v" => Some(Self::Mp4),
            "webm" => Some(Self::Webm),
            "mkv" => Some(Self::Mkv),
            "mov" => Some(Self::Mov),
            "gif" => Some(Self::Gif),
            _ => None,
        }
    }

    fn ext(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Webm => "webm",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
            Self::Gif => "gif",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FpsMode {
    Drop,
    Interpolate,
}

impl FpsMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "drop" | "cfr" => Ok(Self::Drop),
            "interpolate" | "minterpolate" => Ok(Self::Interpolate),
            other => bail!("Invalid `fps_mode` '{other}'. Use: drop or interpolate."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FitMode {
    Contain,
    Cover,
    Pad,
    Stretch,
}

impl FitMode {
    fn parse(raw: &str, keep_aspect: Option<bool>) -> Result<Self> {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            return Ok(if keep_aspect == Some(false) {
                Self::Stretch
            } else {
                Self::Contain
            });
        }
        match trimmed.as_str() {
            "contain" | "fit" => Ok(Self::Contain),
            "cover" | "crop" => Ok(Self::Cover),
            "pad" | "letterbox" => Ok(Self::Pad),
            "stretch" | "exact" => Ok(Self::Stretch),
            other => bail!("Invalid `fit` '{other}'. Use: contain, cover, pad, or stretch."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioMode {
    Extract,
    Strip,
    Replace,
}

impl AudioMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "extract" => Ok(Self::Extract),
            "strip" | "remove" | "mute" => Ok(Self::Strip),
            "replace" | "mux" => Ok(Self::Replace),
            other => bail!("Invalid `audio_mode` '{other}'. Use: extract, strip, or replace."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioFormat {
    Wav,
    Mp3,
    Flac,
    Aac,
    Ogg,
}

impl AudioFormat {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "wav" => Ok(Self::Wav),
            "mp3" => Ok(Self::Mp3),
            "flac" => Ok(Self::Flac),
            "aac" | "m4a" => Ok(Self::Aac),
            "ogg" | "opus" => Ok(Self::Ogg),
            other => bail!("Invalid `audio_format` '{other}'. Use: wav, mp3, flac, aac, or ogg."),
        }
    }

    fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
            Self::Aac => "m4a",
            Self::Ogg => "ogg",
        }
    }

    fn codec_args(self) -> &'static [&'static str] {
        match self {
            Self::Wav => &["-c:a", "pcm_s16le"],
            Self::Mp3 => &["-c:a", "libmp3lame", "-b:a", "192k"],
            Self::Flac => &["-c:a", "flac"],
            Self::Aac => &["-c:a", "aac", "-b:a", "192k"],
            Self::Ogg => &["-c:a", "libopus", "-b:a", "160k"],
        }
    }
}

fn validate_preset(raw: &str) -> Result<&str> {
    let p = raw.trim();
    if p.is_empty() {
        return Ok(DEFAULT_PRESET);
    }
    const VALID: &[&str] = &[
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
    ];
    if VALID.contains(&p) {
        Ok(p)
    } else {
        bail!(
            "Invalid `preset` '{p}'. Valid x264 presets: {}.",
            VALID.join(", ")
        );
    }
}

fn validate_fps(fps: f64) -> Result<f64> {
    if !fps.is_finite() || fps <= 0.0 || fps > 240.0 {
        bail!("Invalid `fps`: {fps}. Expected a finite frame rate in (0, 240].");
    }
    Ok(fps)
}

fn format_fps_arg(fps: f64) -> String {
    if (fps - fps.round()).abs() < 1e-6 {
        format!("{}", fps.round() as u32)
    } else {
        format!("{fps:.6}")
    }
}

fn snap_even(v: u32) -> u32 {
    let rounded = v.div_ceil(2) * 2;
    rounded.max(2)
}

fn validate_trim_window(
    start: Option<f64>,
    end: Option<f64>,
    duration: Option<f64>,
) -> Result<(Option<f64>, Option<f64>)> {
    if end.is_some() && duration.is_some() {
        bail!("Pass either `end` or `duration`, not both.");
    }
    if let Some(s) = start
        && (!s.is_finite() || s < 0.0)
    {
        bail!("Invalid `start`: {s}. Expected a finite non-negative number of seconds.");
    }
    if let Some(e) = end {
        if !e.is_finite() || e <= 0.0 {
            bail!("Invalid `end`: {e}. Expected a finite positive number of seconds.");
        }
        let s = start.unwrap_or(0.0);
        if e <= s {
            bail!("Invalid trim window: `end` ({e}s) must be greater than `start` ({s}s).");
        }
        return Ok((start, Some(e - s)));
    }
    if let Some(d) = duration {
        if !d.is_finite() || d <= 0.0 {
            bail!("Invalid `duration`: {d}. Expected a finite positive number of seconds.");
        }
        return Ok((start, Some(d)));
    }
    Ok((start, None))
}

fn can_stream_copy_audio(codec: Option<&str>, container: VideoContainer) -> bool {
    let Some(c) = codec.map(str::to_ascii_lowercase) else {
        return false;
    };
    match container {
        VideoContainer::Mp4 | VideoContainer::Mov => {
            matches!(c.as_str(), "aac" | "mp3" | "alac" | "ac3" | "eac3" | "mp2")
        }
        VideoContainer::Webm => matches!(c.as_str(), "opus" | "vorbis"),
        VideoContainer::Mkv => true,
        VideoContainer::Gif => false,
    }
}

/// Build the `scale` / `crop` / `pad` filter segment(s) for a resize request.
fn build_resize_filters(
    src_w: u32,
    src_h: u32,
    width: Option<u32>,
    height: Option<u32>,
    fit: FitMode,
) -> Result<(Vec<String>, u32, u32)> {
    if width.is_none() && height.is_none() {
        bail!("`resize` requires `width`, `height`, or both.");
    }
    if width == Some(0) || height == Some(0) {
        bail!("`width` and `height` must be positive.");
    }
    if src_w == 0 || src_h == 0 {
        bail!("Could not determine source video dimensions.");
    }

    match fit {
        FitMode::Contain => {
            let (tw, th) = match (width, height) {
                (Some(w), Some(h)) => {
                    let scale =
                        (f64::from(w) / f64::from(src_w)).min(f64::from(h) / f64::from(src_h));
                    let nw = snap_even((f64::from(src_w) * scale).round().max(2.0) as u32);
                    let nh = snap_even((f64::from(src_h) * scale).round().max(2.0) as u32);
                    (nw.min(snap_even(w)), nh.min(snap_even(h)))
                }
                (Some(w), None) => {
                    let nw = snap_even(w);
                    let nh = snap_even(
                        (f64::from(src_h) * (f64::from(nw) / f64::from(src_w)))
                            .round()
                            .max(2.0) as u32,
                    );
                    (nw, nh)
                }
                (None, Some(h)) => {
                    let nh = snap_even(h);
                    let nw = snap_even(
                        (f64::from(src_w) * (f64::from(nh) / f64::from(src_h)))
                            .round()
                            .max(2.0) as u32,
                    );
                    (nw, nh)
                }
                (None, None) => unreachable!(),
            };
            Ok((
                vec![
                    format!("scale={tw}:{th}:flags=lanczos"),
                    "setsar=1".to_string(),
                ],
                tw,
                th,
            ))
        }
        FitMode::Stretch => {
            let (Some(w), Some(h)) = (width, height) else {
                bail!(
                    "`fit=\"stretch\"` (or `keep_aspect=false`) requires both `width` and `height`."
                );
            };
            let (tw, th) = (snap_even(w), snap_even(h));
            Ok((
                vec![
                    format!("scale={tw}:{th}:flags=lanczos"),
                    "setsar=1".to_string(),
                ],
                tw,
                th,
            ))
        }
        FitMode::Cover => {
            let (Some(w), Some(h)) = (width, height) else {
                bail!("`fit=\"cover\"` requires both `width` and `height`.");
            };
            let (tw, th) = (snap_even(w), snap_even(h));
            Ok((
                vec![
                    format!("scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos"),
                    format!("crop={tw}:{th}"),
                    "setsar=1".to_string(),
                ],
                tw,
                th,
            ))
        }
        FitMode::Pad => {
            let (Some(w), Some(h)) = (width, height) else {
                bail!("`fit=\"pad\"` requires both `width` and `height`.");
            };
            let (tw, th) = (snap_even(w), snap_even(h));
            Ok((
                vec![
                    format!("scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos"),
                    format!("pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black"),
                    "setsar=1".to_string(),
                ],
                tw,
                th,
            ))
        }
    }
}

/// Build chained `atempo` filters for any speed `factor` in `0.1..=10.0`.
fn build_atempo_chain(factor: f64) -> String {
    let mut parts = Vec::new();
    let mut remaining = factor;
    while remaining > 2.0 + 1e-6 {
        parts.push("atempo=2.0".to_string());
        remaining /= 2.0;
    }
    while remaining < 0.5 - 1e-6 {
        parts.push("atempo=0.5".to_string());
        remaining /= 0.5;
    }
    parts.push(format!("atempo={remaining:.6}"));
    parts.join(",")
}

/// Prepend an explicit input video decoder (e.g. `-c:v libvpx-vp9`) before
/// `-i` when probing detected Matroska/WebM side-data alpha (`alpha_mode=1`)
/// that FFmpeg's default native VP8/VP9 decoder silently discards.
fn push_input_decoder_args(args: &mut Vec<String>, probe: &VideoProbeInfo) {
    if let Some(decoder) = probe.input_video_decoder() {
        args.extend(["-c:v".to_string(), decoder.to_string()]);
    }
}

/// Append container-appropriate video & audio encoding flags.
#[allow(clippy::too_many_arguments)]
fn append_encoding_args(
    args: &mut Vec<String>,
    container: VideoContainer,
    probe: &VideoProbeInfo,
    crf: Option<u32>,
    preset: &str,
    mute: bool,
    force_reencode_audio: bool,
    target_fps: Option<f64>,
    vf_filters: &[String],
    af_filters: &[String],
) -> Result<()> {
    if container == VideoContainer::Gif {
        let mut base_chain = vf_filters.to_vec();
        if let Some(fps) = target_fps {
            base_chain.push(format!("fps={}", format_fps_arg(fps)));
        }
        let prefix = if base_chain.is_empty() {
            String::new()
        } else {
            format!("{},", base_chain.join(","))
        };
        let filter_complex = if probe.has_alpha {
            format!(
                "[0:v]{prefix}split[s0][s1];[s0]palettegen=stats_mode=diff:reserve_transparent=1[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:alpha_threshold=128[vout]"
            )
        } else {
            format!(
                "[0:v]{prefix}split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5[vout]"
            )
        };
        args.extend([
            "-filter_complex".to_string(),
            filter_complex,
            "-map".to_string(),
            "[vout]".to_string(),
            "-an".to_string(),
        ]);
        return Ok(());
    }

    if !vf_filters.is_empty() {
        args.extend(["-vf".to_string(), vf_filters.join(",")]);
    }
    if target_fps.is_some() {
        args.extend(["-fps_mode".to_string(), "cfr".to_string()]);
    }

    match container {
        VideoContainer::Mp4 => {
            let q = crf.unwrap_or(DEFAULT_CRF_H264);
            if q > 51 {
                bail!("Invalid `crf` {q} for H.264. Expected 0..=51.");
            }
            args.extend([
                "-c:v".to_string(),
                "libx264".to_string(),
                "-preset".to_string(),
                preset.to_string(),
                "-crf".to_string(),
                q.to_string(),
                "-pix_fmt".to_string(),
                "yuv420p".to_string(),
            ]);
        }
        VideoContainer::Mov if probe.has_alpha => {
            args.extend([
                "-c:v".to_string(),
                "prores_ks".to_string(),
                "-profile:v".to_string(),
                "4444".to_string(),
                "-pix_fmt".to_string(),
                "yuva444p10le".to_string(),
            ]);
        }
        VideoContainer::Mkv if probe.has_alpha => {
            args.extend([
                "-c:v".to_string(),
                "ffv1".to_string(),
                "-level".to_string(),
                "3".to_string(),
                "-g".to_string(),
                "1".to_string(),
                "-slicecrc".to_string(),
                "1".to_string(),
                "-pix_fmt".to_string(),
                "yuva420p".to_string(),
            ]);
        }
        VideoContainer::Mov | VideoContainer::Mkv => {
            let q = crf.unwrap_or(DEFAULT_CRF_H264);
            if q > 51 {
                bail!("Invalid `crf` {q} for H.264. Expected 0..=51.");
            }
            args.extend([
                "-c:v".to_string(),
                "libx264".to_string(),
                "-preset".to_string(),
                preset.to_string(),
                "-crf".to_string(),
                q.to_string(),
                "-pix_fmt".to_string(),
                "yuv420p".to_string(),
            ]);
        }
        VideoContainer::Webm => {
            let q = crf.unwrap_or(DEFAULT_CRF_VP9);
            if q > 63 {
                bail!("Invalid `crf` {q} for VP9/WebM. Expected 0..=63.");
            }
            args.extend([
                "-c:v".to_string(),
                "libvpx-vp9".to_string(),
                "-crf".to_string(),
                q.to_string(),
                "-b:v".to_string(),
                "0".to_string(),
            ]);
            if probe.has_alpha {
                args.extend([
                    "-auto-alt-ref".to_string(),
                    "0".to_string(),
                    "-pix_fmt".to_string(),
                    "yuva420p".to_string(),
                    "-metadata:s:v:0".to_string(),
                    "alpha_mode=1".to_string(),
                ]);
            } else {
                args.extend(["-pix_fmt".to_string(), "yuv420p".to_string()]);
            }
        }
        VideoContainer::Gif => unreachable!(),
    }

    if mute || !probe.has_audio {
        args.push("-an".to_string());
    } else if !af_filters.is_empty() {
        args.extend(["-af".to_string(), af_filters.join(",")]);
        match container {
            VideoContainer::Webm => {
                args.extend([
                    "-c:a".to_string(),
                    "libopus".to_string(),
                    "-b:a".to_string(),
                    "160k".to_string(),
                ]);
            }
            _ => {
                args.extend([
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    "192k".to_string(),
                ]);
            }
        }
    } else if !force_reencode_audio
        && can_stream_copy_audio(probe.audio_codec.as_deref(), container)
    {
        args.extend(["-c:a".to_string(), "copy".to_string()]);
    } else {
        match container {
            VideoContainer::Webm => {
                args.extend([
                    "-c:a".to_string(),
                    "libopus".to_string(),
                    "-b:a".to_string(),
                    "160k".to_string(),
                ]);
            }
            _ => {
                args.extend([
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    "192k".to_string(),
                ]);
            }
        }
    }

    if matches!(container, VideoContainer::Mp4 | VideoContainer::Mov) {
        args.extend(["-movflags".to_string(), "+faststart".to_string()]);
    }
    Ok(())
}

// ── Output path & safe in-place swap ─────────────────────────────────────────

struct OutputTarget {
    final_path: PathBuf,
    write_path: PathBuf,
    is_temp_swap: bool,
}

fn check_in_place_allowed(input: &Path, ctx: &ToolContext) -> Result<()> {
    let out_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);
    let in_media_dir = canonical_if_under_root(input, &out_dir).is_some();
    let in_write_root = dunce::canonicalize(input)
        .ok()
        .is_some_and(|c| ctx.matching_write_root(&c).is_some());
    if !in_media_dir && !in_write_root {
        bail!(
            "Security violation: cannot edit '{}' in place because it is outside current directory, configured write_roots, and video output directory",
            input.display()
        );
    }
    Ok(())
}

fn make_sibling_temp_path(dest: &Path) -> PathBuf {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let stem = dest
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("video");
    let ext = dest
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .unwrap_or("mp4");
    parent.join(format!(".{stem}_tmp_{}.{ext}", unique_timestamp_micros()))
}

fn paths_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (dunce::canonicalize(a), dunce::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn resolve_video_output_target(
    args: &VideoOpsArgs,
    input: &Path,
    tag: &str,
    container: VideoContainer,
    ctx: &ToolContext,
) -> Result<OutputTarget> {
    if args.in_place && !args.output.trim().is_empty() {
        bail!("Pass either `output` or `in_place=true`, not both.");
    }
    if args.in_place {
        check_in_place_allowed(input, ctx)?;
        let write_path = make_sibling_temp_path(input);
        return Ok(OutputTarget {
            final_path: input.to_path_buf(),
            write_path,
            is_temp_swap: true,
        });
    }

    let final_path = resolve_local_output_path(
        &args.output,
        |dir| unique_derived_output_path(dir, input, tag, None, container.ext()),
        ctx,
    )?;
    if paths_same_file(input, &final_path) {
        let write_path = make_sibling_temp_path(&final_path);
        return Ok(OutputTarget {
            final_path,
            write_path,
            is_temp_swap: true,
        });
    }
    Ok(OutputTarget {
        write_path: final_path.clone(),
        final_path,
        is_temp_swap: false,
    })
}

async fn run_ffmpeg_to_target(
    ffmpeg_args: &[String],
    target: &OutputTarget,
    timeout_secs: u64,
    action_label: &str,
) -> Result<()> {
    let run_res = run_media_process(
        "ffmpeg",
        ffmpeg_args,
        timeout_secs,
        "video_ops",
        action_label,
    )
    .await;
    if let Err(err) = run_res {
        if target.is_temp_swap {
            let _ = fs::remove_file(&target.write_path);
        }
        return Err(err);
    }

    let meta = fs::metadata(&target.write_path).with_context(|| {
        format!(
            "ffmpeg did not produce output file '{}'",
            target.write_path.display()
        )
    })?;
    if meta.len() == 0 {
        if target.is_temp_swap {
            let _ = fs::remove_file(&target.write_path);
        }
        bail!(
            "ffmpeg produced an empty output file '{}'.",
            target.write_path.display()
        );
    }

    if target.is_temp_swap {
        fs::rename(&target.write_path, &target.final_path).with_context(|| {
            format!(
                "Failed to replace '{}' with temp output '{}'",
                target.final_path.display(),
                target.write_path.display()
            )
        })?;
    }
    Ok(())
}

fn format_probe_summary_line(p: &VideoProbeInfo) -> String {
    let mut parts = Vec::new();
    if let (Some(w), Some(h)) = (p.width, p.height) {
        parts.push(format!("{w}x{h}"));
    }
    if let Some(dur) = p.duration {
        parts.push(format!("{dur:.2}s"));
    }
    match (p.frame_count, p.fps) {
        (Some(frames), Some(fps)) => parts.push(format!("{frames} frames @ {fps:.2}fps")),
        (Some(frames), None) => parts.push(format!("{frames} frames")),
        (None, Some(fps)) => parts.push(format!("{fps:.2}fps")),
        (None, None) => {}
    }
    if let Some(codec) = &p.video_codec {
        if p.has_alpha {
            parts.push(format!("{codec} (alpha)"));
        } else {
            parts.push(codec.clone());
        }
    }
    if p.has_audio {
        if let Some(ac) = &p.audio_codec {
            parts.push(format!("audio:{ac}"));
        } else {
            parts.push("audio".to_string());
        }
    } else {
        parts.push("no-audio".to_string());
    }
    parts.join(", ")
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

async fn finish_video_output(
    header: &str,
    details: &[String],
    out_path: &Path,
    parent_path: Option<&Path>,
    timeout_secs: u64,
    action_label: &str,
    ctx: &ToolContext,
) -> String {
    let out_probe = probe_video(out_path, timeout_secs.min(30), "video_ops", action_label)
        .await
        .ok();
    finish_video_output_with_probe(header, details, out_path, parent_path, out_probe, ctx)
}

fn finish_video_output_with_probe(
    header: &str,
    details: &[String],
    out_path: &Path,
    parent_path: Option<&Path>,
    out_probe: Option<VideoProbeInfo>,
    ctx: &ToolContext,
) -> String {
    let reg_meta = out_probe
        .as_ref()
        .map(VideoProbeInfo::to_registry_metadata)
        .unwrap_or_default();
    let recorded = crate::video_registry::register_edited_video(
        ctx.session_id.as_deref(),
        out_path.to_path_buf(),
        parent_path,
        reg_meta,
    );
    let mut out = String::new();
    let handle_tag = recorded
        .as_ref()
        .map(|entry| match entry.parent_id {
            Some(pid) => format!(" [v#{} <- v#{pid}]", entry.id),
            None => format!(" [v#{}]", entry.id),
        })
        .unwrap_or_default();
    let _ = writeln!(out, "{header}{handle_tag}");
    for line in details {
        let _ = writeln!(out, "  {line}");
    }
    if let Some(p) = out_probe {
        let summary = format_probe_summary_line(&p);
        if !summary.is_empty() {
            let _ = writeln!(out, "  output_metadata: {summary}");
        }
    }
    if let Ok(meta) = fs::metadata(out_path) {
        let _ = writeln!(out, "  size: {}", format_bytes(meta.len()));
    }
    let _ = writeln!(out, "  video: {}", out_path.display());
    out.trim_end().to_string()
}

// ── Frame selector & extract_frame / stitch pure builders ────────────────────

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
        "Invalid `frame` selector '{trimmed}'. Use \"last\", \"first\", a negative offset from end (e.g. \"-2\"), a 0-based index (e.g. \"42\"), or pass `timestamp=<seconds>`."
    );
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
            push_input_decoder_args(&mut args, probe);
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
            if probe.duration.is_some_and(|d| d > 3.0) {
                args.extend(["-sseof".to_string(), "-2".to_string()]);
            }
            push_input_decoder_args(&mut args, probe);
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
            push_input_decoder_args(&mut args, probe);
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
            push_input_decoder_args(&mut args, probe);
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
                args.extend(["-ss".to_string(), format!("{ts:.6}")]);
                push_input_decoder_args(&mut args, probe);
                args.extend([
                    "-i".to_string(),
                    video_s,
                    "-frames:v".to_string(),
                    "1".to_string(),
                    "-update".to_string(),
                    "1".to_string(),
                    out_s,
                ]);
            } else {
                if probe.duration.is_some_and(|d| ts.abs() >= d) {
                    args.extend(["-ss".to_string(), "0".to_string()]);
                } else {
                    args.extend(["-sseof".to_string(), format!("{ts:.6}")]);
                }
                push_input_decoder_args(&mut args, probe);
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

    let target_width = probes[0]
        .width
        .ok_or_else(|| anyhow::anyhow!("Could not determine width of first input video."))?;
    let target_height = probes[0]
        .height
        .ok_or_else(|| anyhow::anyhow!("Could not determine height of first input video."))?;
    let target_fps = probes[0].fps.unwrap_or(DEFAULT_TARGET_FPS);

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

// ── Pure ffmpeg CLI builders for video_ops actions ───────────────────────────

fn build_retime_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<(Vec<String>, f64, FpsMode)> {
    let target_fps = validate_fps(args.fps.unwrap_or(DEFAULT_TARGET_FPS))?;
    let fps_mode = FpsMode::parse(&args.fps_mode)?;
    let preset = validate_preset(&args.preset)?;
    let (start, seg_dur) = validate_trim_window(args.start, args.end, args.duration)?;

    let mut vf: Vec<String> = Vec::new();
    if args.width.is_some() || args.height.is_some() {
        let fit = FitMode::parse(&args.fit, args.keep_aspect)?;
        let (src_w, src_h) = probe
            .width
            .zip(probe.height)
            .ok_or_else(|| anyhow::anyhow!("Could not determine input video dimensions."))?;
        let (scale_filters, _, _) =
            build_resize_filters(src_w, src_h, args.width, args.height, fit)?;
        vf.extend(scale_filters);
    }

    let fps_s = format_fps_arg(target_fps);
    match fps_mode {
        FpsMode::Drop => vf.push(format!("fps={fps_s}")),
        FpsMode::Interpolate => vf.push(format!(
            "minterpolate=fps={fps_s}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        )),
    }

    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    if let Some(s) = start {
        cmd.extend(["-ss".to_string(), format!("{s:.6}")]);
    }
    push_input_decoder_args(&mut cmd, probe);
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    if let Some(d) = seg_dur {
        cmd.extend(["-t".to_string(), format!("{d:.6}")]);
    }

    let force_reencode_audio = start.is_some() || seg_dur.is_some();
    append_encoding_args(
        &mut cmd,
        container,
        probe,
        args.crf,
        preset,
        args.mute,
        force_reencode_audio,
        Some(target_fps),
        &vf,
        &[],
    )?;
    cmd.push(output.to_string_lossy().into_owned());
    Ok((cmd, target_fps, fps_mode))
}

fn build_trim_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<(Vec<String>, bool)> {
    if args.start.is_none() && args.end.is_none() && args.duration.is_none() {
        bail!("`trim` requires at least one of `start`, `end`, or `duration`.");
    }
    let (start, seg_dur) = validate_trim_window(args.start, args.end, args.duration)?;
    let fast_mode = match args.mode.trim().to_ascii_lowercase().as_str() {
        "" | "accurate" | "reencode" => false,
        "fast" | "copy" => true,
        other => bail!("Invalid `mode` '{other}' for `trim`. Use: accurate or fast."),
    };

    if fast_mode && args.fps.is_some() {
        bail!("Cannot combine `mode=\"fast\"` (stream copy) with `fps`; use `mode=\"accurate\"`.");
    }

    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    if let Some(s) = start {
        cmd.extend(["-ss".to_string(), format!("{s:.6}")]);
    }
    if !fast_mode {
        push_input_decoder_args(&mut cmd, probe);
    }
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    if let Some(d) = seg_dur {
        cmd.extend(["-t".to_string(), format!("{d:.6}")]);
    }

    if fast_mode {
        cmd.extend(["-c:v".to_string(), "copy".to_string()]);
        if args.mute || !probe.has_audio {
            cmd.push("-an".to_string());
        } else {
            cmd.extend(["-c:a".to_string(), "copy".to_string()]);
        }
        if matches!(container, VideoContainer::Mp4 | VideoContainer::Mov) {
            cmd.extend(["-movflags".to_string(), "+faststart".to_string()]);
        }
    } else {
        let preset = validate_preset(&args.preset)?;
        let mut vf = Vec::new();
        let target_fps = if let Some(fps) = args.fps {
            let valid = validate_fps(fps)?;
            vf.push(format!("fps={}", format_fps_arg(valid)));
            Some(valid)
        } else {
            None
        };
        append_encoding_args(
            &mut cmd,
            container,
            probe,
            args.crf,
            preset,
            args.mute,
            true,
            target_fps,
            &vf,
            &[],
        )?;
    }
    cmd.push(output.to_string_lossy().into_owned());
    Ok((cmd, fast_mode))
}

fn build_resize_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<(Vec<String>, u32, u32, FitMode)> {
    let (src_w, src_h) = probe
        .width
        .zip(probe.height)
        .ok_or_else(|| anyhow::anyhow!("Could not determine input video dimensions."))?;
    let fit = FitMode::parse(&args.fit, args.keep_aspect)?;
    let (vf, tw, th) = build_resize_filters(src_w, src_h, args.width, args.height, fit)?;
    let preset = validate_preset(&args.preset)?;

    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    push_input_decoder_args(&mut cmd, probe);
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    append_encoding_args(
        &mut cmd,
        container,
        probe,
        args.crf,
        preset,
        args.mute,
        false,
        None,
        &vf,
        &[],
    )?;
    cmd.push(output.to_string_lossy().into_owned());
    Ok((cmd, tw, th, fit))
}

fn build_crop_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<(Vec<String>, u32, u32, u32, u32)> {
    let (src_w, src_h) = probe
        .width
        .zip(probe.height)
        .ok_or_else(|| anyhow::anyhow!("Could not determine input video dimensions."))?;
    let x = args.x.unwrap_or(0);
    let y = args.y.unwrap_or(0);
    let w = args
        .width
        .ok_or_else(|| anyhow::anyhow!("`crop` requires `width`."))?;
    let h = args
        .height
        .ok_or_else(|| anyhow::anyhow!("`crop` requires `height`."))?;
    if w < 2 || h < 2 {
        bail!("`crop` `width` and `height` must be at least 2 pixels.");
    }
    if container != VideoContainer::Gif && (w % 2 != 0 || h % 2 != 0) {
        bail!(
            "`crop` `width` ({w}) and `height` ({h}) must be even numbers for yuv420p video encoding."
        );
    }
    if x.saturating_add(w) > src_w || y.saturating_add(h) > src_h {
        bail!("Crop rectangle ({x},{y}) {w}x{h} exceeds source video bounds {src_w}x{src_h}.");
    }

    let preset = validate_preset(&args.preset)?;
    let vf = vec![format!("crop={w}:{h}:{x}:{y}"), "setsar=1".to_string()];
    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    push_input_decoder_args(&mut cmd, probe);
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    append_encoding_args(
        &mut cmd,
        container,
        probe,
        args.crf,
        preset,
        args.mute,
        false,
        None,
        &vf,
        &[],
    )?;
    cmd.push(output.to_string_lossy().into_owned());
    Ok((cmd, x, y, w, h))
}

fn build_transform_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<(Vec<String>, String)> {
    let mut vf = Vec::new();
    let mut desc = Vec::new();

    if let Some(deg) = args.degrees {
        match deg {
            0 => {}
            90 => {
                vf.push("transpose=1".to_string());
                desc.push("rotate 90° CW".to_string());
            }
            180 => {
                vf.push("transpose=2,transpose=2".to_string());
                desc.push("rotate 180°".to_string());
            }
            270 => {
                vf.push("transpose=2".to_string());
                desc.push("rotate 270° CW".to_string());
            }
            other => bail!("Invalid `degrees` {other} for `transform`. Use: 90, 180, or 270."),
        }
    }

    match args.flip.trim().to_ascii_lowercase().as_str() {
        "" => {}
        "horizontal" | "h" | "hflip" => {
            vf.push("hflip".to_string());
            desc.push("flip horizontal".to_string());
        }
        "vertical" | "v" | "vflip" => {
            vf.push("vflip".to_string());
            desc.push("flip vertical".to_string());
        }
        other => bail!("Invalid `flip` '{other}'. Use: horizontal or vertical."),
    }

    if vf.is_empty() {
        bail!("`transform` requires `degrees` (90/180/270) and/or `flip` (horizontal/vertical).");
    }

    let preset = validate_preset(&args.preset)?;
    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    push_input_decoder_args(&mut cmd, probe);
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    append_encoding_args(
        &mut cmd,
        container,
        probe,
        args.crf,
        preset,
        args.mute,
        false,
        None,
        &vf,
        &[],
    )?;
    cmd.push(output.to_string_lossy().into_owned());
    Ok((cmd, desc.join(" + ")))
}

fn build_speed_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<(Vec<String>, f64)> {
    let factor = args
        .factor
        .ok_or_else(|| anyhow::anyhow!("`speed` requires `factor` (e.g. `2.0` or `0.5`)."))?;
    if !factor.is_finite() || !(0.1..=10.0).contains(&factor) {
        bail!("Invalid `factor` {factor}. Expected a finite multiplier in 0.1..=10.0.");
    }

    let preset = validate_preset(&args.preset)?;
    let mut vf = vec![format!("setpts=PTS/{factor:.6}")];
    let target_fps = if let Some(fps) = args.fps {
        let valid = validate_fps(fps)?;
        vf.push(format!("fps={}", format_fps_arg(valid)));
        Some(valid)
    } else {
        None
    };

    let af = if !args.mute && probe.has_audio {
        vec![build_atempo_chain(factor)]
    } else {
        Vec::new()
    };

    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    push_input_decoder_args(&mut cmd, probe);
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    append_encoding_args(
        &mut cmd, container, probe, args.crf, preset, args.mute, true, target_fps, &vf, &af,
    )?;
    cmd.push(output.to_string_lossy().into_owned());
    Ok((cmd, factor))
}

fn build_transcode_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &VideoOpsArgs,
    container: VideoContainer,
) -> Result<Vec<String>> {
    let preset = validate_preset(&args.preset)?;
    let (start, seg_dur) = validate_trim_window(args.start, args.end, args.duration)?;
    let mut vf = Vec::new();

    if args.width.is_some() || args.height.is_some() {
        let fit = FitMode::parse(&args.fit, args.keep_aspect)?;
        let (src_w, src_h) = probe
            .width
            .zip(probe.height)
            .ok_or_else(|| anyhow::anyhow!("Could not determine input video dimensions."))?;
        let (scale_filters, _, _) =
            build_resize_filters(src_w, src_h, args.width, args.height, fit)?;
        vf.extend(scale_filters);
    }

    let target_fps = if let Some(fps) = args.fps {
        let valid = validate_fps(fps)?;
        let mode = FpsMode::parse(&args.fps_mode)?;
        if container != VideoContainer::Gif {
            let fps_s = format_fps_arg(valid);
            match mode {
                FpsMode::Drop => vf.push(format!("fps={fps_s}")),
                FpsMode::Interpolate => vf.push(format!(
                    "minterpolate=fps={fps_s}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
                )),
            }
        }
        Some(valid)
    } else {
        None
    };

    let mut cmd = vec!["-y".to_string(), "-v".to_string(), "error".to_string()];
    if let Some(s) = start {
        cmd.extend(["-ss".to_string(), format!("{s:.6}")]);
    }
    push_input_decoder_args(&mut cmd, probe);
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    if let Some(d) = seg_dur {
        cmd.extend(["-t".to_string(), format!("{d:.6}")]);
    }

    let force_reencode_audio = start.is_some() || seg_dur.is_some();
    append_encoding_args(
        &mut cmd,
        container,
        probe,
        args.crf,
        preset,
        args.mute,
        force_reencode_audio,
        target_fps,
        &vf,
        &[],
    )?;
    cmd.push(output.to_string_lossy().into_owned());
    Ok(cmd)
}

fn build_audio_extract_args(input: &Path, output: &Path, audio_fmt: AudioFormat) -> Vec<String> {
    let mut cmd = vec![
        "-y".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
        "-vn".to_string(),
    ];
    cmd.extend(audio_fmt.codec_args().iter().map(|s| (*s).to_string()));
    cmd.push(output.to_string_lossy().into_owned());
    cmd
}

fn build_audio_strip_args(input: &Path, output: &Path, container: VideoContainer) -> Vec<String> {
    let mut cmd = vec![
        "-y".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
        "-c:v".to_string(),
        "copy".to_string(),
        "-an".to_string(),
    ];
    if matches!(container, VideoContainer::Mp4 | VideoContainer::Mov) {
        cmd.extend(["-movflags".to_string(), "+faststart".to_string()]);
    }
    cmd.push(output.to_string_lossy().into_owned());
    cmd
}

fn build_audio_replace_args(
    video_input: &Path,
    audio_input: &Path,
    audio_probe: Option<&VideoProbeInfo>,
    output: &Path,
    container: VideoContainer,
    shortest: bool,
) -> Vec<String> {
    let mut cmd = vec![
        "-y".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-i".to_string(),
        video_input.to_string_lossy().into_owned(),
        "-i".to_string(),
        audio_input.to_string_lossy().into_owned(),
        "-map".to_string(),
        "0:v:0".to_string(),
        "-map".to_string(),
        "1:a:0".to_string(),
        "-c:v".to_string(),
        "copy".to_string(),
    ];
    let can_copy = audio_probe
        .and_then(|p| p.audio_codec.as_deref())
        .is_some_and(|c| can_stream_copy_audio(Some(c), container));
    if can_copy {
        cmd.extend(["-c:a".to_string(), "copy".to_string()]);
    } else if container == VideoContainer::Webm {
        cmd.extend([
            "-c:a".to_string(),
            "libopus".to_string(),
            "-b:a".to_string(),
            "160k".to_string(),
        ]);
    } else {
        cmd.extend([
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            "192k".to_string(),
        ]);
    }
    if shortest {
        cmd.push("-shortest".to_string());
    }
    if matches!(container, VideoContainer::Mp4 | VideoContainer::Mov) {
        cmd.extend(["-movflags".to_string(), "+faststart".to_string()]);
    }
    cmd.push(output.to_string_lossy().into_owned());
    cmd
}

// ── encode_frames helpers ────────────────────────────────────────────────────

/// Compare two paths/filenames in natural order: digit runs compare numerically
/// (`frame_2.png` < `frame_10.png`) with zero heap allocations and a raw
/// lexical tie-breaker so distinct zero-padded names (`frame_007.png` vs
/// `frame_7.png`) sort deterministically.
fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (mut ra, mut rb) = (a, b);
    while let (Some(ca), Some(cb)) = (ra.chars().next(), rb.chars().next()) {
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let na = ra.bytes().take_while(u8::is_ascii_digit).count();
            let nb = rb.bytes().take_while(u8::is_ascii_digit).count();
            let ta = ra[..na].trim_start_matches('0');
            let tb = rb[..nb].trim_start_matches('0');
            match ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb)) {
                Ordering::Equal => {
                    ra = &ra[na..];
                    rb = &rb[nb..];
                }
                other => return other,
            }
        } else if ca != cb {
            return ca.cmp(&cb);
        } else {
            ra = &ra[ca.len_utf8()..];
            rb = &rb[cb.len_utf8()..];
        }
    }
    ra.len().cmp(&rb.len()).then_with(|| a.cmp(b))
}

/// Split a path/glob into `(base_dir, glob_pattern)` at the first path segment
/// containing glob metacharacters. If the path contains no metacharacters, the
/// pattern is `"*"`.
fn split_glob(raw: &str) -> (String, String) {
    let parts: Vec<&str> = raw.split('/').collect();
    let Some(pattern_start) = parts
        .iter()
        .position(|p| p.contains('*') || p.contains('?') || p.contains('['))
    else {
        return (raw.to_string(), "*".to_string());
    };
    let base = parts[..pattern_start].join("/");
    let pattern = parts[pattern_start..].join("/");
    let base = if base.is_empty() {
        if raw.starts_with('/') {
            "/".to_string()
        } else {
            ".".to_string()
        }
    } else {
        base
    };
    (base, pattern)
}

fn canonical_dir_if_under_root(path: &Path, root: &Path) -> Option<PathBuf> {
    if !path.is_dir() {
        return None;
    }
    let canon_root = dunce::canonicalize(root).ok()?;
    let canon_path = dunce::canonicalize(path).ok()?;
    canon_path.starts_with(&canon_root).then_some(canon_path)
}

/// Resolve the base directory for a frame glob against workspace/read_roots,
/// configured media output dirs (video/image), and (for absolute paths) the
/// system temp dir. Every fallback candidate is verified to stay within its
/// allowed root so relative `..` segments cannot escape.
fn resolve_frames_dir(raw_base: &str, ctx: &ToolContext) -> Result<PathBuf> {
    let expanded = shellexpand::tilde(raw_base);
    if let Ok(p) = ctx.resolve_readable_path(expanded.as_ref())
        && p.is_dir()
    {
        return Ok(p);
    }
    let candidate = Path::new(expanded.as_ref());
    let media_roots = [
        resolve_video_output_dir(&ctx.config.comfyui, &ctx.root),
        resolve_image_output_dir(&ctx.config.comfyui, &ctx.root),
        resolve_media_temp_dir(),
    ];
    for root in &media_roots {
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            root.join(candidate)
        };
        if let Some(canon) = canonical_dir_if_under_root(&joined, root) {
            return Ok(canon);
        }
    }
    // Only allow absolute paths under the system temp dir so relative paths
    // never bypass workspace exclusions when `ctx.root` itself lives under `/tmp`.
    if candidate.is_absolute()
        && let Some(canon) = canonical_dir_if_under_root(candidate, &std::env::temp_dir())
    {
        return Ok(canon);
    }
    bail!(
        "Frames directory not found or not allowed: '{raw_base}' (checked workspace, read_roots, video/image output dirs, and temp dir)."
    );
}

/// Collect image files from `dir` matching `pattern`, sorted in natural order.
/// Supports single-level patterns (`*.png`) and nested patterns
/// (`shot_*/frame_*.png`, `**/*.png`). Rejects symlinks pointing outside `dir`.
fn collect_frame_files(dir: &Path, pattern: &str) -> Result<Vec<PathBuf>> {
    let mut builder = globset::GlobSetBuilder::new();
    builder.add(
        globset::GlobBuilder::new(pattern)
            .literal_separator(true)
            .build()
            .map_err(|e| anyhow::anyhow!("Invalid glob pattern '{pattern}': {e}"))?,
    );
    let set = builder
        .build()
        .map_err(|e| anyhow::anyhow!("Invalid glob pattern '{pattern}': {e}"))?;

    let canon_dir = dunce::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let recursive = pattern.contains('/');
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let mut dirs_to_visit = vec![canon_dir.clone()];

    while let Some(current_dir) = dirs_to_visit.pop() {
        for entry in fs::read_dir(&current_dir)
            .with_context(|| format!("Cannot read frames directory '{}'", current_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            // `entry.file_type()` does not follow symlinks, avoiding loops and
            // keeping traversal inside `canon_dir`.
            if recursive && entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                dirs_to_visit.push(path);
                continue;
            }
            if !path.is_file() {
                continue;
            }
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if !IMAGE_EXTENSIONS.contains(&ext.as_str()) {
                continue;
            }
            let rel = path.strip_prefix(&canon_dir).unwrap_or(&path);
            let matched = if recursive {
                set.is_match(rel)
            } else {
                set.is_match(entry.file_name().as_os_str())
            };
            if matched {
                let canon_file = dunce::canonicalize(&path)
                    .with_context(|| format!("Cannot resolve frame path '{}'", path.display()))?;
                if !canon_file.starts_with(&canon_dir) {
                    bail!(
                        "Refusing frame '{}' because it resolves outside '{}'.",
                        path.display(),
                        canon_dir.display()
                    );
                }
                files.push((rel.to_string_lossy().into_owned(), canon_file));
                if files.len() > MAX_ENCODE_FRAMES {
                    bail!(
                        "Too many frames (>{MAX_ENCODE_FRAMES}; maximum is {MAX_ENCODE_FRAMES})."
                    );
                }
            }
        }
    }

    if files.is_empty() {
        bail!(
            "No image files matched pattern '{}' in '{}'.",
            pattern,
            dir.display()
        );
    }
    files.sort_by(|(a, _), (b, _)| natural_cmp(a, b));
    Ok(files.into_iter().map(|(_, p)| p).collect())
}

/// Parse an optional background color into an ffmpeg `color` filter value.
/// Returns `Ok(None)` when `raw` is empty.
fn parse_optional_background_color(raw: &str) -> Result<Option<String>> {
    let t = raw.trim().to_ascii_lowercase();
    if t.is_empty() {
        return Ok(None);
    }
    match t.as_str() {
        "black" | "white" | "gray" | "grey" => {
            Ok(Some(if t == "grey" { "gray".to_string() } else { t }))
        }
        _ => {
            let hex = t
                .strip_prefix('#')
                .or_else(|| t.strip_prefix("0x"))
                .unwrap_or(&t);
            if hex.len() == 6 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
                Ok(Some(format!("0x{hex}")))
            } else {
                bail!(
                    "Invalid `background` '{raw}'. Use a hex color (#RRGGBB / 0xRRGGBB) or black/white/gray."
                );
            }
        }
    }
}

/// Normalize image extension aliases so `.jpg`/`.jpeg` and `.tif`/`.tiff`
/// are treated as one uniform image format for `ffconcat`.
fn canonical_frame_ext(path: &Path) -> Result<&'static str> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => Ok("png"),
        "jpg" | "jpeg" => Ok("jpg"),
        "webp" => Ok("webp"),
        "bmp" => Ok("bmp"),
        "tif" | "tiff" => Ok("tif"),
        other => bail!(
            "Unsupported frame extension '.{other}' on '{}'.",
            path.display()
        ),
    }
}

fn escape_ffconcat_path(path: &Path) -> Result<String> {
    let raw = path.to_str().ok_or_else(|| {
        anyhow::anyhow!(
            "Frame path '{}' is not valid UTF-8 and cannot be written to concat manifest.",
            path.display()
        )
    })?;
    if raw.contains('\n') || raw.contains('\r') {
        bail!(
            "Frame path '{}' contains a newline and cannot be written to concat manifest.",
            path.display()
        );
    }
    Ok(raw.replace('\'', r"'\''"))
}

/// Format an FFmpeg `ffconcat` manifest for an ordered uniform-format frame list.
/// Timestamps are assigned cleanly in the filter graph via `setpts=N/(fps*TB)`
/// so there is zero cumulative duration drift and exact 1:1 frame count.
fn format_ffconcat_manifest(frames: &[PathBuf]) -> Result<String> {
    let first = frames
        .first()
        .ok_or_else(|| anyhow::anyhow!("No frames provided to encode."))?;
    let first_ext = canonical_frame_ext(first)?;
    for f in frames.iter().skip(1) {
        let ext = canonical_frame_ext(f)?;
        if ext != first_ext {
            bail!(
                "Mixed image formats in frame sequence ('.{first_ext}' and '.{ext}', e.g. '{}'). Pass a glob pattern matching a single format (such as '*.{first_ext}').",
                f.display()
            );
        }
    }

    let mut out = String::from("ffconcat version 1.0\n");
    for path in frames {
        let escaped = escape_ffconcat_path(path)?;
        let _ = writeln!(out, "file '{escaped}'");
    }
    Ok(out)
}

/// Write a temporary `ffconcat` manifest file for ffmpeg's `concat` demuxer
/// under Archon's cache temp directory (`~/.cache/archon/tmp`).
fn write_ffconcat_manifest(frames: &[PathBuf]) -> Result<(tempfile::TempDir, PathBuf)> {
    let manifest_text = format_ffconcat_manifest(frames)?;
    let dir = create_media_temp_dir("encode_frames_")
        .context("Cannot create cache temp dir for frame concat manifest")?;
    let manifest_path = dir.path().join("frames.ffconcat");
    fs::write(&manifest_path, manifest_text).with_context(|| {
        format!(
            "Cannot write frame concat manifest '{}'",
            manifest_path.display()
        )
    })?;
    Ok((dir, manifest_path))
}

/// Resolve the target container for `encode_frames` (default: mkv — FFV1
/// `yuva420p`, alpha preserved and natively decoded by the standard ffmpeg
/// path, unlike WebM VP9 alpha which requires a `libvpx-vp9` override).
fn resolve_encode_container(args: &VideoOpsArgs) -> Result<VideoContainer> {
    if !args.format.trim().is_empty() {
        return VideoContainer::parse(&args.format);
    }
    if !args.output.trim().is_empty()
        && let Some(c) = VideoContainer::from_path(Path::new(args.output.trim()))
    {
        return Ok(c);
    }
    Ok(VideoContainer::Mkv)
}

/// Crop rectangle in pixel coordinates `(x, y, width, height)` for
/// `encode_frames` `crop_to_content`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CropRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// Compute the union bounding box of pixels with `alpha > alpha_threshold`
/// across all `frames` (all sharing `width`x`height`), expanded by `padding`,
/// clamped to source bounds, and optionally snapped to even dimensions (for
/// YUV 4:2:0 containers) while staying inside the source canvas.
///
/// Returns `Ok(None)` when the content already fills the full canvas (no-op) or
/// when every frame is completely transparent.
fn compute_union_content_bbox(
    frames: &[PathBuf],
    width: u32,
    height: u32,
    padding: u32,
    alpha_threshold: u8,
    needs_even: bool,
) -> Result<Option<CropRect>> {
    if width == 0 || height == 0 {
        return Ok(None);
    }

    let mut min_x = width;
    let mut min_y = height;
    let mut max_x: u32 = 0;
    let mut max_y: u32 = 0;
    let mut found_any = false;

    for frame_path in frames {
        let img = image::open(frame_path)
            .with_context(|| format!("Cannot decode frame '{}'", frame_path.display()))?;
        if (img.width(), img.height()) != (width, height) {
            bail!(
                "Frame '{}' is {}x{}, but the first frame is {width}x{height}. All frames must share the same dimensions.",
                frame_path.display(),
                img.width(),
                img.height()
            );
        }
        // Fast path: images without an alpha channel are fully opaque (alpha=255).
        if !img.color().has_alpha() {
            return Ok(None);
        }
        let rgba = img.to_rgba8();
        for (x, y, px) in rgba.enumerate_pixels() {
            if px[3] > alpha_threshold {
                found_any = true;
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
        // Early exit once the union bbox already touches all four edges.
        if found_any && min_x == 0 && min_y == 0 && max_x + 1 >= width && max_y + 1 >= height {
            return Ok(None);
        }
    }

    if !found_any {
        return Ok(None);
    }

    let mut x1 = min_x.saturating_sub(padding);
    let mut y1 = min_y.saturating_sub(padding);
    let mut x2 = (max_x + 1).saturating_add(padding).min(width);
    let mut y2 = (max_y + 1).saturating_add(padding).min(height);

    if needs_even {
        if !(x2 - x1).is_multiple_of(2) {
            if x2 < width {
                x2 += 1;
            } else {
                x1 = x1.saturating_sub(1);
            }
        }
        if !(y2 - y1).is_multiple_of(2) {
            if y2 < height {
                y2 += 1;
            } else {
                y1 = y1.saturating_sub(1);
            }
        }
    }

    let cw = x2 - x1;
    let ch = y2 - y1;
    if x1 == 0 && y1 == 0 && cw == width && ch == height {
        return Ok(None);
    }

    Ok(Some(CropRect {
        x: x1,
        y: y1,
        width: cw,
        height: ch,
    }))
}

/// Build the ffmpeg filtergraph stage that zeroes RGB (and alpha when
/// `alpha_threshold > 0`) for every pixel with `alpha <= alpha_threshold`,
/// leaving straight-alpha RGB on semi-transparent and opaque pixels untouched.
///
/// Consumes `[0:v]` (after `prefix_filters`) and emits `[clean]` in `gbrap`.
fn build_zero_transparent_rgb_graph(prefix_filters: &str, alpha_threshold: u8) -> String {
    let thresh_stage = if alpha_threshold > 0 {
        format!(",lut=c3='if(gt(val,{alpha_threshold}),val,0)'")
    } else {
        String::new()
    };
    format!(
        "[0:v]{prefix_filters},format=gbrap{thresh_stage},split=3[src][blk][m];[blk]lut=c0=0:c1=0:c2=0[zero];[m]alphaextract,format=gbrap,lut=c0='if(gt(val,0),0,255)':c1='if(gt(val,0),0,255)':c2='if(gt(val,0),0,255)'[mask];[src][zero][mask]maskedmerge=planes=7[clean]"
    )
}

/// Build the ffmpeg CLI args for encoding a frame sequence from an `ffconcat`
/// manifest. Pure & testable.
#[allow(clippy::too_many_arguments)]
fn build_encode_frames_args(
    manifest_path: &Path,
    output: &Path,
    container: VideoContainer,
    fps: f64,
    width: u32,
    height: u32,
    crf: Option<u32>,
    preset: &str,
    background: Option<&str>,
    audio_input: Option<&Path>,
    shortest: bool,
    crop_rect: Option<CropRect>,
    zero_transparent_rgb: bool,
    alpha_threshold: u8,
) -> Result<Vec<String>> {
    let fps_s = format_fps_arg(fps);
    let (eff_w, eff_h) = match crop_rect {
        Some(r) => (r.width, r.height),
        None => (width, height),
    };
    let prefix = match crop_rect {
        Some(r) => format!(
            "crop={}:{}:{}:{},setpts=N/({fps_s}*TB)",
            r.width, r.height, r.x, r.y
        ),
        None => format!("setpts=N/({fps_s}*TB)"),
    };

    let mut cmd = vec![
        "-y".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-f".to_string(),
        "concat".to_string(),
        "-safe".to_string(),
        "0".to_string(),
        "-i".to_string(),
        manifest_path.to_string_lossy().into_owned(),
    ];
    if let Some(audio) = audio_input {
        cmd.extend(["-i".to_string(), audio.to_string_lossy().into_owned()]);
    }

    match container {
        VideoContainer::Gif => {
            let filter = if let Some(bg) = background {
                let thresh_stage = if alpha_threshold > 0 {
                    format!(",format=gbrap,lut=c3='if(gt(val,{alpha_threshold}),val,0)'")
                } else {
                    String::new()
                };
                format!(
                    "[0:v]{prefix}{thresh_stage},format=rgba,split[fg][ref];[ref]format=rgb24,drawbox=t=fill:color={bg}[bg];[bg][fg]overlay=0:0,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5[vout]"
                )
            } else if zero_transparent_rgb {
                let clean = build_zero_transparent_rgb_graph(&prefix, alpha_threshold);
                format!(
                    "{clean};[clean]format=rgba,split[s0][s1];[s0]palettegen=stats_mode=diff:reserve_transparent=1[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:alpha_threshold=128[vout]"
                )
            } else {
                format!(
                    "[0:v]{prefix},split[s0][s1];[s0]palettegen=stats_mode=diff:reserve_transparent=1[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:alpha_threshold=128[vout]"
                )
            };
            cmd.extend([
                "-filter_complex".to_string(),
                filter,
                "-map".to_string(),
                "[vout]".to_string(),
                "-r".to_string(),
                fps_s,
                "-an".to_string(),
            ]);
        }
        VideoContainer::Mp4 => {
            let bg = background.unwrap_or("black");
            // libx264 + yuv420p requires even dimensions; derive the solid
            // background from the input stream itself so frame counts match 1:1
            // with zero `shortest=1` EOF races, and snap to even pixels via pad.
            let out_w = snap_even(eff_w);
            let out_h = snap_even(eff_h);
            let thresh_stage = if alpha_threshold > 0 {
                format!(",format=gbrap,lut=c3='if(gt(val,{alpha_threshold}),val,0)'")
            } else {
                String::new()
            };
            cmd.extend([
                "-filter_complex".to_string(),
                format!(
                    "[0:v]{prefix}{thresh_stage},format=rgba,split[fg][ref];[ref]format=rgb24,pad={out_w}:{out_h}:0:0:color={bg},drawbox=t=fill:color={bg}[bg];[bg][fg]overlay=0:0[vout]"
                ),
                "-map".to_string(),
                "[vout]".to_string(),
                "-r".to_string(),
                fps_s,
            ]);
            let q = crf.unwrap_or(DEFAULT_CRF_H264);
            if q > 51 {
                bail!("Invalid `crf` {q} for H.264. Expected 0..=51.");
            }
            cmd.extend([
                "-c:v".to_string(),
                "libx264".to_string(),
                "-preset".to_string(),
                preset.to_string(),
                "-crf".to_string(),
                q.to_string(),
                "-pix_fmt".to_string(),
                "yuv420p".to_string(),
            ]);
            if audio_input.is_some() {
                cmd.extend([
                    "-map".to_string(),
                    "1:a:0".to_string(),
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    "192k".to_string(),
                ]);
                if shortest {
                    cmd.push("-shortest".to_string());
                }
            } else {
                cmd.push("-an".to_string());
            }
            cmd.extend(["-movflags".to_string(), "+faststart".to_string()]);
        }
        VideoContainer::Webm => {
            let q = crf.unwrap_or(DEFAULT_CRF_VP9);
            if q > 63 {
                bail!("Invalid `crf` {q} for VP9. Expected 0..=63.");
            }
            let needs_pad = !eff_w.is_multiple_of(2) || !eff_h.is_multiple_of(2);
            if zero_transparent_rgb {
                let clean = build_zero_transparent_rgb_graph(&prefix, alpha_threshold);
                let fc = if needs_pad {
                    format!(
                        "{clean};[clean]format=rgba,pad={}:{}:0:0:color=black@0[vout]",
                        snap_even(eff_w),
                        snap_even(eff_h)
                    )
                } else {
                    format!("{clean};[clean]format=rgba[vout]")
                };
                cmd.extend([
                    "-filter_complex".to_string(),
                    fc,
                    "-map".to_string(),
                    "[vout]".to_string(),
                ]);
            } else {
                let vf = if needs_pad {
                    format!(
                        "{prefix},format=rgba,pad={}:{}:0:0:color=black@0",
                        snap_even(eff_w),
                        snap_even(eff_h)
                    )
                } else {
                    prefix
                };
                cmd.extend([
                    "-map".to_string(),
                    "0:v:0".to_string(),
                    "-vf".to_string(),
                    vf,
                ]);
            }
            cmd.extend([
                "-r".to_string(),
                fps_s,
                "-c:v".to_string(),
                "libvpx-vp9".to_string(),
                "-crf".to_string(),
                q.to_string(),
                "-b:v".to_string(),
                "0".to_string(),
                "-auto-alt-ref".to_string(),
                "0".to_string(),
                "-pix_fmt".to_string(),
                "yuva420p".to_string(),
                "-metadata:s:v:0".to_string(),
                "alpha_mode=1".to_string(),
            ]);
            if audio_input.is_some() {
                cmd.extend([
                    "-map".to_string(),
                    "1:a:0".to_string(),
                    "-c:a".to_string(),
                    "libopus".to_string(),
                    "-b:a".to_string(),
                    "160k".to_string(),
                ]);
                if shortest {
                    cmd.push("-shortest".to_string());
                }
            } else {
                cmd.push("-an".to_string());
            }
        }
        VideoContainer::Mkv => {
            // Use FFV1 (lossless Matroska codec with native `yuva420p` alpha)
            // so `ffprobe`, `ffmpeg`, and media players decode transparency
            // natively without needing `-c:v libvpx-vp9`.
            let needs_pad = !eff_w.is_multiple_of(2) || !eff_h.is_multiple_of(2);
            if zero_transparent_rgb {
                let clean = build_zero_transparent_rgb_graph(&prefix, alpha_threshold);
                let fc = if needs_pad {
                    format!(
                        "{clean};[clean]format=rgba,pad={}:{}:0:0:color=black@0[vout]",
                        snap_even(eff_w),
                        snap_even(eff_h)
                    )
                } else {
                    format!("{clean};[clean]format=rgba[vout]")
                };
                cmd.extend([
                    "-filter_complex".to_string(),
                    fc,
                    "-map".to_string(),
                    "[vout]".to_string(),
                ]);
            } else {
                let vf = if needs_pad {
                    format!(
                        "{prefix},format=rgba,pad={}:{}:0:0:color=black@0",
                        snap_even(eff_w),
                        snap_even(eff_h)
                    )
                } else {
                    prefix
                };
                cmd.extend([
                    "-map".to_string(),
                    "0:v:0".to_string(),
                    "-vf".to_string(),
                    vf,
                ]);
            }
            cmd.extend([
                "-r".to_string(),
                fps_s,
                "-c:v".to_string(),
                "ffv1".to_string(),
                "-level".to_string(),
                "3".to_string(),
                "-g".to_string(),
                "1".to_string(),
                "-slicecrc".to_string(),
                "1".to_string(),
                "-pix_fmt".to_string(),
                "yuva420p".to_string(),
            ]);
            if audio_input.is_some() {
                cmd.extend([
                    "-map".to_string(),
                    "1:a:0".to_string(),
                    "-c:a".to_string(),
                    "libopus".to_string(),
                    "-b:a".to_string(),
                    "160k".to_string(),
                ]);
                if shortest {
                    cmd.push("-shortest".to_string());
                }
            } else {
                cmd.push("-an".to_string());
            }
        }
        VideoContainer::Mov => {
            if zero_transparent_rgb {
                let clean = build_zero_transparent_rgb_graph(&prefix, alpha_threshold);
                cmd.extend([
                    "-filter_complex".to_string(),
                    format!("{clean};[clean]format=rgba[vout]"),
                    "-map".to_string(),
                    "[vout]".to_string(),
                ]);
            } else {
                cmd.extend([
                    "-map".to_string(),
                    "0:v:0".to_string(),
                    "-vf".to_string(),
                    prefix,
                ]);
            }
            cmd.extend([
                "-r".to_string(),
                fps_s,
                "-c:v".to_string(),
                "prores_ks".to_string(),
                "-profile:v".to_string(),
                "4444".to_string(),
                "-pix_fmt".to_string(),
                "yuva444p10le".to_string(),
            ]);
            if audio_input.is_some() {
                cmd.extend([
                    "-map".to_string(),
                    "1:a:0".to_string(),
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    "192k".to_string(),
                ]);
                if shortest {
                    cmd.push("-shortest".to_string());
                }
            } else {
                cmd.push("-an".to_string());
            }
            cmd.extend(["-movflags".to_string(), "+faststart".to_string()]);
        }
    }
    cmd.push(output.to_string_lossy().into_owned());
    Ok(cmd)
}

// ── Action runners ───────────────────────────────────────────────────────────

fn resolve_target_container(args: &VideoOpsArgs, input: &Path) -> Result<VideoContainer> {
    if !args.format.trim().is_empty() {
        return VideoContainer::parse(&args.format);
    }
    if !args.output.trim().is_empty()
        && let Some(c) = VideoContainer::from_path(Path::new(args.output.trim()))
    {
        return Ok(c);
    }
    if args.in_place
        && let Some(c) = VideoContainer::from_path(input)
    {
        return Ok(c);
    }
    Ok(VideoContainer::Mp4)
}

async fn run_info(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "info").await?;

    let frame_count = match probe.frame_count {
        Some(n) => Some(n),
        None => count_video_frames(&input, timeout_secs.min(30), "video_ops", "info")
            .await
            .ok(),
    };

    let mut out = String::new();
    let _ = writeln!(out, "Video info: {}", input.display());
    if let (Some(w), Some(h)) = (probe.width, probe.height) {
        let ratio = f64::from(w) / f64::from(h);
        let orient = if w > h {
            "landscape"
        } else if h > w {
            "portrait"
        } else {
            "square"
        };
        let _ = writeln!(out, "  dimensions: {w}x{h} ({orient}, aspect {ratio:.3})");
    }
    match (probe.avg_fps, probe.r_fps) {
        (Some(avg), Some(r)) if probe.is_vfr() => {
            let _ = writeln!(
                out,
                "  fps: {avg:.3} avg / {r:.3} r_frame_rate (VFR detected — use `video_ops retime` to conform to CFR)"
            );
        }
        (Some(avg), _) => {
            let _ = writeln!(out, "  fps: {avg:.3} (CFR)");
        }
        (None, Some(r)) => {
            let _ = writeln!(out, "  fps: {r:.3}");
        }
        (None, None) => {}
    }
    if let Some(frames) = frame_count {
        let _ = writeln!(out, "  frames: {frames}");
    }
    if let Some(dur) = probe.duration {
        let _ = writeln!(out, "  duration: {dur:.3}s");
    }
    if let Some(codec) = &probe.video_codec {
        let pix = probe.pix_fmt.as_deref().unwrap_or("unknown");
        if probe.alpha_mode && !pix_fmt_has_alpha(pix) {
            let _ = writeln!(out, "  video_stream: {codec} ({pix}, alpha_mode=1)");
        } else if probe.has_alpha {
            let _ = writeln!(out, "  video_stream: {codec} ({pix}, alpha)");
        } else {
            let _ = writeln!(out, "  video_stream: {codec} ({pix})");
        }
    }
    if probe.has_audio {
        let ac = probe.audio_codec.as_deref().unwrap_or("unknown");
        let sr = probe
            .audio_sample_rate
            .map(|r| format!("{r} Hz"))
            .unwrap_or_else(|| "? Hz".to_string());
        let ch = match probe.audio_channels {
            Some(1) => "mono".to_string(),
            Some(2) => "stereo".to_string(),
            Some(n) => format!("{n}ch"),
            None => "?ch".to_string(),
        };
        let _ = writeln!(out, "  audio_stream: {ac} ({sr}, {ch})");
    } else {
        let _ = writeln!(out, "  audio_stream: none");
    }
    if let Some(br) = probe.bit_rate {
        let _ = writeln!(out, "  bit_rate: {:.0} kbps", br as f64 / 1000.0);
    }
    if let Some(size) = probe
        .file_size
        .or_else(|| fs::metadata(&input).ok().map(|m| m.len()))
    {
        let _ = writeln!(out, "  file_size: {} ({size} bytes)", format_bytes(size));
    }

    // Helpful ref2vid compatibility checks (MiniMax H3 expects 24fps CFR, 2–15s).
    let mut notes = Vec::new();
    if let Some(fps) = probe.fps
        && ((fps - 24.0).abs() > 0.05 || probe.is_vfr())
    {
        notes.push(format!(
            "fps is {fps:.2}{} (not 24fps CFR) — run `video_ops retime` with `fps=24` before `video_gen ref2vid`",
            if probe.is_vfr() { " VFR" } else { "" }
        ));
    }
    if let Some(dur) = probe.duration {
        if dur < 2.0 {
            notes.push(format!(
                "duration {dur:.2}s is under MiniMax H3 ref2vid minimum (2s)"
            ));
        } else if dur > 15.0 {
            notes.push(format!(
                "duration {dur:.2}s exceeds MiniMax H3 ref2vid maximum (15s) — use `video_ops trim`"
            ));
        }
    }
    for note in notes {
        let _ = writeln!(out, "  note: {note}");
    }

    Ok(out.trim_end().to_string())
}

async fn run_retime(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "retime").await?;
    let container = resolve_target_container(args, &input)?;
    let fps_tag = format_fps_arg(args.fps.unwrap_or(DEFAULT_TARGET_FPS)).replace('.', "_");
    let target =
        resolve_video_output_target(args, &input, &format!("{fps_tag}fps"), container, ctx)?;

    let (cmd, target_fps, mode) =
        build_retime_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "retime").await?;

    let mode_str = match mode {
        FpsMode::Drop => "drop/cfr",
        FpsMode::Interpolate => "interpolate (minterpolate)",
    };
    let mut details = vec![
        format!("source: {}", input.display()),
        format!("retime: {target_fps:.3}fps CFR ({mode_str})"),
    ];
    if args.start.is_some() || args.end.is_some() || args.duration.is_some() {
        details.push(format!(
            "window: start={:?} end={:?} duration={:?}",
            args.start, args.end, args.duration
        ));
    }
    Ok(finish_video_output(
        &format!("Retimed video to {target_fps:.2} fps CFR."),
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "retime",
        ctx,
    )
    .await)
}

async fn run_trim(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "trim").await?;
    let container = resolve_target_container(args, &input)?;
    let target = resolve_video_output_target(args, &input, "trimmed", container, ctx)?;

    let (cmd, fast_mode) = build_trim_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "trim").await?;

    let details = vec![
        format!("source: {}", input.display()),
        format!(
            "mode: {}",
            if fast_mode {
                "fast (stream copy)"
            } else {
                "accurate (re-encode)"
            }
        ),
    ];
    Ok(finish_video_output(
        "Trimmed video.",
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "trim",
        ctx,
    )
    .await)
}

async fn run_resize(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "resize").await?;
    let container = resolve_target_container(args, &input)?;
    let target = resolve_video_output_target(args, &input, "resized", container, ctx)?;

    let (cmd, tw, th, fit) =
        build_resize_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "resize").await?;

    let details = vec![
        format!("source: {}", input.display()),
        format!("target: {tw}x{th} (fit={fit:?})"),
    ];
    Ok(finish_video_output(
        &format!("Resized video to {tw}x{th}."),
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "resize",
        ctx,
    )
    .await)
}

async fn run_crop(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "crop").await?;
    let container = resolve_target_container(args, &input)?;
    let target = resolve_video_output_target(args, &input, "cropped", container, ctx)?;

    let (cmd, x, y, w, h) = build_crop_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "crop").await?;

    let details = vec![
        format!("source: {}", input.display()),
        format!("region: ({x},{y}) {w}x{h}"),
    ];
    Ok(finish_video_output(
        &format!("Cropped video to {w}x{h} at ({x},{y})."),
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "crop",
        ctx,
    )
    .await)
}

async fn run_transform(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "transform").await?;
    let container = resolve_target_container(args, &input)?;
    let target = resolve_video_output_target(args, &input, "transformed", container, ctx)?;

    let (cmd, desc) = build_transform_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "transform").await?;

    let details = vec![
        format!("source: {}", input.display()),
        format!("transform: {desc}"),
    ];
    Ok(finish_video_output(
        &format!("Transformed video ({desc})."),
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "transform",
        ctx,
    )
    .await)
}

async fn run_speed(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "speed").await?;
    let container = resolve_target_container(args, &input)?;
    let target = resolve_video_output_target(args, &input, "speed", container, ctx)?;

    let (cmd, factor) = build_speed_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "speed").await?;

    let details = vec![
        format!("source: {}", input.display()),
        format!("factor: {factor:.3}x"),
    ];
    Ok(finish_video_output(
        &format!("Adjusted video speed to {factor:.2}x."),
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "speed",
        ctx,
    )
    .await)
}

async fn run_audio(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let mode = AudioMode::parse(&args.audio_mode)?;

    match mode {
        AudioMode::Extract => {
            if args.in_place {
                bail!("`in_place=true` is not supported for `audio` `extract`.");
            }
            let probe = probe_video(&input, timeout_secs, "video_ops", "audio").await?;
            if !probe.has_audio {
                bail!(
                    "Input video '{}' has no audio stream to extract.",
                    input.display()
                );
            }
            let audio_fmt = AudioFormat::parse(&args.audio_format)?;
            let out_path = resolve_local_audio_output_path(
                &args.output,
                |dir| unique_derived_output_path(dir, &input, "audio", None, audio_fmt.ext()),
                ctx,
            )?;
            let cmd = build_audio_extract_args(&input, &out_path, audio_fmt);
            run_media_process("ffmpeg", &cmd, timeout_secs, "video_ops", "audio").await?;
            let meta = fs::metadata(&out_path).with_context(|| {
                format!(
                    "ffmpeg did not produce extracted audio '{}'",
                    out_path.display()
                )
            })?;
            if meta.len() == 0 {
                bail!(
                    "ffmpeg produced an empty audio file '{}'.",
                    out_path.display()
                );
            }
            let audio_meta = probe_video(&out_path, 5, "video_ops", "audio")
                .await
                .map(|p| p.to_audio_registry_metadata())
                .unwrap_or_else(|_| probe.to_audio_registry_metadata());
            let recorded = crate::audio_registry::register_edited_audio(
                ctx.session_id.as_deref(),
                out_path.clone(),
                None,
                audio_meta,
            );
            let mut out = String::new();
            if let Some(entry) = recorded {
                let _ = writeln!(
                    out,
                    "Extracted audio from {} (handle: a#{}).",
                    input.display(),
                    entry.id
                );
            } else {
                let _ = writeln!(out, "Extracted audio from {}.", input.display());
            }
            let _ = writeln!(out, "  format: {}", audio_fmt.ext());
            let _ = writeln!(out, "  size: {}", format_bytes(meta.len()));
            let _ = writeln!(out, "  audio: {}", out_path.display());
            Ok(out.trim_end().to_string())
        }
        AudioMode::Strip => {
            let container = resolve_target_container(args, &input)?;
            let target = resolve_video_output_target(args, &input, "muted", container, ctx)?;
            let cmd = build_audio_strip_args(&input, &target.write_path, container);
            run_ffmpeg_to_target(&cmd, &target, timeout_secs, "audio").await?;
            let details = vec![
                format!("source: {}", input.display()),
                "audio: stripped (lossless video copy)".to_string(),
            ];
            Ok(finish_video_output(
                "Stripped audio stream from video.",
                &details,
                &target.final_path,
                Some(&input),
                timeout_secs,
                "audio",
                ctx,
            )
            .await)
        }
        AudioMode::Replace => {
            let audio_path = resolve_input_audio_local(&args.audio_input, ctx)?;
            let audio_probe = probe_video(&audio_path, timeout_secs.min(30), "video_ops", "audio")
                .await
                .ok();
            if audio_probe.as_ref().is_some_and(|p| !p.has_audio) {
                bail!(
                    "Replacement audio source '{}' has no audio stream.",
                    audio_path.display()
                );
            }
            let container = resolve_target_container(args, &input)?;
            let target = resolve_video_output_target(args, &input, "muxed", container, ctx)?;
            let shortest = args.shortest.unwrap_or(true);
            let cmd = build_audio_replace_args(
                &input,
                &audio_path,
                audio_probe.as_ref(),
                &target.write_path,
                container,
                shortest,
            );
            run_ffmpeg_to_target(&cmd, &target, timeout_secs, "audio").await?;
            let details = vec![
                format!("video_source: {}", input.display()),
                format!("audio_source: {}", audio_path.display()),
                format!("shortest: {shortest}"),
            ];
            Ok(finish_video_output(
                "Replaced video audio track.",
                &details,
                &target.final_path,
                Some(&input),
                timeout_secs,
                "audio",
                ctx,
            )
            .await)
        }
    }
}

async fn run_transcode(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_input_video(&args.video, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "video_ops", "transcode").await?;
    let container = resolve_target_container(args, &input)?;
    let target = resolve_video_output_target(args, &input, "transcoded", container, ctx)?;

    let cmd = build_transcode_args(&input, &target.write_path, &probe, args, container)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "transcode").await?;

    let details = vec![
        format!("source: {}", input.display()),
        format!("format: {}", container.ext()),
    ];
    Ok(finish_video_output(
        &format!("Transcoded video to {}.", container.ext().to_uppercase()),
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "transcode",
        ctx,
    )
    .await)
}

async fn run_extract_frame(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    if args.in_place {
        bail!("`in_place=true` is not supported for `extract_frame`.");
    }
    let video_path = resolve_input_video(&args.video, ctx)?;
    let selector = parse_frame_selector(&args.frame, args.timestamp)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);

    let probe = probe_video(&video_path, timeout_secs, "video_ops", "extract_frame").await?;
    let exact_frame_count = match selector {
        FrameSelector::FromEnd(_) if probe.frame_count.is_none() => {
            Some(count_video_frames(&video_path, timeout_secs, "video_ops", "extract_frame").await?)
        }
        _ => probe.frame_count,
    };

    let frame_tag = format!("frame_{}", selector.filename_tag());
    let out_path = resolve_local_output_path(
        &args.output,
        |dir| unique_derived_output_path(dir, &video_path, &frame_tag, None, "png"),
        ctx,
    )?;

    let ffmpeg_args =
        build_extract_frame_args(&video_path, &out_path, selector, &probe, exact_frame_count)?;
    run_media_process(
        "ffmpeg",
        &ffmpeg_args,
        timeout_secs,
        "video_ops",
        "extract_frame",
    )
    .await?;

    let meta = fs::metadata(&out_path).with_context(|| {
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
        .map(|h| format!(" (i#{})", h.id))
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

async fn run_stitch(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    if args.in_place {
        bail!("`in_place=true` is not supported for `stitch`.");
    }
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
        probes.push(probe_video(path, timeout_secs, "video_ops", "stitch").await?);
    }

    let trim_seam_frames = args.trim_seam_frames.unwrap_or(DEFAULT_TRIM_SEAM_FRAMES);
    let plan = build_stitch_filter_complex(&probes, trim_seam_frames, args.audio_crossfade_ms)?;

    let out_path = resolve_local_output_path(
        &args.output,
        |dir| unique_tagged_output_path(dir, "stitched", "mp4"),
        ctx,
    )?;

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
    let crf = args.crf.unwrap_or(DEFAULT_CRF_H264);
    if crf > 51 {
        bail!("Invalid `crf` {crf} for H.264. Expected 0..=51.");
    }
    let preset = validate_preset(&args.preset)?;
    ffmpeg_args.extend([
        "-c:v".to_string(),
        "libx264".to_string(),
        "-preset".to_string(),
        preset.to_string(),
        "-crf".to_string(),
        crf.to_string(),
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

    run_media_process("ffmpeg", &ffmpeg_args, timeout_secs, "video_ops", "stitch").await?;

    let meta = fs::metadata(&out_path).with_context(|| {
        format!(
            "ffmpeg did not produce stitched output '{}'",
            out_path.display()
        )
    })?;
    if meta.len() == 0 {
        bail!(
            "ffmpeg produced an empty stitched video '{}'.",
            out_path.display()
        );
    }

    let mut details = Vec::new();
    for (i, path) in input_paths.iter().enumerate() {
        details.push(format!("clip {}: {}", i + 1, path.display()));
    }
    details.push(format!(
        "seam: trim_seam_frames={}  audio_crossfade={:.1}ms  audio={}",
        plan.trim_seam_frames,
        plan.effective_crossfade_ms,
        if plan.has_audio { "stereo" } else { "none" }
    ));
    details.push(format!(
        "canvas: {}x{} @ {:.2}fps",
        plan.target_width, plan.target_height, plan.target_fps
    ));

    Ok(finish_video_output(
        &format!("Stitched {} video(s) into a single MP4.", input_paths.len()),
        &details,
        &out_path,
        input_paths.first().map(PathBuf::as_path),
        timeout_secs,
        "stitch",
        ctx,
    )
    .await)
}

struct PreparedFrames {
    count: usize,
    width: u32,
    height: u32,
    crop_rect: Option<CropRect>,
    _manifest_dir: tempfile::TempDir,
    manifest_path: PathBuf,
}

fn prepare_frame_sequence(
    dir: &Path,
    pattern: &str,
    crop_to_content: bool,
    crop_padding: u32,
    alpha_threshold: u8,
    needs_even: bool,
) -> Result<PreparedFrames> {
    let frames = collect_frame_files(dir, pattern)?;
    let (width, height) = image::image_dimensions(&frames[0]).with_context(|| {
        format!(
            "Cannot read dimensions of first frame '{}'",
            frames[0].display()
        )
    })?;
    for f in frames.iter().skip(1) {
        let (fw, fh) = image::image_dimensions(f)
            .with_context(|| format!("Cannot read dimensions of frame '{}'", f.display()))?;
        if (fw, fh) != (width, height) {
            bail!(
                "Frame '{}' is {fw}x{fh}, but the first frame is {width}x{height}. All frames must share the same dimensions.",
                f.display()
            );
        }
    }
    let crop_rect = if crop_to_content {
        compute_union_content_bbox(
            &frames,
            width,
            height,
            crop_padding,
            alpha_threshold,
            needs_even,
        )?
    } else {
        None
    };
    let (_manifest_dir, manifest_path) = write_ffconcat_manifest(&frames)?;
    Ok(PreparedFrames {
        count: frames.len(),
        width,
        height,
        crop_rect,
        _manifest_dir,
        manifest_path,
    })
}

async fn run_encode_frames(args: &VideoOpsArgs, ctx: &ToolContext) -> Result<String> {
    if args.in_place {
        bail!("`in_place=true` is not supported for `encode_frames`.");
    }
    let frames_raw = args.frames.trim();
    if frames_raw.is_empty() {
        bail!(
            "`encode_frames` requires `frames` (a directory or glob pattern of image files, e.g. `frames/*.png`)."
        );
    }
    let (base, pattern) = split_glob(frames_raw);
    let dir = resolve_frames_dir(&base, ctx)?;
    let fps = validate_fps(args.fps.unwrap_or(DEFAULT_TARGET_FPS))?;
    let container = resolve_encode_container(args)?;
    let timeout_secs = args.timeout_secs.unwrap_or(ENCODE_FRAMES_TIMEOUT_SECS);
    let background = parse_optional_background_color(&args.background)?;
    let preset = validate_preset(&args.preset)?;
    let shortest = args.shortest.unwrap_or(true);
    let zero_transparent_rgb = args.zero_transparent_rgb.unwrap_or(true);
    let crop_to_content = args.crop_to_content.unwrap_or(true);
    let crop_padding = args.crop_padding.unwrap_or(0);
    let alpha_threshold = args.alpha_threshold.unwrap_or(0);
    if alpha_threshold == 255 {
        bail!("Invalid `alpha_threshold` 255. Expected 0..=254.");
    }

    let has_audio_arg = !args.audio_input.trim().is_empty();
    let audio_path = if args.mute || container == VideoContainer::Gif || !has_audio_arg {
        None
    } else {
        let resolved = resolve_input_audio_local(&args.audio_input, ctx)?;
        let audio_probe = probe_video(
            &resolved,
            timeout_secs.min(30),
            "video_ops",
            "encode_frames",
        )
        .await
        .ok();
        if audio_probe.as_ref().is_some_and(|p| !p.has_audio) {
            bail!("Audio source '{}' has no audio stream.", resolved.display());
        }
        Some(resolved)
    };

    let out_path = resolve_local_output_path(
        &args.output,
        |dir| unique_tagged_output_path(dir, "frames_encoded", container.ext()),
        ctx,
    )?;

    let needs_even = matches!(
        container,
        VideoContainer::Webm | VideoContainer::Mkv | VideoContainer::Mp4
    );
    let dir_for_task = dir.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        prepare_frame_sequence(
            &dir_for_task,
            &pattern,
            crop_to_content,
            crop_padding,
            alpha_threshold,
            needs_even,
        )
    })
    .await
    .context("Frame sequence preparation task panicked")??;

    let cmd = build_encode_frames_args(
        &prepared.manifest_path,
        &out_path,
        container,
        fps,
        prepared.width,
        prepared.height,
        args.crf,
        preset,
        background.as_deref(),
        audio_path.as_deref(),
        shortest,
        prepared.crop_rect,
        zero_transparent_rgb,
        alpha_threshold,
    )?;
    run_media_process("ffmpeg", &cmd, timeout_secs, "video_ops", "encode_frames").await?;
    drop(prepared._manifest_dir);

    let meta = fs::metadata(&out_path)
        .with_context(|| format!("ffmpeg did not produce output '{}'", out_path.display()))?;
    if meta.len() == 0 {
        bail!(
            "ffmpeg produced an empty output file '{}'.",
            out_path.display()
        );
    }

    let out_probe = probe_video(
        &out_path,
        timeout_secs.min(30),
        "video_ops",
        "encode_frames",
    )
    .await
    .ok();
    let alpha_verified = out_probe.as_ref().is_some_and(|p| p.has_alpha);
    let alpha_note = match container {
        VideoContainer::Webm => {
            if alpha_verified {
                "alpha: preserved (VP9 alpha_mode=1; decode with libvpx-vp9)".to_string()
            } else {
                "alpha: WARNING — output WebM stream did not report alpha_mode=1".to_string()
            }
        }
        VideoContainer::Mkv => {
            if alpha_verified {
                "alpha: preserved (FFV1 yuva420p, natively decoded)".to_string()
            } else {
                "alpha: WARNING — output MKV stream did not report an alpha pix_fmt".to_string()
            }
        }
        VideoContainer::Mov => {
            if alpha_verified {
                "alpha: preserved (ProRes 4444 yuva444p10le)".to_string()
            } else {
                "alpha: WARNING — output MOV stream did not report an alpha pix_fmt".to_string()
            }
        }
        VideoContainer::Gif => match background.as_deref() {
            Some(bg) => format!("alpha: flattened onto {bg}"),
            None => "alpha: preserved (1-bit GIF transparency)".to_string(),
        },
        VideoContainer::Mp4 => format!(
            "alpha: flattened onto {}",
            background.as_deref().unwrap_or("black")
        ),
    };
    let audio_note = if audio_path.is_some() {
        format!("audio: muxed (shortest={shortest})")
    } else if has_audio_arg && container == VideoContainer::Gif {
        "audio: none (ignored for gif)".to_string()
    } else if has_audio_arg && args.mute {
        "audio: none (muted)".to_string()
    } else {
        "audio: none".to_string()
    };
    let mut details = vec![
        format!(
            "frames: {} image(s) from '{}'",
            prepared.count,
            dir.display()
        ),
        format!("fps: {fps:.3} CFR"),
        format!("format: {}", container.ext()),
        alpha_note,
    ];
    if zero_transparent_rgb
        && matches!(
            container,
            VideoContainer::Webm | VideoContainer::Mkv | VideoContainer::Mov
        )
        || (zero_transparent_rgb && container == VideoContainer::Gif && background.is_none())
    {
        details.push(format!(
            "transparent_rgb: zeroed (alpha <= {alpha_threshold})"
        ));
    }
    if let Some(r) = prepared.crop_rect {
        details.push(format!(
            "cropped: {}x{} -> {}x{} at ({}, {})",
            prepared.width, prepared.height, r.width, r.height, r.x, r.y
        ));
    }
    details.push(audio_note);
    Ok(finish_video_output_with_probe(
        &format!(
            "Encoded {} frames into {}.",
            prepared.count,
            container.ext().to_uppercase()
        ),
        &details,
        &out_path,
        None,
        out_probe,
        ctx,
    ))
}

// ── Tool trait impls ─────────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "video_ops";
    const DESCRIPTION: &'static str = "Deterministic local video manipulation via `ffmpeg`/`ffprobe` (offline, no GPU server). Actions: `info` (inspect resolution, fps + VFR detection, frames, duration, codecs, audio, and `ref2vid` compatibility), `retime` (convert frame rate to CFR — defaults to 24fps, `fps_mode=\"drop\"|\"interpolate\"`, plus optional single-pass `start`/`end`/`duration`, `width`/`height`, `mute`), `trim` (cut segment with `start`/`end`/`duration`; `mode=\"accurate\"` frame-exact re-encode or `mode=\"fast\"` lossless stream copy), `resize` (scale with even-pixel snapping; `fit=\"contain\"|\"cover\"|\"pad\"|\"stretch\"`), `crop` (exact `x`/`y`/`width`/`height` region), `transform` (`degrees=90|180|270` and/or `flip=\"horizontal\"|\"vertical\"`), `speed` (playback multiplier `factor` in `0.1..=10.0` with synced `atempo` audio), `audio` (`audio_mode=\"extract\"|\"strip\"|\"replace\"` — extract soundtrack to `.wav`/`.mp3`/`.flac`/`.aac`/`.ogg`, strip audio losslessly, or mux `audio_input`), `transcode` (single-pass format/codec conversion to `mp4`/`webm`/`mkv`/`mov`/`gif` with optional trim/fps/resize/crf/mute), `extract_frame` (extract `frame=\"last\"|\"first\"|\"-N\"|\"<index>\"` or `timestamp=<secs>` as a lossless PNG), `stitch` (concatenate 2+ clips with duplicate seam-frame trimming and sync-locked stereo audio crossfade), and `encode_frames` (encode an image sequence — directory or glob pattern — into a video at `fps`; default container `mkv` [FFV1 `yuva420p`, alpha natively decoded]; also preserves alpha for `webm` [VP9 `alpha_mode=1`, needs `libvpx-vp9` to decode] and `mov` [ProRes 4444], and by default `gif`, or flattens onto `background` for `mp4`/`gif`; defaults `zero_transparent_rgb=true` to wipe background RGB under transparent pixels and `crop_to_content=true` to trim empty transparent margins to the union content bounding box; optional `crop_padding`, `alpha_threshold`, and `audio_input` mux). Outputs default to a new file in `video_output_dir` (or `audio_output_dir` for extracted audio) and are tracked via `last_edited_video` / `last_audio` / `i#N` / `v#N`.";
    const SUBACTIONS: &'static [&'static str] = &[
        "info",
        "retime",
        "trim",
        "resize",
        "crop",
        "transform",
        "speed",
        "audio",
        "transcode",
        "extract_frame",
        "stitch",
        "encode_frames",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("info");
    const PARAM_HINT: &'static str = "<info|retime|trim|resize|crop|transform|speed|audio|transcode|extract_frame|stitch|encode_frames> [video] [key=value ...]";
    const SHORT_SUMMARY: &'static str = "Inspect, retime (fps), trim, resize, crop, transform, speed, audio-edit, transcode, extract frames, encode image sequences into video, or stitch local videos via ffmpeg/ffprobe.";
    type Args = VideoOpsArgs;

    fn positional_keys(token: &str, map: &Map<String, Value>) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("info") {
            "extract_frame" => &["video", "frame"],
            "stitch" => &["output"],
            "encode_frames" => &["frames"],
            _ => &["video"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("info");
        match action {
            "retime" => {
                let fps = args
                    .get("fps")
                    .and_then(Value::as_f64)
                    .unwrap_or(DEFAULT_TARGET_FPS);
                Some(format!("retime -> {fps:.0}fps"))
            }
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
            "encode_frames" => {
                let fps = args
                    .get("fps")
                    .and_then(Value::as_f64)
                    .unwrap_or(DEFAULT_TARGET_FPS);
                Some(format!("encode_frames @ {fps:.0}fps"))
            }
            "audio" => {
                let mode = args
                    .get("audio_mode")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("extract");
                Some(format!("audio ({mode})"))
            }
            "speed" => args
                .get("factor")
                .and_then(Value::as_f64)
                .map(|f| format!("speed ({f:.2}x)"))
                .or_else(|| Some("speed".to_string())),
            _ => Some(action.to_string()),
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            VideoOpsAction::Info => run_info(&args, ctx).await,
            VideoOpsAction::Retime => run_retime(&args, ctx).await,
            VideoOpsAction::Trim => run_trim(&args, ctx).await,
            VideoOpsAction::Resize => run_resize(&args, ctx).await,
            VideoOpsAction::Crop => run_crop(&args, ctx).await,
            VideoOpsAction::Transform => run_transform(&args, ctx).await,
            VideoOpsAction::Speed => run_speed(&args, ctx).await,
            VideoOpsAction::Audio => run_audio(&args, ctx).await,
            VideoOpsAction::Transcode => run_transcode(&args, ctx).await,
            VideoOpsAction::ExtractFrame => run_extract_frame(&args, ctx).await,
            VideoOpsAction::Stitch => run_stitch(&args, ctx).await,
            VideoOpsAction::EncodeFrames => run_encode_frames(&args, ctx).await,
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
        LastGeneratedVideo, last_edited_audio_file, record_edited_video_path,
        record_generated_video,
    };
    use crate::tools::{SessionToolState, ToolContext};
    use serde_json::json;
    use std::process::Stdio;

    fn sample_probe() -> VideoProbeInfo {
        VideoProbeInfo {
            width: Some(1344),
            height: Some(768),
            fps: Some(24.0),
            avg_fps: Some(24.0),
            r_fps: Some(24.0),
            frame_count: Some(124),
            duration: Some(5.166667),
            video_codec: Some("h264".into()),
            pix_fmt: Some("yuv420p".into()),
            has_alpha: false,
            alpha_mode: false,
            bit_rate: Some(2_000_000),
            format_name: Some("mp4".into()),
            file_size: Some(1_000_000),
            has_audio: true,
            audio_codec: Some("aac".into()),
            audio_sample_rate: Some(48000),
            audio_channels: Some(2),
        }
    }

    fn test_ctx(session_id: Option<&str>, out_dir: &Path) -> ToolContext {
        let config = Config {
            comfyui: ComfyUiSettings {
                video_output_dir: out_dir.to_string_lossy().into_owned(),
                audio_output_dir: out_dir.to_string_lossy().into_owned(),
                ..ComfyUiSettings::default()
            },
            ..Config::default()
        };
        ToolContext {
            root: dunce::canonicalize(out_dir).unwrap(),
            max_output_size: 8192,
            active_skill: None,
            session_id: session_id.map(str::to_string),
            session_tools: SessionToolState::default(),
            config,
            attachments: None,
            bg_tasks: None,
        }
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

        assert!(parse_frame_selector("last", Some(1.0)).is_err());
        assert!(parse_frame_selector("", Some(f64::NAN)).is_err());
        assert!(parse_frame_selector("middle", None).is_err());
    }

    #[test]
    fn build_extract_frame_args_handles_all_selector_modes() {
        let probe = sample_probe();
        let vid = Path::new("/tmp/clip.mp4");
        let out = Path::new("/tmp/frame.png");

        let last_args =
            build_extract_frame_args(vid, out, FrameSelector::Last, &probe, Some(124)).unwrap();
        assert!(last_args.windows(2).any(|w| w == ["-sseof", "-2"]));
        assert!(last_args.windows(2).any(|w| w == ["-update", "1"]));

        let end3_args =
            build_extract_frame_args(vid, out, FrameSelector::FromEnd(3), &probe, Some(124))
                .unwrap();
        assert!(end3_args.iter().any(|a| a == "select=eq(n\\,121)"));

        // VP9 with Matroska alpha_mode=1 must prepend `-c:v libvpx-vp9` before `-i`.
        let vp9_alpha_probe = VideoProbeInfo {
            video_codec: Some("vp9".into()),
            pix_fmt: Some("yuv420p".into()),
            has_alpha: true,
            alpha_mode: true,
            ..sample_probe()
        };
        let vp9_args =
            build_extract_frame_args(vid, out, FrameSelector::First, &vp9_alpha_probe, Some(124))
                .unwrap();
        let dec_pos = vp9_args
            .windows(2)
            .position(|w| w == ["-c:v", "libvpx-vp9"])
            .expect("expected -c:v libvpx-vp9 for VP9 alpha_mode=1");
        let in_pos = vp9_args.iter().position(|a| a == "-i").unwrap();
        assert!(
            dec_pos < in_pos,
            "decoder override must precede -i: {vp9_args:?}"
        );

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
        let clip1 = sample_probe();
        let clip2 = VideoProbeInfo {
            width: Some(1280),
            height: Some(704),
            ..sample_probe()
        };

        let plan = build_stitch_filter_complex(&[clip1.clone(), clip2.clone()], 1, None).unwrap();
        assert!(plan.has_audio);
        assert!((plan.effective_crossfade_ms - 1000.0 / 24.0).abs() < 1e-6);
        assert!(
            plan.filter_complex
                .contains("[1:v]trim=start_frame=1,setpts=PTS-STARTPTS")
        );
        assert!(
            plan.filter_complex
                .contains("scale=1344:768:force_original_aspect_ratio=decrease")
        );
        assert!(
            plan.filter_complex
                .contains("pad=1344:768:(ow-iw)/2:(oh-ih)/2")
        );
        assert!(
            plan.filter_complex
                .contains("[v0][v1]concat=n=2:v=1:a=0[vout]")
        );
        assert!(
            plan.filter_complex
                .contains("[a0][a1]acrossfade=d=0.041667:c1=tri:c2=tri[aout]")
        );
        assert!(!plan.filter_complex.contains("atrim=start="));

        let hard =
            build_stitch_filter_complex(&[clip1.clone(), clip2.clone()], 1, Some(0)).unwrap();
        assert_eq!(hard.effective_crossfade_ms, 0.0);
        assert!(hard.filter_complex.contains("atrim=start=0.041667"));
        assert!(
            hard.filter_complex
                .contains("[a0][a1]concat=n=2:v=0:a=1[aout]")
        );

        let silent = VideoProbeInfo {
            has_audio: false,
            ..clip1.clone()
        };
        let mixed = build_stitch_filter_complex(&[clip1.clone(), silent], 1, None).unwrap();
        assert!(mixed.has_audio);
        assert!(
            mixed
                .filter_complex
                .contains("anullsrc=channel_layout=stereo:sample_rate=48000")
        );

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

        assert!(build_stitch_filter_complex(std::slice::from_ref(&clip1), 1, None).is_err());
        assert!(
            build_stitch_filter_complex(&[clip1.clone(), clip2.clone()], 1, Some(5000)).is_err()
        );
        assert!(build_stitch_filter_complex(&[clip1, clip2], 124, None).is_err());
    }

    #[test]
    fn build_retime_trim_resize_crop_speed_and_atempo_builders() {
        let probe = sample_probe();
        let src = Path::new("/tmp/in.mp4");
        let dst = Path::new("/tmp/out.mp4");

        // Retime default -> 24fps CFR with stream-copied AAC audio.
        let retime_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "retime"
        }))
        .unwrap();
        let (cmd, fps, mode) =
            build_retime_args(src, dst, &probe, &retime_args, VideoContainer::Mp4).unwrap();
        assert_eq!(fps, 24.0);
        assert_eq!(mode, FpsMode::Drop);
        assert!(cmd.windows(2).any(|w| w == ["-vf", "fps=24"]));
        assert!(cmd.windows(2).any(|w| w == ["-fps_mode", "cfr"]));
        assert!(cmd.windows(2).any(|w| w == ["-c:a", "copy"]));

        // Retime interpolate + single-pass trim -> re-encodes audio to AAC.
        let interp_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "retime",
            "fps": 24,
            "fps_mode": "interpolate",
            "start": 1.0,
            "duration": 3.0
        }))
        .unwrap();
        let (cmd_i, _, mode_i) =
            build_retime_args(src, dst, &probe, &interp_args, VideoContainer::Mp4).unwrap();
        assert_eq!(mode_i, FpsMode::Interpolate);
        assert!(cmd_i.iter().any(|a| a.contains("minterpolate=fps=24")));
        assert!(cmd_i.windows(2).any(|w| w == ["-c:a", "aac"]));

        // Opus audio into MP4 must re-encode to AAC instead of failing stream copy.
        let opus_probe = VideoProbeInfo {
            audio_codec: Some("opus".into()),
            ..sample_probe()
        };
        let (cmd_o, _, _) =
            build_retime_args(src, dst, &opus_probe, &retime_args, VideoContainer::Mp4).unwrap();
        assert!(cmd_o.windows(2).any(|w| w == ["-c:a", "aac"]));

        // Trim fast rejects fps.
        let bad_trim: VideoOpsArgs = serde_json::from_value(json!({
            "action": "trim",
            "start": 1.0,
            "mode": "fast",
            "fps": 24
        }))
        .unwrap();
        assert!(build_trim_args(src, dst, &probe, &bad_trim, VideoContainer::Mp4).is_err());

        // Crop rejects odd dimensions and out-of-bounds.
        let odd_crop: VideoOpsArgs = serde_json::from_value(json!({
            "action": "crop",
            "width": 101,
            "height": 100
        }))
        .unwrap();
        assert!(build_crop_args(src, dst, &probe, &odd_crop, VideoContainer::Mp4).is_err());

        let oob_crop: VideoOpsArgs = serde_json::from_value(json!({
            "action": "crop",
            "x": 1300,
            "width": 100,
            "height": 100
        }))
        .unwrap();
        assert!(build_crop_args(src, dst, &probe, &oob_crop, VideoContainer::Mp4).is_err());

        // Chained atempo for extreme factors.
        assert_eq!(build_atempo_chain(4.0), "atempo=2.0,atempo=2.000000");
        assert_eq!(build_atempo_chain(0.25), "atempo=0.5,atempo=0.500000");
        assert_eq!(build_atempo_chain(1.5), "atempo=1.500000");

        // GIF transcode builds 2-pass palette filter_complex with -an.
        let gif_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "transcode",
            "format": "gif",
            "fps": 12,
            "width": 320
        }))
        .unwrap();
        let gif_cmd = build_transcode_args(
            src,
            Path::new("/tmp/out.gif"),
            &probe,
            &gif_args,
            VideoContainer::Gif,
        )
        .unwrap();
        assert!(gif_cmd.iter().any(|a| a.contains("palettegen")));
        assert!(gif_cmd.iter().any(|a| a == "-an"));
    }

    #[test]
    fn metadata_and_positional_keys() {
        let mut map = serde_json::Map::new();
        assert_eq!(Tool::positional_keys("retime", &map), &["action"]);
        assert_eq!(Tool::positional_keys("extract_frame", &map), &["action"]);
        assert_eq!(Tool::positional_keys("stitch", &map), &["action"]);
        map.insert("action".into(), json!("extract_frame"));
        assert_eq!(Tool::positional_keys("clip.mp4", &map), &["video", "frame"]);

        assert_eq!(
            Tool::header_label(&json!({ "action": "retime", "fps": 24 })).as_deref(),
            Some("retime -> 24fps")
        );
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
        assert_eq!(
            Tool::header_label(&json!({ "action": "encode_frames", "fps": 30 })).as_deref(),
            Some("encode_frames @ 30fps")
        );
    }

    #[test]
    fn encode_frames_helpers_sort_glob_manifest_and_args() {
        // natural_cmp: numeric-aware ordering + deterministic zero-padded tie-break
        assert_eq!(
            natural_cmp("frame_2.png", "frame_10.png"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            natural_cmp("frame_10.png", "frame_2.png"),
            std::cmp::Ordering::Greater
        );
        assert_eq!(
            natural_cmp("frame_007.png", "frame_7.png"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            natural_cmp("frame_7.png", "frame_007.png"),
            std::cmp::Ordering::Greater
        );
        assert_eq!(natural_cmp("a.png", "a.png"), std::cmp::Ordering::Equal);

        // split_glob: single-level, multi-segment, and root-level globs
        assert_eq!(
            split_glob("frames/*.png"),
            ("frames".to_string(), "*.png".to_string())
        );
        assert_eq!(
            split_glob("/a/b/frame_*.png"),
            ("/a/b".to_string(), "frame_*.png".to_string())
        );
        assert_eq!(
            split_glob("plain_dir"),
            ("plain_dir".to_string(), "*".to_string())
        );
        assert_eq!(split_glob("*.png"), (".".to_string(), "*.png".to_string()));
        assert_eq!(split_glob("/*.png"), ("/".to_string(), "*.png".to_string()));
        assert_eq!(
            split_glob("renders/shot_*/frame_*.png"),
            ("renders".to_string(), "shot_*/frame_*.png".to_string())
        );
        assert_eq!(
            split_glob("frames/**/*.png"),
            ("frames".to_string(), "**/*.png".to_string())
        );

        // parse_optional_background_color
        assert_eq!(parse_optional_background_color("").unwrap(), None);
        assert_eq!(
            parse_optional_background_color("white").unwrap().as_deref(),
            Some("white")
        );
        assert_eq!(
            parse_optional_background_color("grey").unwrap().as_deref(),
            Some("gray")
        );
        assert_eq!(
            parse_optional_background_color("#FF8800")
                .unwrap()
                .as_deref(),
            Some("0xff8800")
        );
        assert_eq!(
            parse_optional_background_color("0xff8800")
                .unwrap()
                .as_deref(),
            Some("0xff8800")
        );
        assert!(parse_optional_background_color("#GGGGGG").is_err());

        // format_ffconcat_manifest: escaping, jpeg/jpg alias, mixed-ext rejection
        let manifest = format_ffconcat_manifest(&[
            PathBuf::from("/tmp/it's frame 1.jpg"),
            PathBuf::from("/tmp/it's frame 2.jpeg"),
        ])
        .unwrap();
        assert!(manifest.starts_with("ffconcat version 1.0\n"));
        assert!(manifest.contains(r"file '/tmp/it'\''s frame 1.jpg'"));
        assert_eq!(manifest.matches("frame 2.jpeg").count(), 1);
        assert!(
            format_ffconcat_manifest(&[PathBuf::from("/tmp/a.png"), PathBuf::from("/tmp/b.jpg"),])
                .is_err()
        );

        // write_ffconcat_manifest stores intermediates under Archon's cache temp dir (~/.cache/archon/tmp).
        let (manifest_dir, written_manifest) = write_ffconcat_manifest(&[
            PathBuf::from("/tmp/frame_1.png"),
            PathBuf::from("/tmp/frame_2.png"),
        ])
        .unwrap();
        assert!(
            manifest_dir.path().starts_with(resolve_media_temp_dir()),
            "manifest temp dir should live under {}: got {}",
            resolve_media_temp_dir().display(),
            manifest_dir.path().display()
        );
        assert!(written_manifest.is_file());
        drop(manifest_dir);

        // build_encode_frames_args across all containers
        let manifest_path = Path::new("/tmp/frames.ffconcat");
        let webm_out = Path::new("/tmp/out.webm");
        let webm = build_encode_frames_args(
            manifest_path,
            webm_out,
            VideoContainer::Webm,
            24.0,
            63,
            65,
            None,
            "medium",
            None,
            None,
            true,
            None,
            true,
            0,
        )
        .unwrap();
        assert!(webm.windows(2).any(|w| w == ["-f", "concat"]));
        assert!(webm.windows(2).any(|w| w == ["-c:v", "libvpx-vp9"]));
        assert!(webm.windows(2).any(|w| w == ["-pix_fmt", "yuva420p"]));
        assert!(webm.windows(2).any(|w| w == ["-auto-alt-ref", "0"]));
        assert!(
            webm.windows(2)
                .any(|w| w == ["-metadata:s:v:0", "alpha_mode=1"])
        );
        assert!(webm.iter().any(|a| a.contains("maskedmerge=planes=7")));
        assert!(
            webm.iter()
                .any(|a| a.contains("pad=64:66:0:0:color=black@0"))
        );
        assert!(webm.iter().any(|a| a == "-an"));

        // MKV uses natively decoded FFV1 yuva420p (not VP9 alpha_mode side-data).
        let mkv = build_encode_frames_args(
            manifest_path,
            Path::new("/tmp/out.mkv"),
            VideoContainer::Mkv,
            24.0,
            63,
            65,
            None,
            "medium",
            None,
            None,
            true,
            Some(CropRect {
                x: 4,
                y: 6,
                width: 40,
                height: 30,
            }),
            true,
            0,
        )
        .unwrap();
        assert!(mkv.windows(2).any(|w| w == ["-c:v", "ffv1"]));
        assert!(mkv.windows(2).any(|w| w == ["-level", "3"]));
        assert!(mkv.windows(2).any(|w| w == ["-pix_fmt", "yuva420p"]));
        assert!(mkv.iter().any(|a| a.contains("crop=40:30:4:6")));
        assert!(mkv.iter().any(|a| a.contains("maskedmerge=planes=7")));

        let mp4 = build_encode_frames_args(
            manifest_path,
            Path::new("/tmp/out.mp4"),
            VideoContainer::Mp4,
            24.0,
            63,
            65,
            None,
            "medium",
            Some("white"),
            None,
            true,
            None,
            true,
            0,
        )
        .unwrap();
        assert!(mp4.windows(2).any(|w| w == ["-pix_fmt", "yuv420p"]));
        assert!(mp4.iter().any(|a| a.contains("pad=64:66:0:0:color=white")));
        assert!(mp4.iter().any(|a| a.contains("drawbox=t=fill:color=white")));
        assert!(mp4.iter().any(|a| a.contains("overlay=0:0")));

        let gif_transparent = build_encode_frames_args(
            manifest_path,
            Path::new("/tmp/out.gif"),
            VideoContainer::Gif,
            12.0,
            64,
            64,
            None,
            "medium",
            None,
            None,
            true,
            None,
            true,
            0,
        )
        .unwrap();
        assert!(
            gif_transparent
                .iter()
                .any(|a| a.contains("reserve_transparent=1"))
        );
        assert!(!gif_transparent.iter().any(|a| a.contains("drawbox=")));

        let gif_flat = build_encode_frames_args(
            manifest_path,
            Path::new("/tmp/out.gif"),
            VideoContainer::Gif,
            12.0,
            64,
            64,
            None,
            "medium",
            Some("black"),
            None,
            true,
            None,
            true,
            0,
        )
        .unwrap();
        assert!(
            gif_flat
                .iter()
                .any(|a| a.contains("drawbox=t=fill:color=black"))
        );
        assert!(gif_flat.iter().any(|a| a.contains("overlay=0:0")));

        let mov = build_encode_frames_args(
            manifest_path,
            Path::new("/tmp/out.mov"),
            VideoContainer::Mov,
            24.0,
            64,
            64,
            None,
            "medium",
            None,
            None,
            true,
            None,
            false,
            0,
        )
        .unwrap();
        assert!(mov.windows(2).any(|w| w == ["-c:v", "prores_ks"]));
        assert!(mov.windows(2).any(|w| w == ["-profile:v", "4444"]));
        assert!(mov.windows(2).any(|w| w == ["-pix_fmt", "yuva444p10le"]));

        // audio mux mapping + shortest toggle
        let with_audio = build_encode_frames_args(
            manifest_path,
            webm_out,
            VideoContainer::Webm,
            24.0,
            64,
            64,
            None,
            "medium",
            None,
            Some(Path::new("/tmp/a.wav")),
            false,
            None,
            true,
            0,
        )
        .unwrap();
        assert!(with_audio.windows(2).any(|w| w == ["-map", "1:a:0"]));
        assert!(with_audio.windows(2).any(|w| w == ["-c:a", "libopus"]));
        assert!(!with_audio.iter().any(|a| a == "-shortest"));

        // CRF bounds
        assert!(
            build_encode_frames_args(
                manifest_path,
                Path::new("/tmp/out.mp4"),
                VideoContainer::Mp4,
                24.0,
                64,
                64,
                Some(52),
                "medium",
                None,
                None,
                true,
                None,
                true,
                0,
            )
            .is_err()
        );
        assert!(
            build_encode_frames_args(
                manifest_path,
                webm_out,
                VideoContainer::Webm,
                24.0,
                64,
                64,
                Some(64),
                "medium",
                None,
                None,
                true,
                None,
                true,
                0,
            )
            .is_err()
        );
    }

    #[test]
    fn encode_frames_dir_and_collect_security_and_nested_globs() {
        let base_tmp = tempfile::tempdir().unwrap();
        let video_out = base_tmp.path().join("videos");
        let sibling_secret = base_tmp.path().join("secret");
        let sub_frames = video_out.join("renders");
        let shot2 = sub_frames.join("shot_2");
        let shot10 = sub_frames.join("shot_10");
        fs::create_dir_all(&shot2).unwrap();
        fs::create_dir_all(&shot10).unwrap();
        fs::create_dir_all(&sibling_secret).unwrap();

        let ctx = test_ctx(Some("sess-frames-sec"), &video_out);

        // Relative path traversal must not escape video_output_dir.
        assert!(resolve_frames_dir("../secret", &ctx).is_err());
        assert!(resolve_frames_dir("../../../../etc", &ctx).is_err());
        // Nonexistent or disallowed absolute paths must error rather than falling back.
        assert!(resolve_frames_dir("/nonexistent/archon_encode_frames_dir", &ctx).is_err());
        assert!(resolve_frames_dir("/etc", &ctx).is_err());
        // Relative subdir inside video_output_dir resolves cleanly.
        assert_eq!(
            resolve_frames_dir("renders", &ctx).unwrap(),
            dunce::canonicalize(&sub_frames).unwrap()
        );

        // Nested glob collects naturally across subdirectories.
        let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 0, 0, 255]));
        img.save(shot10.join("frame_1.png")).unwrap();
        img.save(shot2.join("frame_10.png")).unwrap();
        img.save(shot2.join("frame_2.png")).unwrap();
        let collected = collect_frame_files(&sub_frames, "shot_*/frame_*.png").unwrap();
        let rels: Vec<String> = collected
            .iter()
            .map(|p| {
                p.strip_prefix(dunce::canonicalize(&sub_frames).unwrap())
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(
            rels,
            vec![
                "shot_2/frame_2.png",
                "shot_2/frame_10.png",
                "shot_10/frame_1.png",
            ]
        );

        // Symlink inside frames dir pointing outside must be rejected.
        let outside_img = sibling_secret.join("leak.png");
        img.save(&outside_img).unwrap();
        let sym_dir = video_out.join("sym_test");
        fs::create_dir_all(&sym_dir).unwrap();
        std::os::unix::fs::symlink(&outside_img, sym_dir.join("frame_0.png")).unwrap();
        let err = collect_frame_files(&sym_dir, "*.png").unwrap_err();
        assert!(
            err.to_string().contains("resolves outside"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn encode_frames_end_to_end() {
        let has_ffmpeg = std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !has_ffmpeg {
            return;
        }

        let out_dir = tempfile::tempdir().unwrap();
        let frames_dir = out_dir.path().join("frames");
        fs::create_dir_all(&frames_dir).unwrap();
        for i in 0..3u8 {
            let mut img = image::RgbaImage::from_pixel(
                64,
                64,
                image::Rgba([i.saturating_mul(80), 0, 255, 255]),
            );
            // Make the top half fully transparent so alpha is meaningful.
            for y in 0..32 {
                for x in 0..64 {
                    img.put_pixel(x, y, image::Rgba([0, 0, 0, 0]));
                }
            }
            img.save(frames_dir.join(format!("frame_{i}.png"))).unwrap();
        }

        let ctx = test_ctx(Some("sess-encode"), out_dir.path());

        // 1. WebM (VP9 alpha_mode=1): preserves alpha; verify via `video_ops extract_frame`.
        let webm_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 24,
            "format": "webm",
            "crop_to_content": false
        }))
        .unwrap();
        let webm_out = Tool::execute(webm_args, &ctx).await.unwrap();
        assert!(
            webm_out.contains("alpha: preserved (VP9 alpha_mode=1"),
            "{webm_out}"
        );
        let webm_path = webm_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        assert!(webm_path.ends_with(".webm"), "{webm_path}");
        let webm_probe = probe_video(Path::new(webm_path), 30, "test", "encode")
            .await
            .unwrap();
        assert!(
            webm_probe.has_alpha,
            "webm probe should detect alpha_mode=1"
        );
        assert!(
            webm_probe.alpha_mode,
            "webm probe should set alpha_mode=true"
        );
        assert!(
            (webm_probe.duration.unwrap() - 0.125).abs() < 0.05,
            "{:?}",
            webm_probe.duration
        );
        let ex_webm: VideoOpsArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": webm_path,
            "frame": "0"
        }))
        .unwrap();
        let ex_webm_out = Tool::execute(ex_webm, &ctx).await.unwrap();
        let webm_png = ex_webm_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .unwrap();
        let vp9_f0 = image::open(webm_png).unwrap().to_rgba8();
        assert_eq!(vp9_f0.get_pixel(32, 8)[3], 0, "webm alpha top should be 0");
        assert_eq!(
            vp9_f0.get_pixel(32, 48)[3],
            255,
            "webm alpha bottom should be 255"
        );

        // 1b. MKV (FFV1 yuva420p): natively decoded alpha without libvpx-vp9 override.
        let mkv_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 24,
            "format": "mkv",
            "crop_to_content": false
        }))
        .unwrap();
        let mkv_out = Tool::execute(mkv_args, &ctx).await.unwrap();
        assert!(
            mkv_out.contains("alpha: preserved (FFV1 yuva420p"),
            "{mkv_out}"
        );
        let mkv_path = mkv_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        assert!(mkv_path.ends_with(".mkv"), "{mkv_path}");
        let mkv_probe = probe_video(Path::new(mkv_path), 30, "test", "encode")
            .await
            .unwrap();
        assert_eq!(mkv_probe.video_codec.as_deref(), Some("ffv1"));
        assert_eq!(mkv_probe.pix_fmt.as_deref(), Some("yuva420p"));
        assert!(mkv_probe.has_alpha);
        assert!(!mkv_probe.alpha_mode);
        let ex_mkv: VideoOpsArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": mkv_path,
            "frame": "0"
        }))
        .unwrap();
        let ex_mkv_out = Tool::execute(ex_mkv, &ctx).await.unwrap();
        let mkv_png = ex_mkv_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .unwrap();
        let mkv_f0 = image::open(mkv_png).unwrap().to_rgba8();
        assert_eq!(
            mkv_f0.get_pixel(32, 8)[3],
            0,
            "mkv ffv1 alpha top should be 0"
        );
        assert_eq!(
            mkv_f0.get_pixel(32, 48)[3],
            255,
            "mkv ffv1 alpha bottom should be 255"
        );

        // 2. ProRes 4444 MOV: yuva444p10le + exact frame count + preserved alpha.
        let mov_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 24,
            "format": "mov",
            "crop_to_content": false
        }))
        .unwrap();
        let mov_out = Tool::execute(mov_args, &ctx).await.unwrap();
        let mov_path = mov_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let mov_probe = probe_video(Path::new(mov_path), 30, "test", "encode")
            .await
            .unwrap();
        assert!(
            mov_probe
                .pix_fmt
                .as_deref()
                .is_some_and(|p| p.starts_with("yuva444p")),
            "expected yuva444p* for ProRes 4444, got {:?}",
            mov_probe.pix_fmt
        );
        assert_eq!(mov_probe.frame_count, Some(3));
        let ex_mov: VideoOpsArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": mov_path,
            "frame": "0"
        }))
        .unwrap();
        let ex_mov_out = Tool::execute(ex_mov, &ctx).await.unwrap();
        let mov_png = ex_mov_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .unwrap();
        let mov_f0 = image::open(mov_png).unwrap().to_rgba8();
        assert_eq!(
            mov_f0.get_pixel(32, 8)[3],
            0,
            "prores alpha top should be 0"
        );
        assert_eq!(
            mov_f0.get_pixel(32, 48)[3],
            255,
            "prores alpha bottom should be 255"
        );

        // 3. GIF default preserves 1-bit transparency; explicit background flattens.
        let gif_alpha_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 12,
            "format": "gif",
            "crop_to_content": false
        }))
        .unwrap();
        let gif_alpha_out = Tool::execute(gif_alpha_args, &ctx).await.unwrap();
        let gif_alpha_path = gif_alpha_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let gif_f0 = image::open(gif_alpha_path).unwrap().to_rgba8();
        assert_eq!(
            gif_f0.get_pixel(32, 8)[3],
            0,
            "gif default top should be transparent"
        );
        assert_eq!(
            gif_f0.get_pixel(32, 48)[3],
            255,
            "gif default bottom should be opaque"
        );

        let gif_flat_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 12,
            "format": "gif",
            "background": "#00ff00",
            "crop_to_content": false
        }))
        .unwrap();
        let gif_flat_out = Tool::execute(gif_flat_args, &ctx).await.unwrap();
        let gif_flat_path = gif_flat_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let gif_flat_f0 = image::open(gif_flat_path).unwrap().to_rgba8();
        let p = gif_flat_f0.get_pixel(32, 8);
        assert_eq!(p[3], 255, "flattened gif should be opaque");
        assert!(
            p[1] > 200 && p[0] < 40 && p[2] < 40,
            "expected green bg, got {p:?}"
        );

        // 4. MP4 flattens onto requested background with yuv420p and exact frame count.
        let mp4_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 24,
            "format": "mp4",
            "background": "white",
            "crop_to_content": false
        }))
        .unwrap();
        let mp4_out = Tool::execute(mp4_args, &ctx).await.unwrap();
        let mp4_path = mp4_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let mp4_probe = probe_video(Path::new(mp4_path), 30, "test", "encode")
            .await
            .unwrap();
        assert_eq!(mp4_probe.frame_count, Some(3));
        assert_eq!(mp4_probe.pix_fmt.as_deref(), Some("yuv420p"));
        let ex_mp4: VideoOpsArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": mp4_path,
            "frame": "0"
        }))
        .unwrap();
        let ex_mp4_out = Tool::execute(ex_mp4, &ctx).await.unwrap();
        let mp4_png = ex_mp4_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .unwrap();
        let mp4_f0 = image::open(mp4_png).unwrap().to_rgba8();
        let wp = mp4_f0.get_pixel(32, 8);
        assert!(
            wp[0] > 240 && wp[1] > 240 && wp[2] > 240,
            "expected white bg, got {wp:?}"
        );

        // 5. Non-PNG inputs (.jpg) encode cleanly.
        let jpg_dir = out_dir.path().join("jpg_frames");
        fs::create_dir_all(&jpg_dir).unwrap();
        for i in 0..3u8 {
            let img = image::RgbImage::from_pixel(64, 64, image::Rgb([i * 80, 128, 200]));
            img.save(jpg_dir.join(format!("shot_{i}.jpg"))).unwrap();
        }
        let jpg_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": format!("{}/*.jpg", jpg_dir.display()),
            "fps": 24,
            "format": "mp4"
        }))
        .unwrap();
        let jpg_out = Tool::execute(jpg_args, &ctx).await.unwrap();
        let jpg_path = jpg_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let jpg_probe = probe_video(Path::new(jpg_path), 30, "test", "encode")
            .await
            .unwrap();
        assert_eq!(jpg_probe.frame_count, Some(3));

        // 6. Odd dimensions (63x65) at non-terminating fps=3 succeed across formats.
        let odd_dir = out_dir.path().join("odd_frames");
        fs::create_dir_all(&odd_dir).unwrap();
        for i in 0..3u8 {
            let img = image::RgbaImage::from_pixel(63, 65, image::Rgba([20, 40, i * 80, 128]));
            img.save(odd_dir.join(format!("f_{i}.png"))).unwrap();
        }
        for (fmt, exp_w, exp_h) in [
            ("mp4", 64u32, 66u32),
            ("webm", 64, 66),
            ("mkv", 64, 66),
            ("mov", 63, 65),
            ("gif", 63, 65),
        ] {
            let odd_args: VideoOpsArgs = serde_json::from_value(json!({
                "action": "encode_frames",
                "frames": odd_dir.to_string_lossy(),
                "fps": 3,
                "format": fmt
            }))
            .unwrap();
            let odd_out = Tool::execute(odd_args, &ctx).await.unwrap();
            let odd_path = odd_out
                .lines()
                .find_map(|l| l.trim().strip_prefix("video: "))
                .unwrap();
            let odd_probe = probe_video(Path::new(odd_path), 30, "test", "encode")
                .await
                .unwrap();
            assert_eq!(odd_probe.width, Some(exp_w), "format={fmt}");
            assert_eq!(odd_probe.height, Some(exp_h), "format={fmt}");
            let frames_counted = count_video_frames(Path::new(odd_path), 30, "test", "encode")
                .await
                .unwrap();
            assert_eq!(frames_counted, 3, "format={fmt}");
        }

        // 7. Audio muxing into webm.
        let wav_path = out_dir.path().join("tone.wav");
        let wav_status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-t",
                "0.5",
                wav_path.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(wav_status.success());
        let mux_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "fps": 24,
            "format": "webm",
            "audio_input": wav_path.to_string_lossy()
        }))
        .unwrap();
        let mux_out = Tool::execute(mux_args, &ctx).await.unwrap();
        let mux_path = mux_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let mux_probe = probe_video(Path::new(mux_path), 30, "test", "encode")
            .await
            .unwrap();
        assert!(mux_probe.has_audio);

        // 8. Validation errors: in_place=true and mismatched dimensions.
        let in_place_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": frames_dir.to_string_lossy(),
            "in_place": true
        }))
        .unwrap();
        assert!(Tool::execute(in_place_args, &ctx).await.is_err());

        let mismatch_dir = out_dir.path().join("mismatch");
        fs::create_dir_all(&mismatch_dir).unwrap();
        image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 255]))
            .save(mismatch_dir.join("a_1.png"))
            .unwrap();
        image::RgbaImage::from_pixel(64, 32, image::Rgba([0, 0, 0, 255]))
            .save(mismatch_dir.join("a_2.png"))
            .unwrap();
        let mismatch_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "encode_frames",
            "frames": mismatch_dir.to_string_lossy()
        }))
        .unwrap();
        let mismatch_err = Tool::execute(mismatch_args, &ctx).await.unwrap_err();
        assert!(
            mismatch_err
                .to_string()
                .contains("All frames must share the same dimensions"),
            "{mismatch_err}"
        );
    }

    #[tokio::test]
    async fn encode_frames_zero_rgb_and_auto_crop_end_to_end() {
        let has_ffmpeg = std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !has_ffmpeg {
            return;
        }

        let out_dir = tempfile::tempdir().unwrap();
        let frames_dir = out_dir.path().join("cutout_frames");
        fs::create_dir_all(&frames_dir).unwrap();

        // 96x80 frames where every transparent pixel carries a bright non-black
        // "room background" RGB [210, 120, 60, 0], and an opaque subject moves
        // across frames with union bbox x=20..50 (w=30), y=16..46 (h=30).
        let rects = [
            (20u32, 16u32, 40u32, 36u32),
            (28, 20, 50, 46),
            (24, 18, 44, 42),
        ];
        for (i, (x1, y1, x2, y2)) in rects.into_iter().enumerate() {
            let mut img = image::RgbaImage::from_pixel(96, 80, image::Rgba([210, 120, 60, 0]));
            for y in y1..y2 {
                for x in x1..x2 {
                    img.put_pixel(x, y, image::Rgba([30, 220, 80, 255]));
                }
            }
            img.save(frames_dir.join(format!("frame_{i}.png"))).unwrap();
        }

        let ctx = test_ctx(Some("sess-crop-zero"), out_dir.path());

        // Defaults: zero_transparent_rgb=true and crop_to_content=true.
        for fmt in ["webm", "mkv", "mov"] {
            let args: VideoOpsArgs = serde_json::from_value(json!({
                "action": "encode_frames",
                "frames": frames_dir.to_string_lossy(),
                "fps": 24,
                "format": fmt
            }))
            .unwrap();
            let out = Tool::execute(args, &ctx).await.unwrap();
            assert!(
                out.contains("cropped: 96x80 -> 30x30 at (20, 16)"),
                "fmt={fmt}: {out}"
            );
            assert!(out.contains("transparent_rgb: zeroed"), "fmt={fmt}: {out}");

            let vid_path = out
                .lines()
                .find_map(|l| l.trim().strip_prefix("video: "))
                .unwrap();
            let probe = probe_video(Path::new(vid_path), 30, "test", "crop_zero")
                .await
                .unwrap();
            assert_eq!(probe.width, Some(30), "fmt={fmt}");
            assert_eq!(probe.height, Some(30), "fmt={fmt}");
            assert!(probe.has_alpha, "fmt={fmt}");

            let ex_args: VideoOpsArgs = serde_json::from_value(json!({
                "action": "extract_frame",
                "video": vid_path,
                "frame": "0"
            }))
            .unwrap();
            let ex_out = Tool::execute(ex_args, &ctx).await.unwrap();
            let png_path = ex_out
                .lines()
                .find_map(|l| l.trim().strip_prefix("image: "))
                .unwrap();
            let f0 = image::open(png_path).unwrap().to_rgba8();
            assert_eq!(f0.dimensions(), (30, 30), "fmt={fmt}");

            // In frame 0, subject is at local (0..20, 0..20); bottom-right corner
            // (26, 26) is inside the union bbox but transparent in frame 0.
            let subj = f0.get_pixel(10, 10);
            assert_eq!(subj[3], 255, "fmt={fmt} subject should be opaque");
            assert!(subj[1] > 180, "fmt={fmt} subject green channel: {subj:?}");

            let bg = f0.get_pixel(26, 26);
            assert_eq!(bg[3], 0, "fmt={fmt} corner should be transparent: {bg:?}");
            assert!(
                bg[0] < 20 && bg[1] < 20 && bg[2] < 20,
                "fmt={fmt} transparent RGB must be zeroed (no [210,120,60] room leak): {bg:?}"
            );

            // Extra check for WebM: decode WITHOUT libvpx-vp9 (alpha-ignoring viewer)
            // and confirm the transparent corner RGB is still black, not the room color.
            if fmt == "webm" {
                let no_alpha_png = out_dir.path().join("webm_no_alpha.png");
                let status = std::process::Command::new("ffmpeg")
                    .args([
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        vid_path,
                        "-frames:v",
                        "1",
                        no_alpha_png.to_str().unwrap(),
                    ])
                    .status()
                    .unwrap();
                assert!(status.success());
                let flat = image::open(&no_alpha_png).unwrap().to_rgb8();
                let flat_bg = flat.get_pixel(26, 26);
                assert!(
                    flat_bg[0] < 20 && flat_bg[1] < 20 && flat_bg[2] < 20,
                    "alpha-ignoring webm decode leaked original background RGB: {flat_bg:?}"
                );
            }
        }
    }

    #[test]
    fn resolve_input_video_handles_generated_and_edited_selectors() {
        let out_dir = tempfile::tempdir().unwrap();
        let ctx = test_ctx(Some("sess-vops-resolve"), out_dir.path());

        assert!(resolve_input_video("", &ctx).is_err());

        let edited = out_dir.path().join("edited.mp4");
        fs::write(&edited, b"mp4-edited").unwrap();
        record_edited_video_path(Some("sess-vops-resolve"), edited.clone());

        // When no generated video exists yet, `last_video` falls back to `last_edited_video`.
        assert_eq!(
            resolve_input_video("last_edited_video", &ctx).unwrap(),
            edited
        );
        assert_eq!(resolve_input_video("edited_video:1", &ctx).unwrap(), edited);
        assert_eq!(resolve_input_video("last_video", &ctx).unwrap(), edited);

        // Once a generated video exists, `last_video` resolves to generated while
        // `last_edited_video` still resolves to edited (and `session_generated_video_files`
        // does not include edited intermediates).
        let gen1 = out_dir.path().join("gen1.mp4");
        fs::write(&gen1, b"mp4-gen").unwrap();
        record_generated_video(
            Some("sess-vops-resolve"),
            gen1.clone(),
            LastGeneratedVideo {
                width: Some(640),
                height: Some(360),
                fps: Some(24.0),
            },
        );
        assert_eq!(resolve_input_video("last_video", &ctx).unwrap(), gen1);
        assert_eq!(resolve_input_video("video:1", &ctx).unwrap(), gen1);
        assert_eq!(
            resolve_input_video("last_edited_video", &ctx).unwrap(),
            edited
        );
        assert_eq!(
            session_generated_video_files("sess-vops-resolve"),
            vec![gen1]
        );
    }

    #[tokio::test]
    async fn ffmpeg_video_ops_end_to_end() {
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
        let clip30 = out_dir.path().join("src_30fps.mp4");
        let clip1 = out_dir.path().join("clip1.mp4");
        let clip2 = out_dir.path().join("clip2.mp4");

        // 1.0s @ 30fps (30 frames) 160x128 with stereo audio.
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=160x128:r=30:d=1.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
                &clip30.to_string_lossy(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "failed to synthesize 30fps test clip");

        for (path, color, freq) in [(&clip1, "red", "440"), (&clip2, "blue", "550")] {
            let st = std::process::Command::new("ffmpeg")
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
            assert!(st.success(), "failed to synthesize 24fps test clip");
        }

        let ctx = test_ctx(Some("sess-vops-e2e"), out_dir.path());

        // 1. info catches non-24fps clip.
        let info_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "info",
            "video": clip30.to_string_lossy()
        }))
        .unwrap();
        let info_out = Tool::execute(info_args, &ctx).await.unwrap();
        assert!(info_out.contains("dimensions: 160x128"), "{info_out}");
        assert!(info_out.contains("fps: 30.000"), "{info_out}");
        assert!(info_out.contains("not 24fps CFR"), "{info_out}");

        // 2. retime 30fps -> 24fps CFR.
        let retime_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "retime",
            "video": clip30.to_string_lossy(),
            "fps": 24
        }))
        .unwrap();
        let retime_out = Tool::execute(retime_args, &ctx).await.unwrap();
        let retimed_path = retime_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .expect("expected video: path");
        let retimed_probe = probe_video(Path::new(retimed_path), 30, "test", "retime")
            .await
            .unwrap();
        assert!((retimed_probe.fps.unwrap() - 24.0).abs() < 0.05);
        assert_eq!(retimed_probe.frame_count, Some(24));
        assert!(retimed_probe.has_audio);

        // 3. trim accurate 0.5s.
        let trim_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "trim",
            "video": "last_edited_video",
            "start": 0.25,
            "duration": 0.5
        }))
        .unwrap();
        let trim_out = Tool::execute(trim_args, &ctx).await.unwrap();
        let trimmed_path = trim_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let trimmed_probe = probe_video(Path::new(trimmed_path), 30, "test", "trim")
            .await
            .unwrap();
        assert_eq!(trimmed_probe.frame_count, Some(12));

        // 4. resize + crop + transform + speed.
        let resize_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "resize",
            "video": clip1.to_string_lossy(),
            "width": 80
        }))
        .unwrap();
        let resize_out = Tool::execute(resize_args, &ctx).await.unwrap();
        let resized_path = resize_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let resized_probe = probe_video(Path::new(resized_path), 30, "test", "resize")
            .await
            .unwrap();
        assert_eq!(
            (resized_probe.width, resized_probe.height),
            (Some(80), Some(64))
        );

        let crop_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "crop",
            "video": clip1.to_string_lossy(),
            "x": 10,
            "y": 10,
            "width": 64,
            "height": 48
        }))
        .unwrap();
        let crop_out = Tool::execute(crop_args, &ctx).await.unwrap();
        let cropped_path = crop_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let cropped_probe = probe_video(Path::new(cropped_path), 30, "test", "crop")
            .await
            .unwrap();
        assert_eq!(
            (cropped_probe.width, cropped_probe.height),
            (Some(64), Some(48))
        );

        let xform_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "transform",
            "video": clip1.to_string_lossy(),
            "degrees": 90
        }))
        .unwrap();
        let xform_out = Tool::execute(xform_args, &ctx).await.unwrap();
        let xform_path = xform_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let xform_probe = probe_video(Path::new(xform_path), 30, "test", "transform")
            .await
            .unwrap();
        assert_eq!(
            (xform_probe.width, xform_probe.height),
            (Some(128), Some(160))
        );

        let speed_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "speed",
            "video": clip1.to_string_lossy(),
            "factor": 2.0
        }))
        .unwrap();
        let speed_out = Tool::execute(speed_args, &ctx).await.unwrap();
        let speed_path = speed_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let speed_probe = probe_video(Path::new(speed_path), 30, "test", "speed")
            .await
            .unwrap();
        assert!(speed_probe.duration.unwrap() < 0.65);

        // 5. audio extract -> strip -> replace.
        let ext_audio_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "audio",
            "video": clip1.to_string_lossy(),
            "audio_mode": "extract",
            "audio_format": "wav"
        }))
        .unwrap();
        let ext_audio_out = Tool::execute(ext_audio_args, &ctx).await.unwrap();
        assert!(ext_audio_out.contains("audio: "), "{ext_audio_out}");
        assert!(ext_audio_out.contains("handle: a#"), "{ext_audio_out}");
        assert!(last_edited_audio_file("sess-vops-e2e").is_some());

        let strip_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "audio",
            "video": clip1.to_string_lossy(),
            "audio_mode": "strip"
        }))
        .unwrap();
        let strip_out = Tool::execute(strip_args, &ctx).await.unwrap();
        let stripped_path = strip_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let stripped_probe = probe_video(Path::new(stripped_path), 30, "test", "strip")
            .await
            .unwrap();
        assert!(!stripped_probe.has_audio);

        let replace_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "audio",
            "video": stripped_path,
            "audio_mode": "replace",
            "audio_input": "last_audio"
        }))
        .unwrap();
        let replace_out = Tool::execute(replace_args, &ctx).await.unwrap();
        let replaced_path = replace_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let replaced_probe = probe_video(Path::new(replaced_path), 30, "test", "replace")
            .await
            .unwrap();
        assert!(replaced_probe.has_audio);

        // 6. extract_frame + stitch (register clip1 & clip2 as session generated clips;
        //    edited clips above must NOT pollute auto-stitch!).
        for path in [&clip1, &clip2] {
            record_generated_video(
                Some("sess-vops-e2e"),
                path.clone(),
                LastGeneratedVideo {
                    width: Some(160),
                    height: Some(128),
                    fps: Some(24.0),
                },
            );
        }

        let ex_last_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "extract_frame",
            "video": "last_video",
            "frame": "last"
        }))
        .unwrap();
        let ex_out = Tool::execute(ex_last_args, &ctx).await.unwrap();
        let png_line = ex_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("image: "))
            .unwrap();
        let px = image::open(png_line).unwrap().to_rgb8();
        assert_eq!(px.dimensions(), (160, 128));
        assert!(px.get_pixel(80, 64)[2] > 200);

        let stitch_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "stitch"
        }))
        .unwrap();
        let stitch_out = Tool::execute(stitch_args, &ctx).await.unwrap();
        assert!(stitch_out.contains("Stitched 2 video(s)"), "{stitch_out}");
        let stitched_path = stitch_out
            .lines()
            .find_map(|l| l.trim().strip_prefix("video: "))
            .unwrap();
        let stitched_probe = probe_video(Path::new(stitched_path), 30, "test", "stitch")
            .await
            .unwrap();
        assert_eq!(stitched_probe.frame_count, Some(47));
        assert!(stitched_probe.has_audio);

        // 7. in_place atomic swap on a copy inside video_output_dir.
        let copy_clip = out_dir.path().join("inplace_target.mp4");
        fs::copy(&clip30, &copy_clip).unwrap();
        let inplace_args: VideoOpsArgs = serde_json::from_value(json!({
            "action": "retime",
            "video": copy_clip.to_string_lossy(),
            "fps": 24,
            "in_place": true
        }))
        .unwrap();
        Tool::execute(inplace_args, &ctx).await.unwrap();
        let ip_probe = probe_video(&copy_clip, 30, "test", "in_place")
            .await
            .unwrap();
        assert!((ip_probe.fps.unwrap() - 24.0).abs() < 0.05);
        assert_eq!(ip_probe.frame_count, Some(24));
    }

    #[test]
    fn resolve_video_handles_v_hash_and_session_attached_outside_read_roots() {
        let ws_dir = tempfile::tempdir().unwrap();
        let target_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        fs::create_dir_all(&target_dir).unwrap();
        // Put `outside_dir` under `target/` rather than `/tmp` because `temp_dir`
        // is always allowed by `resolve_local_or_server_media`.
        let outside_dir = tempfile::tempdir_in(&target_dir).unwrap();
        let ext_vid = outside_dir.path().join("external_drop.mp4");
        fs::write(&ext_vid, b"mp4-outside").unwrap();

        let sid = format!("sess-vops-outside-{}", std::process::id());
        let ctx = test_ctx(Some(&sid), ws_dir.path());

        // Before attaching, an outside path is rejected (outside workspace & read_roots).
        assert!(resolve_input_video(&ext_vid.to_string_lossy(), &ctx).is_err());

        // Attaching registers `v#1` and grants session-scoped read access to that exact file.
        let attached = crate::video_registry::attach_video(
            &sid,
            &ext_vid,
            crate::video_registry::VideoMetadata::default(),
        )
        .unwrap();
        assert_eq!(attached.id, 1);
        let canon = dunce::canonicalize(&ext_vid).unwrap();
        assert_eq!(resolve_input_video("v#1", &ctx).unwrap(), canon);
        assert_eq!(
            resolve_input_video("last_attached_video", &ctx).unwrap(),
            canon
        );
        assert_eq!(resolve_input_video("last_video", &ctx).unwrap(), canon);
        assert_eq!(
            resolve_input_video(&ext_vid.to_string_lossy(), &ctx).unwrap(),
            canon
        );

        // An unattached sibling in the same outside directory remains blocked.
        let other = outside_dir.path().join("unattached.mp4");
        fs::write(&other, b"mp4-blocked").unwrap();
        assert!(resolve_input_video(&other.to_string_lossy(), &ctx).is_err());
    }
}
