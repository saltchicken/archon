//! Async video contact-sheet (frame grid) generation and disk caching for inline
//! TUI video previews.
//!
//! Uses `ffprobe` for lightweight stream metadata and `ffmpeg` with fast `-ss`
//! input seeking + `tile` filter to render an evenly-spaced grid of frames into
//! a single PNG cached under `$XDG_CACHE_HOME/archon/video-previews/`. That
//! single PNG then plugs directly into [`super::images::InlineImageCache`] so
//! Kitty, Sixel, iTerm2, and halfblock rendering, scroll clipping, resize
//! re-encoding, and modal occlusion all work identically to regular images.

use crate::config::VideoPreviewSettings;
use serde::Deserialize;
use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
    process::Stdio,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::process::Command;

use super::images::FileSig;

/// Maximum contact-sheet pixel width regardless of configured tile width/columns.
const MAX_SHEET_WIDTH: u32 = 1920;
/// Maximum contact-sheet pixel height regardless of configured rows/aspect ratio.
const MAX_SHEET_HEIGHT: u32 = 1440;
/// Dark gutter (in pixels) separating tiles in the contact sheet.
const TILE_GAP_PX: u32 = 4;
/// Outer margin (in pixels) framing the contact sheet.
const TILE_MARGIN_PX: u32 = 4;
/// Background / gutter fill color matching the dark TUI chrome.
const TILE_BG_COLOR: &str = "0x18181b";

/// Maximum cached contact-sheet PNGs retained on disk before pruning.
const MAX_DISK_CACHE_FILES: usize = 128;
/// Target count retained after pruning oldest disk cache entries.
const PRUNE_KEEP_FILES: usize = 96;

/// Cache key schema version; bump whenever tile rendering layout changes.
const CACHE_SCHEMA_VERSION: &[u8] = b"archon-video-preview-v1";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Error returned when generating a video contact-sheet preview.
#[derive(Debug, Clone)]
pub(super) enum VideoPreviewError {
    /// `ffprobe` or `ffmpeg` is not installed on `PATH`; callers can disable
    /// further video preview attempts for the remainder of the session.
    ToolsUnavailable(String),
    /// Per-file probe, extraction, timeout, or I/O failure.
    Failed(String),
}

impl std::fmt::Display for VideoPreviewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ToolsUnavailable(msg) | Self::Failed(msg) => f.write_str(msg),
        }
    }
}

/// Video metadata probed from `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct VideoProbe {
    pub width: u32,
    pub height: u32,
    pub duration_secs: Option<f64>,
    pub nb_frames: Option<u64>,
}

/// Default on-disk cache directory for generated video contact sheets.
pub(super) fn default_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("archon")
        .join("video-previews")
}

/// Compute a deterministic cache PNG path for `video_path` + its file signature
/// + the effective grid/tile settings.
pub(super) fn cache_path_for(
    cache_dir: &Path,
    video_path: &Path,
    file_sig: FileSig,
    settings: &VideoPreviewSettings,
) -> PathBuf {
    let (cols, rows) = settings.effective_grid();
    let tile_w = settings.effective_tile_max_width();

    let (mtime_secs, mtime_nanos) = file_sig
        .0
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or((0u64, 0u32), |d| (d.as_secs(), d.subsec_nanos()));
    let file_len = file_sig.1;

    let mut payload = Vec::with_capacity(256);
    payload.extend_from_slice(CACHE_SCHEMA_VERSION);
    payload.push(0);
    payload.extend_from_slice(video_path.as_os_str().as_encoded_bytes());
    payload.push(0);
    payload.extend_from_slice(&mtime_secs.to_le_bytes());
    payload.extend_from_slice(&mtime_nanos.to_le_bytes());
    payload.extend_from_slice(&file_len.to_le_bytes());
    payload.extend_from_slice(&cols.to_le_bytes());
    payload.extend_from_slice(&rows.to_le_bytes());
    payload.extend_from_slice(&tile_w.to_le_bytes());

    let h1 = fnv1a_64(&payload, 0xcbf2_9ce4_8422_2325);
    let h2 = fnv1a_64(&payload, 0x8422_2325_cbf2_9ce4);
    cache_dir.join(format!("{h1:016x}{h2:016x}.png"))
}

fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = seed;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Generate (or reuse if already present on disk) a contact-sheet PNG for
/// `video_path` at `cache_path`.
pub(super) async fn generate_contact_sheet(
    video_path: &Path,
    cache_path: &Path,
    settings: &VideoPreviewSettings,
) -> Result<PathBuf, VideoPreviewError> {
    if std::fs::metadata(cache_path).is_ok_and(|m| m.is_file() && m.len() > 0) {
        return Ok(cache_path.to_path_buf());
    }

    let timeout = Duration::from_secs(settings.effective_timeout_secs());
    tokio::time::timeout(
        timeout,
        generate_contact_sheet_inner(video_path, cache_path, settings),
    )
    .await
    .map_err(|_| {
        VideoPreviewError::Failed(format!(
            "Timed out after {}s generating video preview for '{}'",
            settings.effective_timeout_secs(),
            video_path.display()
        ))
    })?
}

async fn generate_contact_sheet_inner(
    video_path: &Path,
    cache_path: &Path,
    settings: &VideoPreviewSettings,
) -> Result<PathBuf, VideoPreviewError> {
    let probe = probe_video(video_path).await?;

    let (cfg_cols, cfg_rows) = settings.effective_grid();
    let (cols, rows, frame_count) =
        compute_grid_layout(cfg_cols, cfg_rows, probe.nb_frames, probe.duration_secs);
    let timestamps = compute_sample_timestamps(probe.duration_secs, frame_count);
    let (tile_w, tile_h) = compute_tile_dimensions(
        probe.width,
        probe.height,
        cols,
        rows,
        settings.effective_tile_max_width(),
    );

    let Some(cache_dir) = cache_path.parent() else {
        return Err(VideoPreviewError::Failed(
            "Invalid video preview cache path".into(),
        ));
    };
    tokio::fs::create_dir_all(cache_dir).await.map_err(|e| {
        VideoPreviewError::Failed(format!(
            "Cannot create video preview cache dir '{}': {e}",
            cache_dir.display()
        ))
    })?;

    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = cache_dir.join(format!(".tmp-{}-{seq}.png", std::process::id()));

    let args = build_ffmpeg_contact_sheet_args(
        video_path,
        &tmp_path,
        &timestamps,
        cols,
        rows,
        tile_w,
        tile_h,
    );
    let primary_ok = match run_command("ffmpeg", &args).await {
        Ok(_) => is_nonempty_file(&tmp_path),
        Err(VideoPreviewError::ToolsUnavailable(msg)) => {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(VideoPreviewError::ToolsUnavailable(msg));
        }
        Err(_) => false,
    };

    if !primary_ok {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        // Fallback: single frame from start of stream so quirky containers or
        // inaccurate duration metadata still produce a clean preview.
        let (fb_w, fb_h) = compute_tile_dimensions(
            probe.width,
            probe.height,
            1,
            1,
            settings.effective_tile_max_width().saturating_mul(2),
        );
        let fallback_args =
            build_ffmpeg_contact_sheet_args(video_path, &tmp_path, &[0.0], 1, 1, fb_w, fb_h);
        if let Err(err) = run_command("ffmpeg", &fallback_args).await {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(err);
        }
        if !is_nonempty_file(&tmp_path) {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(VideoPreviewError::Failed(format!(
                "ffmpeg produced an empty preview for '{}'",
                video_path.display()
            )));
        }
    }

    tokio::fs::rename(&tmp_path, cache_path)
        .await
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            VideoPreviewError::Failed(format!(
                "Failed to finalize cached preview '{}': {e}",
                cache_path.display()
            ))
        })?;

    let prune_dir = cache_dir.to_path_buf();
    let _ = tokio::task::spawn_blocking(move || {
        prune_cache_dir(&prune_dir, MAX_DISK_CACHE_FILES, PRUNE_KEEP_FILES);
    })
    .await;

    Ok(cache_path.to_path_buf())
}

fn is_nonempty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

async fn run_command(program: &str, args: &[String]) -> Result<Vec<u8>, VideoPreviewError> {
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                VideoPreviewError::ToolsUnavailable(format!(
                    "`{program}` not found on PATH; disabling inline video previews"
                ))
            } else {
                VideoPreviewError::Failed(format!("Failed to spawn `{program}`: {e}"))
            }
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(VideoPreviewError::Failed(if detail.is_empty() {
            format!("`{program}` exited with status {}", output.status)
        } else {
            format!("`{program}` failed: {detail}")
        }));
    }
    Ok(output.stdout)
}

async fn probe_video(video_path: &Path) -> Result<VideoProbe, VideoPreviewError> {
    let args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-select_streams".to_string(),
        "v:0".to_string(),
        "-show_entries".to_string(),
        "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,duration,sample_aspect_ratio"
            .to_string(),
        "-show_entries".to_string(),
        "format=duration".to_string(),
        "-of".to_string(),
        "json".to_string(),
        video_path.to_string_lossy().into_owned(),
    ];
    let stdout = run_command("ffprobe", &args).await?;
    parse_ffprobe_json(&stdout)
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    width: Option<u32>,
    height: Option<u32>,
    nb_frames: Option<String>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
    sample_aspect_ratio: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

fn parse_positive_f64(raw: Option<&str>) -> Option<f64> {
    let v = raw?.trim().parse::<f64>().ok()?;
    (v.is_finite() && v > 0.0).then_some(v)
}

fn parse_ratio(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("N/A") {
        return None;
    }
    if let Some((num, den)) = s.split_once('/').or_else(|| s.split_once(':')) {
        let n = num.trim().parse::<f64>().ok()?;
        let d = den.trim().parse::<f64>().ok()?;
        if n.is_finite() && d.is_finite() && n > 0.0 && d > 0.0 {
            return Some(n / d);
        }
        return None;
    }
    parse_positive_f64(Some(s))
}

/// Parse `ffprobe -of json` output into a [`VideoProbe`]. Pure & unit-testable.
pub(super) fn parse_ffprobe_json(bytes: &[u8]) -> Result<VideoProbe, VideoPreviewError> {
    let parsed: FfprobeOutput = serde_json::from_slice(bytes)
        .map_err(|e| VideoPreviewError::Failed(format!("Invalid ffprobe JSON: {e}")))?;
    let Some(stream) = parsed.streams.into_iter().next() else {
        return Err(VideoPreviewError::Failed(
            "No video stream found in file".into(),
        ));
    };
    let raw_w = stream.width.filter(|&w| w > 0).ok_or_else(|| {
        VideoPreviewError::Failed("Video stream reported zero or missing width".into())
    })?;
    let raw_h = stream.height.filter(|&h| h > 0).ok_or_else(|| {
        VideoPreviewError::Failed("Video stream reported zero or missing height".into())
    })?;

    // Adjust display width when pixels are non-square (e.g. anamorphic 4:3 SAR).
    let display_w = match parse_ratio(stream.sample_aspect_ratio.as_deref()) {
        Some(sar) if (sar - 1.0).abs() > 0.01 => ((f64::from(raw_w) * sar).round() as u32).max(1),
        _ => raw_w,
    };

    let nb_frames = stream
        .nb_frames
        .as_deref()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0);
    let fps = parse_ratio(stream.avg_frame_rate.as_deref())
        .or_else(|| parse_ratio(stream.r_frame_rate.as_deref()));

    let duration_secs = parsed
        .format
        .as_ref()
        .and_then(|f| parse_positive_f64(f.duration.as_deref()))
        .or_else(|| parse_positive_f64(stream.duration.as_deref()))
        .or_else(|| match (nb_frames, fps) {
            (Some(frames), Some(rate)) if rate > 0.0 => Some(frames as f64 / rate),
            _ => None,
        });

    Ok(VideoProbe {
        width: display_w,
        height: raw_h,
        duration_secs,
        nb_frames,
    })
}

/// Determine actual `(cols, rows, frame_count)` given configured grid bounds
/// and the probed video's frame count / duration.
pub(super) fn compute_grid_layout(
    configured_cols: u32,
    configured_rows: u32,
    nb_frames: Option<u64>,
    duration_secs: Option<f64>,
) -> (u32, u32, u32) {
    let cols = configured_cols.max(1);
    let rows = configured_rows.max(1);
    if duration_secs.is_none_or(|d| !d.is_finite() || d <= 0.05) {
        return (1, 1, 1);
    }

    let target = cols.saturating_mul(rows).max(1);
    let frame_count = match nb_frames {
        Some(n) if n > 0 && n < u64::from(target) => (n as u32).max(1),
        _ => target,
    };
    let actual_cols = cols.min(frame_count).max(1);
    let actual_rows = frame_count.div_ceil(actual_cols).max(1);
    (actual_cols, actual_rows, frame_count)
}

/// Compute `frame_count` evenly-spaced timestamps (in seconds) across the video.
///
/// Samples from `2%` through `96%` of the duration so opening/closing frames are
/// represented while avoiding pure-black fade-ins and past-EOF seek misses.
pub(super) fn compute_sample_timestamps(duration_secs: Option<f64>, frame_count: u32) -> Vec<f64> {
    let n = frame_count.max(1);
    let Some(dur) = duration_secs.filter(|d| d.is_finite() && *d > 0.0) else {
        return vec![0.0];
    };
    if n == 1 {
        let t = if dur > 0.2 { dur * 0.5 } else { 0.0 };
        return vec![t];
    }

    let start = if dur > 0.2 { dur * 0.02 } else { 0.0 };
    let end = if dur > 0.2 {
        dur * 0.96
    } else {
        (dur - 0.01).max(0.0)
    };
    let span = (end - start).max(0.0);
    let denom = f64::from(n - 1);
    (0..n)
        .map(|i| start + span * (f64::from(i) / denom))
        .collect()
}

/// Compute uniform even-numbered `(tile_w, tile_h)` preserving source aspect
/// ratio while respecting both `tile_max_width` and the overall contact-sheet
/// pixel cap (`MAX_SHEET_WIDTH × MAX_SHEET_HEIGHT`).
pub(super) fn compute_tile_dimensions(
    src_w: u32,
    src_h: u32,
    cols: u32,
    rows: u32,
    tile_max_width: u32,
) -> (u32, u32) {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let src_w = src_w.max(1);
    let src_h = src_h.max(1);

    let max_tile_w_from_sheet = MAX_SHEET_WIDTH
        .saturating_sub(2 * TILE_MARGIN_PX)
        .saturating_sub(cols.saturating_sub(1).saturating_mul(TILE_GAP_PX))
        / cols;
    let max_tile_h_from_sheet = MAX_SHEET_HEIGHT
        .saturating_sub(2 * TILE_MARGIN_PX)
        .saturating_sub(rows.saturating_sub(1).saturating_mul(TILE_GAP_PX))
        / rows;

    let cap_w = tile_max_width.min(max_tile_w_from_sheet).max(16);
    let cap_h = max_tile_h_from_sheet.max(16);

    // Fit source into (cap_w, cap_h) without upscaling tiny videos unnecessarily.
    let scale = (f64::from(cap_w) / f64::from(src_w))
        .min(f64::from(cap_h) / f64::from(src_h))
        .min(1.0);
    let raw_w = ((f64::from(src_w) * scale).round() as u32).max(16);
    let raw_h = ((f64::from(src_h) * scale).round() as u32).max(16);

    // Round to even dimensions for clean scaling & padding.
    let tile_w = (raw_w & !1).max(16);
    let tile_h = (raw_h & !1).max(16);
    (tile_w, tile_h)
}

/// Build the `ffmpeg` CLI argument vector that extracts `timestamps` via fast
/// `-ss` input seeking and composites them into a `cols × rows` contact sheet.
pub(super) fn build_ffmpeg_contact_sheet_args(
    video_path: &Path,
    out_path: &Path,
    timestamps: &[f64],
    cols: u32,
    rows: u32,
    tile_w: u32,
    tile_h: u32,
) -> Vec<String> {
    let mut args = vec![
        "-nostdin".to_string(),
        "-y".to_string(),
        "-v".to_string(),
        "error".to_string(),
    ];

    let video_str = video_path.to_string_lossy().into_owned();
    let effective_ts: &[f64] = if timestamps.is_empty() {
        &[0.0]
    } else {
        timestamps
    };

    for &ts in effective_ts {
        args.push("-ss".to_string());
        args.push(format!("{:.3}", ts.max(0.0)));
        args.push("-an".to_string());
        args.push("-sn".to_string());
        args.push("-dn".to_string());
        args.push("-i".to_string());
        args.push(video_str.clone());
    }

    let n = effective_ts.len();
    let mut filter = String::new();
    if n == 1 {
        let _ = write!(
            filter,
            "[0:v]trim=end_frame=1,setpts=PTS-STARTPTS,scale=iw*sar:ih,\
             scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,\
             pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color={TILE_BG_COLOR},setsar=1[out]"
        );
    } else {
        for i in 0..n {
            let _ = write!(
                filter,
                "[{i}:v]trim=end_frame=1,setpts=PTS-STARTPTS,scale=iw*sar:ih,\
                 scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,\
                 pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color={TILE_BG_COLOR},setsar=1[v{i}];"
            );
        }
        for i in 0..n {
            let _ = write!(filter, "[v{i}]");
        }
        let _ = write!(
            filter,
            "concat=n={n}:v=1:a=0,tile={cols}x{rows}:padding={TILE_GAP_PX}:margin={TILE_MARGIN_PX}:color={TILE_BG_COLOR}[out]"
        );
    }

    args.extend([
        "-filter_complex".to_string(),
        filter,
        "-map".to_string(),
        "[out]".to_string(),
        "-frames:v".to_string(),
        "1".to_string(),
        "-f".to_string(),
        "image2".to_string(),
        "-vcodec".to_string(),
        "png".to_string(),
        out_path.to_string_lossy().into_owned(),
    ]);
    args
}

/// Prune oldest `.png` files in `cache_dir` when total cached files exceed
/// `max_files`, retaining the `keep_files` most recently modified entries.
pub(super) fn prune_cache_dir(cache_dir: &Path, max_files: usize, keep_files: usize) {
    let Ok(read_dir) = std::fs::read_dir(cache_dir) else {
        return;
    };
    let mut entries: Vec<(SystemTime, PathBuf)> = read_dir
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("png") {
                return None;
            }
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.'))
            {
                return None;
            }
            let meta = entry.metadata().ok()?;
            if !meta.is_file() {
                return None;
            }
            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
            Some((modified, path))
        })
        .collect();

    if entries.len() <= max_files {
        return;
    }

    entries.sort_by_key(|(mtime, _)| *mtime);
    let to_remove = entries.len().saturating_sub(keep_files);
    for (_, path) in entries.into_iter().take(to_remove) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn parse_ffprobe_json_extracts_dimensions_duration_and_sar() {
        let json = br#"{
            "streams": [{
                "width": 1344,
                "height": 768,
                "nb_frames": "73",
                "r_frame_rate": "24/1",
                "avg_frame_rate": "24/1",
                "duration": "3.041667",
                "sample_aspect_ratio": "1:1"
            }],
            "format": { "duration": "3.050000" }
        }"#;
        let probe = parse_ffprobe_json(json).unwrap();
        assert_eq!(probe.width, 1344);
        assert_eq!(probe.height, 768);
        assert_eq!(probe.nb_frames, Some(73));
        assert!((probe.duration_secs.unwrap() - 3.05).abs() < 1e-6);

        // Non-square SAR scales display width.
        let anamorphic = br#"{
            "streams": [{
                "width": 720,
                "height": 480,
                "nb_frames": "120",
                "avg_frame_rate": "30/1",
                "sample_aspect_ratio": "4:3"
            }],
            "format": {}
        }"#;
        let probe2 = parse_ffprobe_json(anamorphic).unwrap();
        assert_eq!(probe2.width, 960);
        assert_eq!(probe2.height, 480);
        // Falls back to nb_frames / avg_frame_rate when format/stream duration absent.
        assert!((probe2.duration_secs.unwrap() - 4.0).abs() < 1e-6);
    }

    #[test]
    fn parse_ffprobe_json_rejects_missing_video_stream() {
        assert!(parse_ffprobe_json(br#"{"streams": []}"#).is_err());
        assert!(parse_ffprobe_json(br#"{"streams": [{"width": 0, "height": 480}]}"#).is_err());
    }

    #[test]
    fn grid_layout_and_timestamps_handle_normal_and_short_videos() {
        // Default 3x2 grid on a normal 3s clip.
        assert_eq!(compute_grid_layout(3, 2, Some(73), Some(3.04)), (3, 2, 6));
        let ts = compute_sample_timestamps(Some(10.0), 6);
        assert_eq!(ts.len(), 6);
        assert!((ts[0] - 0.2).abs() < 1e-6);
        assert!((ts[5] - 9.6).abs() < 1e-6);
        for pair in ts.windows(2) {
            assert!(pair[1] > pair[0], "timestamps must be strictly increasing");
        }

        // Video with only 4 frames shrinks 3x2 -> 3x2 grid with 4 frames (or 3x2 layout, 4 frames).
        assert_eq!(compute_grid_layout(3, 2, Some(4), Some(0.5)), (3, 2, 4));
        // Video with only 2 frames shrinks to 2x1.
        assert_eq!(compute_grid_layout(3, 2, Some(2), Some(0.2)), (2, 1, 2));
        // Missing/tiny duration collapses to 1x1.
        assert_eq!(compute_grid_layout(3, 2, None, None), (1, 1, 1));
        assert_eq!(compute_grid_layout(3, 2, Some(1), Some(0.01)), (1, 1, 1));
    }

    #[test]
    fn tile_dimensions_preserve_aspect_and_respect_caps() {
        // Landscape 16:9 (1344x768) in 3x2 at max tile width 360.
        let (tw, th) = compute_tile_dimensions(1344, 768, 3, 2, 360);
        assert_eq!(tw, 360);
        assert!((th as i32 - 206).abs() <= 2, "got {tw}x{th}");
        assert_eq!(tw % 2, 0);
        assert_eq!(th % 2, 0);

        // Portrait 9:16 (768x1344) in 3x2 keeps height under MAX_SHEET_HEIGHT.
        let (pw, ph) = compute_tile_dimensions(768, 1344, 3, 2, 360);
        assert!(pw * 3 + 2 * TILE_GAP_PX + 2 * TILE_MARGIN_PX <= MAX_SHEET_WIDTH);
        assert!(ph * 2 + TILE_GAP_PX + 2 * TILE_MARGIN_PX <= MAX_SHEET_HEIGHT);
        assert!(ph > pw, "portrait aspect must be preserved: {pw}x{ph}");

        // Huge tile_max_width is capped by MAX_SHEET_WIDTH across 4 columns.
        let (cw, ch) = compute_tile_dimensions(1920, 1080, 4, 4, 1024);
        assert!(cw * 4 + 3 * TILE_GAP_PX + 2 * TILE_MARGIN_PX <= MAX_SHEET_WIDTH);
        assert!(ch * 4 + 3 * TILE_GAP_PX + 2 * TILE_MARGIN_PX <= MAX_SHEET_HEIGHT);
    }

    #[test]
    fn ffmpeg_args_use_fast_input_seeking_and_tile_filter() {
        let args = build_ffmpeg_contact_sheet_args(
            Path::new("/tmp/clip.mp4"),
            Path::new("/tmp/out.png"),
            &[0.2, 2.0, 4.0, 6.0, 8.0, 9.6],
            3,
            2,
            360,
            206,
        );
        let ss_count = args.iter().filter(|a| a.as_str() == "-ss").count();
        assert_eq!(ss_count, 6);
        let filter_idx = args
            .iter()
            .position(|a| a == "-filter_complex")
            .expect("filter_complex flag");
        let filter = &args[filter_idx + 1];
        assert!(filter.contains("concat=n=6:v=1:a=0"), "{filter}");
        assert!(filter.contains("tile=3x2:padding=4:margin=4"), "{filter}");
        assert!(filter.contains("trim=end_frame=1"), "{filter}");
    }

    #[test]
    fn cache_path_changes_when_signature_or_settings_change() {
        let dir = Path::new("/tmp/vp-cache");
        let vid = Path::new("/tmp/clip.mp4");
        let sig1 = (Some(UNIX_EPOCH + Duration::from_secs(100)), 12345);
        let sig2 = (Some(UNIX_EPOCH + Duration::from_secs(101)), 12345);
        let s1 = VideoPreviewSettings::default();
        let s2 = VideoPreviewSettings {
            cols: 4,
            ..Default::default()
        };

        let p1 = cache_path_for(dir, vid, sig1, &s1);
        let p1_repeat = cache_path_for(dir, vid, sig1, &s1);
        let p2 = cache_path_for(dir, vid, sig2, &s1);
        let p3 = cache_path_for(dir, vid, sig1, &s2);

        assert_eq!(p1, p1_repeat);
        assert_ne!(p1, p2);
        assert_ne!(p1, p3);
        assert_eq!(p1.extension().and_then(|e| e.to_str()), Some("png"));
    }

    #[test]
    fn prune_cache_dir_removes_oldest_pngs_above_limit() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..6u64 {
            let p = dir.path().join(format!("item_{i:02}.png"));
            std::fs::write(&p, b"png").unwrap();
            // Sleep tiny bit or set distinct mtime via filetime? We only assert count.
            std::thread::sleep(Duration::from_millis(5));
        }
        // Hidden temp files are ignored.
        let tmp = dir.path().join(".tmp-1-1.png");
        std::fs::write(&tmp, b"tmp").unwrap();

        prune_cache_dir(dir.path(), 4, 2);

        let remaining: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(remaining.contains(&".tmp-1-1.png".to_string()));
        let png_count = remaining
            .iter()
            .filter(|n| !n.starts_with('.') && n.ends_with(".png"))
            .count();
        assert_eq!(png_count, 2, "remaining: {remaining:?}");
    }

    #[tokio::test]
    async fn generate_contact_sheet_e2e_when_ffmpeg_installed() {
        // Skip gracefully on environments without ffmpeg/ffprobe installed.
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

        let dir = tempfile::tempdir().unwrap();
        let video_path = dir.path().join("sample.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2:size=320x180:rate=24",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                video_path.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        if !status.success() {
            return;
        }

        let cache_dir = dir.path().join("cache");
        let settings = VideoPreviewSettings::default(); // 3x2
        let meta = std::fs::metadata(&video_path).unwrap();
        let sig = (meta.modified().ok(), meta.len());
        let cache_path = cache_path_for(&cache_dir, &video_path, sig, &settings);

        let out = generate_contact_sheet(&video_path, &cache_path, &settings)
            .await
            .expect("contact sheet generation should succeed");
        assert_eq!(out, cache_path);
        let (w, h) = image::image_dimensions(&out).unwrap();
        // 3 tiles * 320px + 2 * 4px gap + 2 * 4px margin = 976px wide
        // 2 tiles * 180px + 1 * 4px gap + 2 * 4px margin = 372px tall
        assert_eq!(w, 3 * 320 + 2 * TILE_GAP_PX + 2 * TILE_MARGIN_PX);
        assert_eq!(h, 2 * 180 + TILE_GAP_PX + 2 * TILE_MARGIN_PX);
    }
}
