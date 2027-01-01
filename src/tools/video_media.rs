//! Shared local `ffmpeg` / `ffprobe` media helpers used by [`super::video_ops`]
//! and read-only metadata probing in [`super::video_gen`].

use super::{
    ToolContext,
    comfyui::{resolve_audio_output_dir, resolve_video_output_dir},
};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::process::Command;

pub(in crate::tools) const DEFAULT_FFMPEG_TIMEOUT_SECS: u64 = 180;

/// Video & audio stream metadata probed from a local file via `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VideoProbeInfo {
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Effective frame rate (`avg_frame_rate` preferred, falling back to `r_frame_rate`).
    pub fps: Option<f64>,
    pub avg_fps: Option<f64>,
    pub r_fps: Option<f64>,
    pub frame_count: Option<u64>,
    pub duration: Option<f64>,
    pub video_codec: Option<String>,
    pub pix_fmt: Option<String>,
    /// True when the video stream carries an alpha channel — either via an
    /// alpha pixel format (`yuva*`, `rgba*`, etc.) or Matroska/WebM
    /// `tags.alpha_mode = "1"` (VP8/VP9 side-data alpha).
    pub has_alpha: bool,
    /// True when Matroska/WebM stream tags set `alpha_mode = "1"` (VP8/VP9
    /// side-data alpha that FFmpeg's default native decoder ignores unless
    /// `-c:v libvpx-vp9` / `libvpx` is forced before `-i`).
    pub alpha_mode: bool,
    pub bit_rate: Option<u64>,
    pub format_name: Option<String>,
    pub file_size: Option<u64>,
    pub has_audio: bool,
    pub audio_codec: Option<String>,
    pub audio_sample_rate: Option<u32>,
    pub audio_channels: Option<u32>,
}

impl VideoProbeInfo {
    /// Returns the explicit FFmpeg input decoder needed to preserve alpha when
    /// decoding this stream (e.g. `libvpx-vp9` for VP9 streams with Matroska
    /// `alpha_mode=1`, whose alpha side-data FFmpeg's native `vp9` decoder drops).
    pub fn input_video_decoder(&self) -> Option<&'static str> {
        if !self.alpha_mode {
            return None;
        }
        match self.video_codec.as_deref() {
            Some("vp9") => Some("libvpx-vp9"),
            Some("vp8") => Some("libvpx"),
            _ => None,
        }
    }

    /// Returns `true` when both `avg_frame_rate` and `r_frame_rate` are known
    /// and diverge meaningfully, indicating variable frame rate (VFR) media.
    pub fn is_vfr(&self) -> bool {
        let (Some(avg), Some(r)) = (self.avg_fps, self.r_fps) else {
            return false;
        };
        let diff = (avg - r).abs();
        let max_rate = avg.max(r);
        diff > 0.5 && (max_rate > 0.0 && diff / max_rate > 0.02)
    }

    pub fn to_registry_metadata(&self) -> crate::video_registry::VideoMetadata {
        crate::video_registry::VideoMetadata {
            width: self.width,
            height: self.height,
            fps: self.fps,
            duration: self.duration,
            frame_count: self.frame_count,
            has_audio: Some(self.has_audio),
            is_vfr: self.is_vfr(),
        }
    }

    pub fn to_audio_registry_metadata(&self) -> crate::audio_registry::AudioMetadata {
        crate::audio_registry::AudioMetadata {
            duration: self.duration,
            sample_rate: self.audio_sample_rate,
            channels: self.audio_channels,
            codec: self.audio_codec.clone(),
            bit_rate: self.bit_rate,
        }
    }
}

/// Returns `true` if an FFmpeg `pix_fmt` name carries an alpha channel.
pub(crate) fn pix_fmt_has_alpha(pix_fmt: &str) -> bool {
    let p = pix_fmt.trim().to_ascii_lowercase();
    p.starts_with("yuva")
        || p.starts_with("rgba")
        || p.starts_with("bgra")
        || p.starts_with("argb")
        || p.starts_with("abgr")
        || p.starts_with("gbrap")
        || p.starts_with("ya8")
        || p.starts_with("ya16")
        || p.starts_with("ayuv")
        || p == "pal8"
}

pub(in crate::tools) fn parse_ffprobe_rate(raw: &str) -> Option<f64> {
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
    s.parse::<f64>().ok().filter(|&v| v.is_finite() && v > 0.0)
}

pub(in crate::tools) fn parse_ffprobe_json(raw: &str) -> Result<VideoProbeInfo> {
    let parsed: Value =
        serde_json::from_str(raw).with_context(|| "Failed to parse JSON output from ffprobe")?;
    let streams = parsed
        .get("streams")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let video_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"));
    let audio_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"));
    let has_audio = audio_stream.is_some();

    let width = video_stream
        .and_then(|s| s.get("width"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let height = video_stream
        .and_then(|s| s.get("height"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let avg_fps = video_stream.and_then(|s| {
        s.get("avg_frame_rate")
            .and_then(Value::as_str)
            .and_then(parse_ffprobe_rate)
    });
    let r_fps = video_stream.and_then(|s| {
        s.get("r_frame_rate")
            .and_then(Value::as_str)
            .and_then(parse_ffprobe_rate)
    });
    let fps = avg_fps.or(r_fps);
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
        .filter(|&d| d.is_finite() && d > 0.0)
        .or_else(|| {
            audio_stream
                .and_then(|s| s.get("duration"))
                .and_then(Value::as_str)
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|&d| d.is_finite() && d > 0.0)
        });
    let format_obj = parsed.get("format");
    let format_dur = format_obj
        .and_then(|f| f.get("duration"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&d| d.is_finite() && d > 0.0);
    let video_codec = video_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let pix_fmt = video_stream
        .and_then(|s| s.get("pix_fmt"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let alpha_mode = video_stream
        .and_then(|s| s.get("tags"))
        .and_then(Value::as_object)
        .is_some_and(|tags| {
            tags.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("alpha_mode")
                    && v.as_str().is_some_and(|val| val.trim() == "1")
            })
        });
    let has_alpha = alpha_mode || pix_fmt.as_deref().is_some_and(pix_fmt_has_alpha);
    let bit_rate = format_obj
        .and_then(|f| f.get("bit_rate"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .or_else(|| {
            video_stream
                .and_then(|s| s.get("bit_rate"))
                .and_then(Value::as_str)
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
        .or_else(|| {
            audio_stream
                .and_then(|s| s.get("bit_rate"))
                .and_then(Value::as_str)
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
        .filter(|&b| b > 0);
    let format_name = format_obj
        .and_then(|f| f.get("format_name"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let file_size = format_obj
        .and_then(|f| f.get("size"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0);
    let audio_codec = audio_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let audio_sample_rate = audio_stream
        .and_then(|s| s.get("sample_rate"))
        .and_then(Value::as_str)
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&sr| sr > 0);
    let audio_channels = audio_stream
        .and_then(|s| s.get("channels"))
        .and_then(Value::as_u64)
        .map(|c| c as u32)
        .filter(|&c| c > 0);

    Ok(VideoProbeInfo {
        width,
        height,
        fps,
        avg_fps,
        r_fps,
        frame_count,
        duration: stream_dur.or(format_dur),
        video_codec,
        pix_fmt,
        has_alpha,
        alpha_mode,
        bit_rate,
        format_name,
        file_size,
        has_audio,
        audio_codec,
        audio_sample_rate,
        audio_channels,
    })
}

pub(in crate::tools) async fn run_media_process(
    program: &str,
    args: &[String],
    timeout_secs: u64,
    tool_label: &str,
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
                "`{program}` is required for `{tool_label} {action_label}` but was not found on PATH. Install ffmpeg (e.g. `sudo pacman -S ffmpeg`) and retry."
            )
        } else {
            anyhow::anyhow!(
                "Failed to spawn `{program}` for `{tool_label} {action_label}`: {err}"
            )
        }
    })?;

    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output())
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "`{program}` timed out after {timeout_secs}s during `{tool_label} {action_label}`."
            )
        })?
        .with_context(|| {
            format!("Failed waiting for `{program}` during `{tool_label} {action_label}`")
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        bail!("`{program}` failed during `{tool_label} {action_label}`: {detail}");
    }

    Ok(output)
}

pub(crate) async fn probe_video(
    path: &Path,
    timeout_secs: u64,
    tool_label: &str,
    action_label: &str,
) -> Result<VideoProbeInfo> {
    let args = vec![
        "-v".to_string(),
        "error".to_string(),
        "-print_format".to_string(),
        "json".to_string(),
        "-show_format".to_string(),
        "-show_streams".to_string(),
        path.to_string_lossy().into_owned(),
    ];
    let output =
        run_media_process("ffprobe", &args, timeout_secs, tool_label, action_label).await?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_ffprobe_json(&stdout)
}

pub(in crate::tools) async fn count_video_frames(
    path: &Path,
    timeout_secs: u64,
    tool_label: &str,
    action_label: &str,
) -> Result<u64> {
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
    let output =
        run_media_process("ffprobe", &args, timeout_secs, tool_label, action_label).await?;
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

pub(in crate::tools) fn unique_timestamp_micros() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0)
}

pub(in crate::tools) fn resolve_local_output_path(
    raw_output: &str,
    make_default: impl FnOnce(&Path) -> PathBuf,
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
    Ok(make_default(&out_dir))
}

pub(in crate::tools) fn resolve_local_audio_output_path(
    raw_output: &str,
    make_default: impl FnOnce(&Path) -> PathBuf,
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

    let out_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("Cannot create audio output directory {}", out_dir.display()))?;
    Ok(make_default(&out_dir))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_ffprobe_json_extracts_video_and_audio_metadata() {
        let payload = json!({
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 1344,
                    "height": 768,
                    "avg_frame_rate": "24/1",
                    "r_frame_rate": "24/1",
                    "nb_frames": "124",
                    "duration": "5.166667"
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2
                }
            ],
            "format": {
                "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                "duration": "5.170000",
                "size": "1234567",
                "bit_rate": "1910000"
            }
        });
        let info = parse_ffprobe_json(&payload.to_string()).unwrap();
        assert_eq!(info.width, Some(1344));
        assert_eq!(info.height, Some(768));
        assert_eq!(info.fps, Some(24.0));
        assert_eq!(info.avg_fps, Some(24.0));
        assert_eq!(info.r_fps, Some(24.0));
        assert!(!info.is_vfr());
        assert_eq!(info.frame_count, Some(124));
        assert!((info.duration.unwrap() - 5.166667).abs() < 1e-6);
        assert_eq!(info.video_codec.as_deref(), Some("h264"));
        assert_eq!(info.pix_fmt.as_deref(), Some("yuv420p"));
        assert_eq!(info.file_size, Some(1_234_567));
        assert_eq!(info.bit_rate, Some(1_910_000));
        assert!(info.has_audio);
        assert_eq!(info.audio_codec.as_deref(), Some("aac"));
        assert_eq!(info.audio_sample_rate, Some(48000));
        assert_eq!(info.audio_channels, Some(2));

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

        // VFR detection when avg_frame_rate and r_frame_rate diverge.
        let vfr = json!({
            "streams": [{
                "codec_type": "video",
                "width": 1080,
                "height": 1920,
                "avg_frame_rate": "29450/1000",
                "r_frame_rate": "60/1"
            }],
            "format": { "duration": "3.0" }
        });
        let info3 = parse_ffprobe_json(&vfr.to_string()).unwrap();
        assert!(info3.is_vfr());
        assert!(!info3.has_alpha);
        assert!(!info3.alpha_mode);
        assert_eq!(info3.input_video_decoder(), None);

        // VP9 WebM with Matroska `alpha_mode=1` tag reports `yuv420p` under default ffprobe
        // but carries side-data alpha requiring `-c:v libvpx-vp9` on decode.
        let vp9_alpha = json!({
            "streams": [{
                "codec_type": "video",
                "codec_name": "vp9",
                "pix_fmt": "yuv420p",
                "width": 640,
                "height": 480,
                "tags": { "alpha_mode": "1" }
            }],
            "format": { "duration": "2.0" }
        });
        let info4 = parse_ffprobe_json(&vp9_alpha.to_string()).unwrap();
        assert!(info4.has_alpha);
        assert!(info4.alpha_mode);
        assert_eq!(info4.input_video_decoder(), Some("libvpx-vp9"));

        // Native alpha pix_fmt (e.g. FFV1 yuva420p or ProRes yuva444p10le) needs no override.
        let ffv1_alpha = json!({
            "streams": [{
                "codec_type": "video",
                "codec_name": "ffv1",
                "pix_fmt": "yuva420p",
                "width": 640,
                "height": 480
            }],
            "format": { "duration": "2.0" }
        });
        let info5 = parse_ffprobe_json(&ffv1_alpha.to_string()).unwrap();
        assert!(info5.has_alpha);
        assert!(!info5.alpha_mode);
        assert_eq!(info5.input_video_decoder(), None);
    }
}
