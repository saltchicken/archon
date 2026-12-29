//! `audio_ops` — deterministic, offline local audio manipulation via `ffmpeg` / `ffprobe`.
//!
//! Standalone local-processing tool for structural, level, and timing edits on
//! audio files (no GPU server, no ComfyUI dependency, independent of `video_ops`).
//! Actions:
//! - `info`: inspect codec, sample rate, channels, duration, bit rate, file size,
//!   and optional EBU R128 loudness stats (`loudness=true`)
//! - `trim`: cut a segment (`accurate` re-encode or `fast` stream copy) with optional fades
//! - `convert`: format/codec transcode (`wav`/`mp3`/`flac`/`aac`/`ogg`/`opus`),
//!   sample rate, channel count, bitrate, and PCM/FLAC sample format
//! - `volume`: dB gain adjustment and/or loudness normalization (2-pass EBU R128
//!   `loudnorm` or peak normalization)
//! - `speed`: pitch-preserved tempo change (`atempo`) and/or pitch shift (`semitones`)
//! - `fade`: fade-in and/or fade-out with configurable `afade` curve
//! - `silence`: trim leading/trailing silence (preserving internal pauses) or
//!   detect silence ranges (`silencedetect`)
//! - `concat`: join 2+ audio tracks with optional `acrossfade`
//! - `mix`: layer 2+ audio tracks (`amix`) with optional per-track weights

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{canonical_if_under_root, resolve_audio_output_dir, resolve_input_audio_local},
    video_media::{
        DEFAULT_FFMPEG_TIMEOUT_SECS, VideoProbeInfo, probe_video, resolve_local_audio_output_path,
        run_media_process, unique_timestamp_micros,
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

const MAX_MULTI_INPUTS: usize = 32;
const DEFAULT_TARGET_LUFS: f64 = -16.0;
const DEFAULT_TRUE_PEAK_DB: f64 = -1.5;
const DEFAULT_LRA: f64 = 11.0;
const DEFAULT_SILENCE_THRESHOLD_DB: f64 = -40.0;
const DEFAULT_SILENCE_MIN_DURATION: f64 = 0.3;
const MAX_CROSSFADE_MS: u32 = 10_000;
const DEFAULT_SAMPLE_RATE: u32 = 48_000;

const VALID_AFADE_CURVES: &[&str] = &[
    "tri", "qsin", "esin", "hsin", "log", "ipar", "qua", "cub", "squ", "cbr", "par", "exp",
    "iqsin", "ihsin", "dese", "desi", "losi", "nofade",
];

// ── Actions & Args ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum AudioOpsAction {
    /// Inspect audio metadata via `ffprobe` (codec, sample rate, channels,
    /// duration, bit rate, file size). Pass `loudness=true` to also measure
    /// EBU R128 loudness (LUFS, LRA, true peak).
    #[default]
    Info,
    /// Cut a time segment (`start`, `end`, or `duration`) using re-encoded
    /// `accurate` mode (default) or `fast` stream-copy, with optional fades.
    Trim,
    /// Convert container/codec (`wav`, `mp3`, `flac`, `aac`/`m4a`, `ogg`, `opus`)
    /// and optionally change `sample_rate`, `channels`, `bitrate`, or `sample_fmt`.
    Convert,
    /// Adjust gain (`gain_db`) and/or normalize loudness (`normalize=true`,
    /// two-pass EBU R128 `loudnorm` or `peak`).
    Volume,
    /// Change playback speed (`factor` in `0.1..=10.0`, pitch-preserved via
    /// `atempo`) and/or shift pitch (`pitch_semitones` in `-24..=24`).
    Speed,
    /// Apply fade-in and/or fade-out (`fade_in`, `fade_out`, `curve`).
    Fade,
    /// Trim leading/trailing silence (`silence_mode="trim"`, default) or list
    /// silence ranges (`silence_mode="detect"`, read-only).
    Silence,
    /// Concatenate 2+ audio tracks (`audios=[...]`) with optional crossfade
    /// (`crossfade_ms`).
    Concat,
    /// Layer/mix 2+ audio tracks (`audios=[...]`) together via `amix` with
    /// optional per-track `weights` and `duration_mode`.
    Mix,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AudioOpsArgs {
    /// The `audio_ops` action to run (`info`, `trim`, `convert`, `volume`,
    /// `speed`, `fade`, `silence`, `concat`, or `mix`). Defaults to `info`.
    #[serde(default)]
    action: AudioOpsAction,
    /// Input audio: a local path (workspace, configured audio/video output
    /// directory, temp dir, `read_roots`, or a session-attached file), a bare
    /// filename in `audio_output_dir`, or a session selector (`"a#1"`,
    /// `"last_audio"`, `"audio:1"`, `"last_edited_audio"`, `"last_attached_audio"`).
    /// Also accepts video inputs to read their audio stream. Omitting defaults
    /// to `"last_audio"`.
    #[serde(default)]
    audio: String,
    /// Ordered list of 2+ input audio files (paths, bare filenames, or session
    /// selectors) for `concat` and `mix`.
    #[serde(default)]
    audios: Vec<String>,
    /// Output file path — set ONLY when the user explicitly requests a specific
    /// file path or directory (relative paths resolve against the workspace
    /// root). When omitted (preferred), writes a new non-destructive timestamped
    /// file into the configured `audio_output_dir` (`~/.cache/archon/audio` by
    /// default). Ignored for `info` and `silence` `detect`.
    #[serde(default)]
    output: String,
    /// Overwrite the input audio file in place (via atomic temp-file swap)
    /// instead of writing a new file. Only valid for single-input audio edits
    /// when the output format matches the input container.
    #[serde(default)]
    in_place: bool,

    // ── info ────────────────────────────────────────────────────────────────
    /// When `true` with `info`, run an EBU R128 loudness pass to report
    /// integrated LUFS, loudness range (LRA), and true peak (default `false`).
    #[serde(default)]
    loudness: bool,

    // ── trim ────────────────────────────────────────────────────────────────
    /// Segment start time in seconds (`>= 0`) for `trim`.
    #[serde(default)]
    start: Option<f64>,
    /// Segment end time in seconds (`> start`) for `trim`. Mutually exclusive
    /// with `duration`.
    #[serde(default)]
    end: Option<f64>,
    /// Segment duration in seconds (`> 0`) for `trim`. Mutually exclusive with
    /// `end`.
    #[serde(default)]
    duration: Option<f64>,
    /// Trim mode for `trim`: `"accurate"` (default — re-encode) or `"fast"`
    /// (`-c copy`, instant/lossless, packet-snapped; cannot combine with fades).
    #[serde(default)]
    mode: String,

    // ── convert / encoding ──────────────────────────────────────────────────
    /// Output audio format (`wav`, `mp3`, `flac`, `aac`/`m4a`, `ogg`, or `opus`).
    /// When omitted, inferred from `output` extension, or preserved from the
    /// input (falling back to `wav` for video or other containers).
    #[serde(default)]
    format: String,
    /// Target sample rate in Hz (`8000..=384000`) for `convert`.
    #[serde(default)]
    sample_rate: Option<u32>,
    /// Target channel count (`1..=8`, e.g. `1` mono, `2` stereo) for `convert`.
    #[serde(default)]
    channels: Option<u32>,
    /// Target bitrate for lossy codecs (`mp3`, `aac`/`m4a`, `ogg`, `opus`), e.g.
    /// `"128k"`, `"192k"`, `"320k"`.
    #[serde(default)]
    bitrate: String,
    /// Sample format for lossless PCM/FLAC outputs: `s16`, `s24`, `s32`, or
    /// `f32` (`wav` supports all four; `flac` supports `s16`/`s32`).
    #[serde(default)]
    sample_fmt: String,

    // ── volume / normalize ──────────────────────────────────────────────────
    /// Gain adjustment in decibels (`-60.0..=60.0`) for `volume`.
    #[serde(default)]
    gain_db: Option<f64>,
    /// Enable loudness normalization for `volume` (default `false`).
    #[serde(default)]
    normalize: bool,
    /// Normalization method for `volume`: `"loudnorm"` (default, two-pass EBU
    /// R128) or `"peak"` (scales peak sample to `true_peak` dBFS).
    #[serde(default)]
    normalize_mode: String,
    /// Target integrated loudness in LUFS (`-70.0..=-5.0`, default `-16.0`) for
    /// `loudnorm`.
    #[serde(default)]
    target_lufs: Option<f64>,
    /// Target true peak / peak ceiling in dBTP/dBFS (`-9.0..=0.0`, default
    /// `-1.5`) for `volume` normalization.
    #[serde(default)]
    true_peak: Option<f64>,
    /// Target loudness range in LU (`1.0..=20.0`, default `11.0`) for
    /// `loudnorm`.
    #[serde(default)]
    lra: Option<f64>,

    // ── speed / pitch ───────────────────────────────────────────────────────
    /// Playback speed multiplier (`0.1..=10.0`) for `speed` (pitch-preserved
    /// via chained `atempo`).
    #[serde(default)]
    factor: Option<f64>,
    /// Pitch shift in semitones (`-24.0..=24.0`) for `speed`.
    #[serde(default)]
    pitch_semitones: Option<f64>,

    // ── fade ────────────────────────────────────────────────────────────────
    /// Fade-in duration in seconds (`>= 0`) for `fade` or `trim`.
    #[serde(default)]
    fade_in: Option<f64>,
    /// Fade-out duration in seconds (`>= 0`) for `fade` or `trim`.
    #[serde(default)]
    fade_out: Option<f64>,
    /// `afade` curve name (`tri`, `qsin`, `esin`, `hsin`, `log`, `exp`, etc.;
    /// default `"tri"`).
    #[serde(default)]
    curve: String,

    // ── silence ─────────────────────────────────────────────────────────────
    /// Silence operation mode: `"trim"` (default — removes leading/trailing
    /// silence while preserving internal pauses) or `"detect"` (read-only list
    /// of silence intervals).
    #[serde(default)]
    silence_mode: String,
    /// Silence detection threshold in dBFS (`-90.0..=0.0`, default `-40.0`).
    #[serde(default)]
    threshold_db: Option<f64>,
    /// Minimum silence duration in seconds (`0.01..=60.0`, default `0.3`).
    #[serde(default)]
    min_duration: Option<f64>,
    /// Which edges to trim for `silence` `trim`: `"both"` (default), `"start"`,
    /// or `"end"`.
    #[serde(default)]
    position: String,

    // ── concat / mix ────────────────────────────────────────────────────────
    /// Crossfade duration in milliseconds (`0..=10000`, default `0`) between
    /// consecutive tracks in `concat`.
    #[serde(default)]
    crossfade_ms: Option<u32>,
    /// Optional per-track linear gain weights for `mix` (must match `audios`
    /// length when provided).
    #[serde(default)]
    weights: Vec<f64>,
    /// Output length rule for `mix`: `"longest"` (default), `"shortest"`, or
    /// `"first"`.
    #[serde(default)]
    duration_mode: String,
    /// Whether `amix` normalizes input levels by dividing by active stream
    /// count (default `true` to prevent clipping).
    #[serde(default)]
    normalize_mix: Option<bool>,

    // ── execution ───────────────────────────────────────────────────────────
    /// Optional timeout in seconds for `ffmpeg`/`ffprobe` (default `180`).
    #[serde(default)]
    timeout_secs: Option<u64>,
}

// ── Format, Validation & Pure Helpers ────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioFormat {
    Wav,
    Mp3,
    Flac,
    Aac,
    Ogg,
    Opus,
}

impl AudioFormat {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wav" | "wave" => Ok(Self::Wav),
            "mp3" => Ok(Self::Mp3),
            "flac" => Ok(Self::Flac),
            "aac" | "m4a" => Ok(Self::Aac),
            "ogg" | "oga" => Ok(Self::Ogg),
            "opus" => Ok(Self::Opus),
            other => {
                bail!("Invalid `format` '{other}'. Use: wav, mp3, flac, aac, m4a, ogg, or opus.")
            }
        }
    }

    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "wav" | "wave" => Some(Self::Wav),
            "mp3" => Some(Self::Mp3),
            "flac" => Some(Self::Flac),
            "aac" | "m4a" => Some(Self::Aac),
            "ogg" | "oga" => Some(Self::Ogg),
            "opus" => Some(Self::Opus),
            _ => None,
        }
    }

    fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
            Self::Aac => "m4a",
            Self::Ogg => "ogg",
            Self::Opus => "opus",
        }
    }

    fn default_bitrate(self) -> Option<&'static str> {
        match self {
            Self::Mp3 | Self::Aac => Some("192k"),
            Self::Ogg | Self::Opus => Some("160k"),
            Self::Wav | Self::Flac => None,
        }
    }

    fn is_lossless(self) -> bool {
        matches!(self, Self::Wav | Self::Flac)
    }

    fn append_codec_args(
        self,
        args: &mut Vec<String>,
        bitrate: Option<&str>,
        sample_fmt: Option<SampleFmt>,
    ) -> Result<()> {
        if bitrate.is_some() && self.is_lossless() {
            bail!(
                "`bitrate` is not applicable to lossless format '{}'.",
                self.ext()
            );
        }
        if let Some(fmt) = sample_fmt {
            match (self, fmt) {
                (Self::Wav, _) => {}
                (Self::Flac, SampleFmt::S16 | SampleFmt::S32) => {}
                (Self::Flac, other) => {
                    bail!(
                        "Unsupported `sample_fmt` '{}' for FLAC. Use `s16` or `s32`.",
                        other.as_str()
                    );
                }
                (other, _) => {
                    bail!(
                        "`sample_fmt` is only supported for lossless `wav` and `flac` outputs (got '{}').",
                        other.ext()
                    );
                }
            }
        }

        match self {
            Self::Wav => {
                let codec = match sample_fmt.unwrap_or(SampleFmt::S16) {
                    SampleFmt::S16 => "pcm_s16le",
                    SampleFmt::S24 => "pcm_s24le",
                    SampleFmt::S32 => "pcm_s32le",
                    SampleFmt::F32 => "pcm_f32le",
                };
                args.extend(["-c:a".to_string(), codec.to_string()]);
            }
            Self::Mp3 => {
                let br = bitrate.or_else(|| self.default_bitrate()).unwrap_or("192k");
                args.extend([
                    "-c:a".to_string(),
                    "libmp3lame".to_string(),
                    "-b:a".to_string(),
                    br.to_string(),
                ]);
            }
            Self::Flac => {
                args.extend(["-c:a".to_string(), "flac".to_string()]);
                if let Some(fmt) = sample_fmt {
                    args.extend(["-sample_fmt".to_string(), fmt.as_str().to_string()]);
                }
            }
            Self::Aac => {
                let br = bitrate.or_else(|| self.default_bitrate()).unwrap_or("192k");
                args.extend([
                    "-c:a".to_string(),
                    "aac".to_string(),
                    "-b:a".to_string(),
                    br.to_string(),
                ]);
            }
            Self::Ogg | Self::Opus => {
                let br = bitrate.or_else(|| self.default_bitrate()).unwrap_or("160k");
                args.extend([
                    "-c:a".to_string(),
                    "libopus".to_string(),
                    "-b:a".to_string(),
                    br.to_string(),
                ]);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleFmt {
    S16,
    S24,
    S32,
    F32,
}

impl SampleFmt {
    fn parse(raw: &str) -> Result<Option<Self>> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" => Ok(None),
            "s16" | "16" | "pcm_s16le" => Ok(Some(Self::S16)),
            "s24" | "24" | "pcm_s24le" => Ok(Some(Self::S24)),
            "s32" | "32" | "pcm_s32le" => Ok(Some(Self::S32)),
            "f32" | "float" | "pcm_f32le" => Ok(Some(Self::F32)),
            other => bail!("Invalid `sample_fmt` '{other}'. Use: s16, s24, s32, or f32."),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::S16 => "s16",
            Self::S24 => "s24",
            Self::S32 => "s32",
            Self::F32 => "f32",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrimMode {
    Accurate,
    Fast,
}

impl TrimMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "accurate" | "exact" => Ok(Self::Accurate),
            "fast" | "copy" => Ok(Self::Fast),
            other => bail!("Invalid `mode` '{other}'. Use: accurate or fast."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormalizeMode {
    Loudnorm,
    Peak,
}

impl NormalizeMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "loudnorm" | "lufs" | "ebu" => Ok(Self::Loudnorm),
            "peak" => Ok(Self::Peak),
            other => bail!("Invalid `normalize_mode` '{other}'. Use: loudnorm or peak."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SilenceMode {
    Trim,
    Detect,
}

impl SilenceMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "trim" | "remove" => Ok(Self::Trim),
            "detect" | "find" | "report" => Ok(Self::Detect),
            other => bail!("Invalid `silence_mode` '{other}'. Use: trim or detect."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SilencePosition {
    Both,
    Start,
    End,
}

impl SilencePosition {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "both" => Ok(Self::Both),
            "start" | "leading" | "head" => Ok(Self::Start),
            "end" | "trailing" | "tail" => Ok(Self::End),
            other => bail!("Invalid `position` '{other}'. Use: both, start, or end."),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MixDurationMode {
    Longest,
    Shortest,
    First,
}

impl MixDurationMode {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "longest" => Ok(Self::Longest),
            "shortest" => Ok(Self::Shortest),
            "first" => Ok(Self::First),
            other => bail!("Invalid `duration_mode` '{other}'. Use: longest, shortest, or first."),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Longest => "longest",
            Self::Shortest => "shortest",
            Self::First => "first",
        }
    }
}

fn validate_bitrate(raw: &str) -> Result<Option<String>> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Ok(None);
    }
    let digits = s.strip_suffix('k').unwrap_or(&s);
    let Ok(val) = digits.parse::<u32>() else {
        bail!("Invalid `bitrate` '{raw}'. Use e.g. \"128k\", \"192k\", or \"320k\".");
    };
    if s.ends_with('k') {
        if !(8..=1536).contains(&val) {
            bail!("Invalid `bitrate` '{raw}'. Expected kbps in 8..=1536 (e.g. \"192k\").");
        }
        Ok(Some(format!("{val}k")))
    } else if (8..=1536).contains(&val) {
        Ok(Some(format!("{val}k")))
    } else if (8_000..=1_536_000).contains(&val) {
        Ok(Some(val.to_string()))
    } else {
        bail!("Invalid `bitrate` '{raw}'. Use e.g. \"128k\", \"192k\", or \"320k\".");
    }
}

fn validate_sample_rate(sr: u32) -> Result<u32> {
    if !(8_000..=384_000).contains(&sr) {
        bail!("Invalid `sample_rate` {sr}. Expected 8000..=384000 Hz.");
    }
    Ok(sr)
}

fn validate_channels(ch: u32) -> Result<u32> {
    if !(1..=8).contains(&ch) {
        bail!("Invalid `channels` {ch}. Expected 1..=8.");
    }
    Ok(ch)
}

fn validate_curve(raw: &str) -> Result<&str> {
    let c = raw.trim();
    if c.is_empty() {
        return Ok("tri");
    }
    if VALID_AFADE_CURVES.contains(&c) {
        Ok(c)
    } else {
        bail!(
            "Invalid `curve` '{c}'. Valid curves: {}.",
            VALID_AFADE_CURVES.join(", ")
        );
    }
}

fn validate_trim_window(
    start: Option<f64>,
    end: Option<f64>,
    duration: Option<f64>,
    source_dur: Option<f64>,
) -> Result<(Option<f64>, Option<f64>)> {
    if end.is_some() && duration.is_some() {
        bail!("Specify either `end` or `duration`, not both.");
    }
    if start.is_none() && end.is_none() && duration.is_none() {
        bail!("`trim` requires at least one of `start`, `end`, or `duration`.");
    }
    if let Some(s) = start
        && (!s.is_finite() || s < 0.0)
    {
        bail!("Invalid `start`: {s}. Expected a finite value >= 0.");
    }
    let s_val = start.unwrap_or(0.0);
    if let Some(src) = source_dur
        && s_val >= src
    {
        bail!("Invalid `start` ({s_val:.3}s): must be less than audio duration ({src:.3}s).");
    }
    let eff_dur = if let Some(e) = end {
        if !e.is_finite() || e <= s_val {
            bail!("Invalid `end`: {e}. Expected a finite value > start ({s_val}).");
        }
        Some(e - s_val)
    } else if let Some(d) = duration {
        if !d.is_finite() || d <= 0.0 {
            bail!("Invalid `duration`: {d}. Expected a finite value > 0.");
        }
        Some(d)
    } else {
        None
    };
    Ok((start, eff_dur))
}

fn validate_range(name: &str, v: f64, min: f64, max: f64) -> Result<f64> {
    if !v.is_finite() || v < min || v > max {
        bail!("Invalid `{name}`: {v}. Expected a finite value in [{min}, {max}].");
    }
    Ok(v)
}

fn resolve_target_format(args: &AudioOpsArgs, input: &Path) -> Result<AudioFormat> {
    if !args.format.trim().is_empty() {
        return AudioFormat::parse(&args.format);
    }
    if !args.output.trim().is_empty()
        && let Some(fmt) = AudioFormat::from_path(Path::new(args.output.trim()))
    {
        return Ok(fmt);
    }
    Ok(AudioFormat::from_path(input).unwrap_or(AudioFormat::Wav))
}

/// Resolve input audio reference, defaulting empty string to `"last_audio"`.
fn resolve_audio_input(raw: &str, ctx: &ToolContext) -> Result<PathBuf> {
    let trimmed = raw.trim();
    let effective = if trimmed.is_empty() {
        "last_audio"
    } else {
        trimmed
    };
    resolve_input_audio_local(effective, ctx)
}

fn ensure_has_audio(path: &Path, probe: &VideoProbeInfo) -> Result<()> {
    if !probe.has_audio {
        bail!("Input '{}' has no audio stream.", path.display());
    }
    Ok(())
}

/// Build chained `atempo` filters for any finite positive factor (each stage in `[0.5, 2.0]`).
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

fn channel_layout_for(channels: u32) -> &'static str {
    match channels {
        1 => "mono",
        2 => "stereo",
        3 => "2.1",
        4 => "quad",
        5 => "4.1",
        6 => "5.1",
        7 => "6.1",
        _ => "7.1",
    }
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

fn format_probe_summary(p: &VideoProbeInfo) -> String {
    let mut parts = Vec::new();
    if let Some(codec) = &p.audio_codec {
        parts.push(codec.clone());
    }
    if let Some(sr) = p.audio_sample_rate {
        if sr.is_multiple_of(1000) {
            parts.push(format!("{}kHz", sr / 1000));
        } else {
            parts.push(format!("{:.1}kHz", f64::from(sr) / 1000.0));
        }
    }
    if let Some(ch) = p.audio_channels {
        match ch {
            1 => parts.push("mono".to_string()),
            2 => parts.push("stereo".to_string()),
            n => parts.push(format!("{n}ch")),
        }
    }
    if let Some(dur) = p.duration {
        parts.push(format!("{dur:.2}s"));
    }
    if let Some(br) = p.bit_rate {
        parts.push(format!("{} kbps", br / 1000));
    }
    parts.join(", ")
}

// ── Output path & safe in-place swap ─────────────────────────────────────────

struct OutputTarget {
    final_path: PathBuf,
    write_path: PathBuf,
    is_temp_swap: bool,
}

fn check_in_place_allowed(input: &Path, ctx: &ToolContext) -> Result<()> {
    let out_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);
    let in_audio_dir = canonical_if_under_root(input, &out_dir).is_some();
    let in_write_root = dunce::canonicalize(input)
        .ok()
        .is_some_and(|c| ctx.matching_write_root(&c).is_some());
    if !in_audio_dir && !in_write_root {
        bail!(
            "Security violation: cannot edit '{}' in place because it is outside current directory, configured write_roots, and audio output directory",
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
        .unwrap_or("audio");
    let ext = dest
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .unwrap_or("wav");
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

fn resolve_audio_output_target(
    args: &AudioOpsArgs,
    input: &Path,
    tag: &str,
    fmt: AudioFormat,
    ctx: &ToolContext,
) -> Result<OutputTarget> {
    if args.in_place && !args.output.trim().is_empty() {
        bail!("Pass either `output` or `in_place=true`, not both.");
    }
    if args.in_place {
        let Some(input_fmt) = AudioFormat::from_path(input) else {
            bail!(
                "`in_place=true` requires an audio file with a supported extension (wav, mp3, flac, aac/m4a, ogg, opus); got '{}'.",
                input.display()
            );
        };
        if input_fmt != fmt {
            bail!(
                "`in_place=true` cannot change format from '{}' to '{}'. Omit `in_place` to write a new converted file.",
                input_fmt.ext(),
                fmt.ext()
            );
        }
        check_in_place_allowed(input, ctx)?;
        let write_path = make_sibling_temp_path(input);
        return Ok(OutputTarget {
            final_path: input.to_path_buf(),
            write_path,
            is_temp_swap: true,
        });
    }

    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("audio");
    let default_name = format!("{stem}_{tag}_{}.{}", unique_timestamp_micros(), fmt.ext());
    let final_path = resolve_local_audio_output_path(&args.output, &default_name, ctx)?;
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
        "audio_ops",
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

async fn finish_audio_output(
    header: &str,
    details: &[String],
    out_path: &Path,
    parent_path: Option<&Path>,
    timeout_secs: u64,
    action_label: &str,
    ctx: &ToolContext,
) -> String {
    let out_probe = probe_video(out_path, timeout_secs.min(30), "audio_ops", action_label)
        .await
        .ok();
    let reg_meta = out_probe
        .as_ref()
        .map(VideoProbeInfo::to_audio_registry_metadata)
        .unwrap_or_default();
    let recorded = crate::audio_registry::register_edited_audio(
        ctx.session_id.as_deref(),
        out_path.to_path_buf(),
        parent_path,
        reg_meta,
    );
    let mut out = String::new();
    let handle_tag = recorded
        .as_ref()
        .map(|entry| match entry.parent_id {
            Some(pid) => format!(" [a#{} <- a#{pid}]", entry.id),
            None => format!(" [a#{}]", entry.id),
        })
        .unwrap_or_default();
    let _ = writeln!(out, "{header}{handle_tag}");
    for line in details {
        let _ = writeln!(out, "  {line}");
    }
    if let Some(p) = out_probe {
        let summary = format_probe_summary(&p);
        if !summary.is_empty() {
            let _ = writeln!(out, "  output_metadata: {summary}");
        }
    }
    if let Ok(meta) = fs::metadata(out_path) {
        let _ = writeln!(out, "  size: {}", format_bytes(meta.len()));
    }
    let _ = writeln!(out, "  audio: {}", out_path.display());
    out.trim_end().to_string()
}

// ── Analysis stderr parsers ──────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
struct LoudnormStats {
    input_i: f64,
    input_tp: f64,
    input_lra: f64,
    input_thresh: f64,
    target_offset: f64,
}

fn parse_ebur128_summary(stderr: &str) -> Option<(Option<f64>, Option<f64>, Option<f64>)> {
    let mut integrated = None;
    let mut lra = None;
    let mut true_peak = None;
    // Scan from the Summary block onward when present so we don't pick up per-frame lines.
    let slice = stderr
        .rfind("Summary:")
        .map(|idx| &stderr[idx..])
        .unwrap_or(stderr);
    for line in slice.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("I:") {
            integrated = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = trimmed.strip_prefix("LRA:") {
            lra = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = trimmed.strip_prefix("Peak:") {
            true_peak = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
    }
    if integrated.is_some() || lra.is_some() || true_peak.is_some() {
        Some((integrated, lra, true_peak))
    } else {
        None
    }
}

fn parse_loudnorm_json(stderr: &str) -> Result<LoudnormStats> {
    let start = stderr
        .rfind('{')
        .ok_or_else(|| anyhow::anyhow!("Could not locate `loudnorm` JSON output from ffmpeg."))?;
    let end = stderr[start..]
        .find('}')
        .map(|off| start + off + 1)
        .ok_or_else(|| anyhow::anyhow!("Incomplete `loudnorm` JSON output from ffmpeg."))?;
    let val: Value = serde_json::from_str(&stderr[start..end])
        .with_context(|| "Failed to parse `loudnorm` JSON measurements from ffmpeg.")?;
    let read_f64 = |key: &str| -> Result<f64> {
        let raw = val
            .get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("Missing `{key}` in `loudnorm` output."))?;
        let parsed: f64 = raw.trim().parse().map_err(|_| {
            anyhow::anyhow!("Unmeasurable `{key}` value '{raw}' (input audio may be silent).")
        })?;
        if !parsed.is_finite() {
            bail!("Unmeasurable `{key}` value '{raw}' (input audio may be silent).");
        }
        Ok(parsed)
    };
    Ok(LoudnormStats {
        input_i: read_f64("input_i")?,
        input_tp: read_f64("input_tp")?,
        input_lra: read_f64("input_lra")?,
        input_thresh: read_f64("input_thresh")?,
        target_offset: read_f64("target_offset")?,
    })
}

fn parse_max_volume_db(stderr: &str) -> Result<f64> {
    for line in stderr.lines() {
        if let Some(idx) = line.find("max_volume:") {
            let rest = line[idx + "max_volume:".len()..].trim();
            let token = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| anyhow::anyhow!("Malformed `max_volume` line: {line}"))?;
            let val: f64 = token.parse().map_err(|_| {
                anyhow::anyhow!("Unmeasurable peak volume '{token}' (input audio may be silent).")
            })?;
            if !val.is_finite() {
                bail!("Input audio appears to be completely silent (`max_volume: {token}`).");
            }
            return Ok(val);
        }
    }
    bail!("Could not determine peak volume from ffmpeg `volumedetect` output.");
}

#[derive(Debug, Clone, PartialEq)]
struct SilenceInterval {
    start: f64,
    end: Option<f64>,
    duration: Option<f64>,
}

fn parse_silence_intervals(stderr: &str) -> Vec<SilenceInterval> {
    let mut intervals = Vec::new();
    let mut open_start: Option<f64> = None;
    for line in stderr.lines() {
        if let Some(idx) = line.find("silence_start:") {
            let rest = line[idx + "silence_start:".len()..].trim();
            if let Some(val) = rest
                .split_whitespace()
                .next()
                .and_then(|t| t.parse::<f64>().ok())
            {
                if let Some(prev) = open_start.take() {
                    intervals.push(SilenceInterval {
                        start: prev,
                        end: None,
                        duration: None,
                    });
                }
                open_start = Some(val.max(0.0));
            }
        } else if let Some(idx) = line.find("silence_end:") {
            let rest = line[idx + "silence_end:".len()..].trim();
            let end_val = rest
                .split_whitespace()
                .next()
                .and_then(|t| t.parse::<f64>().ok());
            let dur_val = line.find("silence_duration:").and_then(|didx| {
                line[didx + "silence_duration:".len()..]
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
            });
            if let Some(start) = open_start.take() {
                intervals.push(SilenceInterval {
                    start,
                    end: end_val,
                    duration: dur_val,
                });
            }
        }
    }
    if let Some(start) = open_start {
        intervals.push(SilenceInterval {
            start,
            end: None,
            duration: None,
        });
    }
    intervals
}

// ── Pure ffmpeg CLI builders ─────────────────────────────────────────────────

fn base_ffmpeg_args() -> Vec<String> {
    vec!["-y".to_string(), "-v".to_string(), "error".to_string()]
}

fn append_faststart_if_m4a(args: &mut Vec<String>, out_path: &Path, fmt: AudioFormat) {
    if fmt == AudioFormat::Aac
        && out_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("m4a"))
    {
        args.extend(["-movflags".to_string(), "+faststart".to_string()]);
    }
}

fn build_fade_filters(
    fade_in: Option<f64>,
    fade_out: Option<f64>,
    curve: &str,
    total_duration: Option<f64>,
) -> Result<Vec<String>> {
    let mut filters = Vec::new();
    if let Some(fi) = fade_in {
        if !fi.is_finite() || fi < 0.0 {
            bail!("Invalid `fade_in`: {fi}. Expected a finite value >= 0.");
        }
        if fi > 0.0 {
            filters.push(format!("afade=t=in:st=0:d={fi:.6}:curve={curve}"));
        }
    }
    if let Some(fo) = fade_out {
        if !fo.is_finite() || fo < 0.0 {
            bail!("Invalid `fade_out`: {fo}. Expected a finite value >= 0.");
        }
        if fo > 0.0 {
            let dur = total_duration.ok_or_else(|| {
                anyhow::anyhow!(
                    "Cannot compute `fade_out` start time because audio duration is unknown."
                )
            })?;
            let st = (dur - fo).max(0.0);
            filters.push(format!("afade=t=out:st={st:.6}:d={fo:.6}:curve={curve}"));
        }
    }
    Ok(filters)
}

fn build_trim_args(
    input: &Path,
    output: &Path,
    probe: &VideoProbeInfo,
    args: &AudioOpsArgs,
    fmt: AudioFormat,
) -> Result<Vec<String>> {
    let mode = TrimMode::parse(&args.mode)?;
    let (start, eff_dur) =
        validate_trim_window(args.start, args.end, args.duration, probe.duration)?;
    let has_fade = args.fade_in.is_some_and(|v| v > 0.0) || args.fade_out.is_some_and(|v| v > 0.0);
    if mode == TrimMode::Fast && has_fade {
        bail!("Cannot combine `mode=\"fast\"` with `fade_in`/`fade_out`. Use `mode=\"accurate\"`.");
    }

    let mut cmd = base_ffmpeg_args();
    if let Some(s) = start {
        cmd.extend(["-ss".to_string(), format!("{s:.6}")]);
    }
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    if let Some(d) = eff_dur {
        cmd.extend(["-t".to_string(), format!("{d:.6}")]);
    }
    cmd.push("-vn".to_string());

    match mode {
        TrimMode::Fast => {
            cmd.extend(["-c:a".to_string(), "copy".to_string()]);
        }
        TrimMode::Accurate => {
            let curve = validate_curve(&args.curve)?;
            let trimmed_dur =
                eff_dur.or_else(|| probe.duration.map(|d| (d - start.unwrap_or(0.0)).max(0.0)));
            let af = build_fade_filters(args.fade_in, args.fade_out, curve, trimmed_dur)?;
            if !af.is_empty() {
                cmd.extend(["-af".to_string(), af.join(",")]);
            }
            let bitrate = validate_bitrate(&args.bitrate)?;
            let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
            fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
        }
    }
    append_faststart_if_m4a(&mut cmd, output, fmt);
    cmd.push(output.to_string_lossy().into_owned());
    Ok(cmd)
}

fn build_convert_args(
    input: &Path,
    output: &Path,
    args: &AudioOpsArgs,
    fmt: AudioFormat,
) -> Result<Vec<String>> {
    let mut cmd = base_ffmpeg_args();
    cmd.extend(["-i".to_string(), input.to_string_lossy().into_owned()]);
    cmd.push("-vn".to_string());
    if let Some(sr) = args.sample_rate {
        cmd.extend(["-ar".to_string(), validate_sample_rate(sr)?.to_string()]);
    }
    if let Some(ch) = args.channels {
        cmd.extend(["-ac".to_string(), validate_channels(ch)?.to_string()]);
    }
    let bitrate = validate_bitrate(&args.bitrate)?;
    let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
    fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
    append_faststart_if_m4a(&mut cmd, output, fmt);
    cmd.push(output.to_string_lossy().into_owned());
    Ok(cmd)
}

fn build_speed_filters(
    factor: Option<f64>,
    pitch_semitones: Option<f64>,
    sample_rate: u32,
) -> Result<Vec<String>> {
    if factor.is_none() && pitch_semitones.is_none() {
        bail!("`speed` requires `factor` and/or `pitch_semitones`.");
    }
    let f = match factor {
        Some(v) => validate_range("factor", v, 0.1, 10.0)?,
        None => 1.0,
    };
    let semi = match pitch_semitones {
        Some(v) => validate_range("pitch_semitones", v, -24.0, 24.0)?,
        None => 0.0,
    };

    let mut filters = Vec::new();
    let effective_tempo = if semi.abs() > 1e-6 {
        let ratio = 2.0_f64.powf(semi / 12.0);
        let shifted_sr = (f64::from(sample_rate) * ratio).round().max(1.0);
        filters.push(format!("asetrate={shifted_sr:.0}"));
        filters.push(format!("aresample={sample_rate}"));
        f / ratio
    } else {
        f
    };

    if (effective_tempo - 1.0).abs() > 1e-6 {
        filters.push(build_atempo_chain(effective_tempo));
    }
    Ok(filters)
}

fn build_silence_trim_filter(
    threshold_db: f64,
    min_duration: f64,
    position: SilencePosition,
) -> String {
    let lead = format!(
        "silenceremove=start_periods=1:start_duration={min_duration:.4}:start_threshold={threshold_db:.2}dB"
    );
    match position {
        SilencePosition::Start => lead,
        SilencePosition::End => format!("areverse,{lead},areverse"),
        SilencePosition::Both => format!("{lead},areverse,{lead},areverse"),
    }
}

fn common_audio_target(probes: &[VideoProbeInfo]) -> (u32, u32) {
    let sr = probes
        .iter()
        .filter_map(|p| p.audio_sample_rate)
        .max()
        .unwrap_or(DEFAULT_SAMPLE_RATE);
    let ch = probes
        .iter()
        .filter_map(|p| p.audio_channels)
        .max()
        .unwrap_or(2)
        .clamp(1, 8);
    (sr, ch)
}

fn build_concat_filter_complex(
    probes: &[VideoProbeInfo],
    crossfade_ms: u32,
) -> Result<(String, u32, u32, f64)> {
    if probes.len() < 2 {
        bail!("`concat` requires at least 2 audio inputs.");
    }
    if crossfade_ms > MAX_CROSSFADE_MS {
        bail!("Invalid `crossfade_ms`: {crossfade_ms}. Expected 0..={MAX_CROSSFADE_MS}.");
    }
    for (i, p) in probes.iter().enumerate() {
        if !p.has_audio {
            bail!("Input #{} has no audio stream.", i + 1);
        }
    }

    let (sr, ch) = common_audio_target(probes);
    let layout = channel_layout_for(ch);
    let mut parts = Vec::with_capacity(probes.len() * 2);
    for i in 0..probes.len() {
        parts.push(format!(
            "[{i}:a]aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts={layout},asetpts=PTS-STARTPTS[a{i}]"
        ));
    }

    let min_dur = probes
        .iter()
        .filter_map(|p| p.duration)
        .fold(f64::INFINITY, f64::min);
    let mut effective_cf_ms = f64::from(crossfade_ms);
    if min_dur.is_finite() && effective_cf_ms > 0.0 {
        let cap_ms = (min_dur * 500.0).max(0.0);
        if effective_cf_ms > cap_ms {
            effective_cf_ms = cap_ms;
        }
    }

    if effective_cf_ms <= 0.0 {
        let inputs: String = (0..probes.len()).map(|i| format!("[a{i}]")).collect();
        parts.push(format!("{inputs}concat=n={}:v=0:a=1[aout]", probes.len()));
    } else {
        let d_sec = effective_cf_ms / 1000.0;
        let mut prev = "a0".to_string();
        for i in 1..probes.len() {
            let out_label = if i == probes.len() - 1 {
                "aout".to_string()
            } else {
                format!("x{i}")
            };
            parts.push(format!(
                "[{prev}][a{i}]acrossfade=d={d_sec:.4}:c1=tri:c2=tri[{out_label}]"
            ));
            prev = out_label;
        }
    }

    Ok((parts.join(";"), sr, ch, effective_cf_ms))
}

fn build_mix_filter_complex(
    probes: &[VideoProbeInfo],
    weights: &[f64],
    duration_mode: MixDurationMode,
    normalize_mix: bool,
) -> Result<(String, u32, u32)> {
    if probes.len() < 2 {
        bail!("`mix` requires at least 2 audio inputs.");
    }
    if !weights.is_empty() && weights.len() != probes.len() {
        bail!(
            "`weights` length ({}) must match `audios` length ({}).",
            weights.len(),
            probes.len()
        );
    }
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            bail!("Invalid weight at index {i}: {w}. Expected a finite value >= 0.");
        }
    }
    for (i, p) in probes.iter().enumerate() {
        if !p.has_audio {
            bail!("Input #{} has no audio stream.", i + 1);
        }
    }

    let (sr, ch) = common_audio_target(probes);
    let layout = channel_layout_for(ch);
    let mut parts = Vec::with_capacity(probes.len() + 1);
    for i in 0..probes.len() {
        parts.push(format!(
            "[{i}:a]aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts={layout},asetpts=PTS-STARTPTS[a{i}]"
        ));
    }

    let inputs: String = (0..probes.len()).map(|i| format!("[a{i}]")).collect();
    let norm_flag = if normalize_mix { 1 } else { 0 };
    let weights_clause = if weights.is_empty() {
        String::new()
    } else {
        let joined = weights
            .iter()
            .map(|w| format!("{w:.4}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!(":weights={joined}")
    };
    parts.push(format!(
        "{inputs}amix=inputs={}:duration={}:normalize={norm_flag}{weights_clause}[aout]",
        probes.len(),
        duration_mode.as_str()
    ));

    Ok((parts.join(";"), sr, ch))
}

// ── Action runners ───────────────────────────────────────────────────────────

async fn run_info(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "info").await?;
    ensure_has_audio(&input, &probe)?;

    let mut out = String::new();
    let _ = writeln!(out, "Audio info: {}", input.display());
    if let Some(ref fmt) = probe.format_name {
        let _ = writeln!(out, "  container: {fmt}");
    }
    if let Some(ref codec) = probe.audio_codec {
        let _ = writeln!(out, "  codec: {codec}");
    }
    if let Some(sr) = probe.audio_sample_rate {
        let _ = writeln!(out, "  sample_rate: {sr} Hz");
    }
    if let Some(ch) = probe.audio_channels {
        let label = match ch {
            1 => "1 (mono)".to_string(),
            2 => "2 (stereo)".to_string(),
            n => n.to_string(),
        };
        let _ = writeln!(out, "  channels: {label}");
    }
    if let Some(dur) = probe.duration {
        let _ = writeln!(out, "  duration: {dur:.3}s");
    }
    if let Some(br) = probe.bit_rate {
        let _ = writeln!(out, "  bit_rate: {} kbps", br / 1000);
    }
    if let Some(sz) = probe.file_size {
        let _ = writeln!(out, "  size: {}", format_bytes(sz));
    }

    if args.loudness {
        let ebu_args = vec![
            "-hide_banner".to_string(),
            "-nostats".to_string(),
            "-i".to_string(),
            input.to_string_lossy().into_owned(),
            "-vn".to_string(),
            "-af".to_string(),
            "ebur128=peak=true".to_string(),
            "-f".to_string(),
            "null".to_string(),
            "-".to_string(),
        ];
        let output =
            run_media_process("ffmpeg", &ebu_args, timeout_secs, "audio_ops", "info").await?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        if let Some((i_lufs, lra, peak)) = parse_ebur128_summary(&stderr) {
            let mut lparts = Vec::new();
            if let Some(v) = i_lufs {
                lparts.push(format!("integrated={v:.1} LUFS"));
            }
            if let Some(v) = lra {
                lparts.push(format!("LRA={v:.1} LU"));
            }
            if let Some(v) = peak {
                lparts.push(format!("true_peak={v:.1} dBFS"));
            }
            let _ = writeln!(out, "  loudness: {}", lparts.join("  "));
        } else {
            let _ = writeln!(out, "  loudness: unavailable");
        }
    }

    Ok(out.trim_end().to_string())
}

async fn run_trim(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "trim").await?;
    ensure_has_audio(&input, &probe)?;
    let fmt = resolve_target_format(args, &input)?;
    let target = resolve_audio_output_target(args, &input, "trim", fmt, ctx)?;
    let cmd = build_trim_args(&input, &target.write_path, &probe, args, fmt)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "trim").await?;

    let mut details = vec![
        format!("source: {}", input.display()),
        format!(
            "mode: {}",
            TrimMode::parse(&args.mode)
                .map(|m| match m {
                    TrimMode::Accurate => "accurate",
                    TrimMode::Fast => "fast",
                })
                .unwrap_or("accurate")
        ),
    ];
    if let Some(s) = args.start {
        details.push(format!("start: {s:.3}s"));
    }
    if let Some(e) = args.end {
        details.push(format!("end: {e:.3}s"));
    } else if let Some(d) = args.duration {
        details.push(format!("duration: {d:.3}s"));
    }

    Ok(finish_audio_output(
        "Trimmed audio.",
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "trim",
        ctx,
    )
    .await)
}

async fn run_convert(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "convert").await?;
    ensure_has_audio(&input, &probe)?;
    let fmt = resolve_target_format(args, &input)?;
    let target = resolve_audio_output_target(args, &input, "converted", fmt, ctx)?;
    let cmd = build_convert_args(&input, &target.write_path, args, fmt)?;
    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "convert").await?;

    let mut details = vec![
        format!("source: {}", input.display()),
        format!("format: {}", fmt.ext()),
    ];
    if let Some(sr) = args.sample_rate {
        details.push(format!("sample_rate: {sr} Hz"));
    }
    if let Some(ch) = args.channels {
        details.push(format!("channels: {ch}"));
    }
    Ok(finish_audio_output(
        "Converted audio.",
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "convert",
        ctx,
    )
    .await)
}

async fn run_volume(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    if args.gain_db.is_none() && !args.normalize {
        bail!("`volume` requires `gain_db` and/or `normalize=true`.");
    }
    let gain_db = match args.gain_db {
        Some(v) => Some(validate_range("gain_db", v, -60.0, 60.0)?),
        None => None,
    };
    let norm_mode = NormalizeMode::parse(&args.normalize_mode)?;
    let target_lufs = validate_range(
        "target_lufs",
        args.target_lufs.unwrap_or(DEFAULT_TARGET_LUFS),
        -70.0,
        -5.0,
    )?;
    let true_peak = validate_range(
        "true_peak",
        args.true_peak.unwrap_or(DEFAULT_TRUE_PEAK_DB),
        -9.0,
        0.0,
    )?;
    let lra = validate_range("lra", args.lra.unwrap_or(DEFAULT_LRA), 1.0, 20.0)?;

    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "volume").await?;
    ensure_has_audio(&input, &probe)?;
    let fmt = resolve_target_format(args, &input)?;
    let target = resolve_audio_output_target(args, &input, "volume", fmt, ctx)?;

    let mut af_parts = Vec::new();
    let mut details = vec![format!("source: {}", input.display())];

    if let Some(g) = gain_db {
        af_parts.push(format!("volume={g:.2}dB"));
        details.push(format!("gain: {g:+.2} dB"));
    }

    if args.normalize {
        match norm_mode {
            NormalizeMode::Loudnorm => {
                // Pass 1: measure with gain already applied if both requested.
                let pass1_filter = if let Some(g) = gain_db {
                    format!(
                        "volume={g:.2}dB,loudnorm=I={target_lufs:.2}:TP={true_peak:.2}:LRA={lra:.2}:print_format=json"
                    )
                } else {
                    format!(
                        "loudnorm=I={target_lufs:.2}:TP={true_peak:.2}:LRA={lra:.2}:print_format=json"
                    )
                };
                let pass1_args = vec![
                    "-hide_banner".to_string(),
                    "-nostats".to_string(),
                    "-i".to_string(),
                    input.to_string_lossy().into_owned(),
                    "-vn".to_string(),
                    "-af".to_string(),
                    pass1_filter,
                    "-f".to_string(),
                    "null".to_string(),
                    "-".to_string(),
                ];
                let out1 =
                    run_media_process("ffmpeg", &pass1_args, timeout_secs, "audio_ops", "volume")
                        .await?;
                let stderr1 = String::from_utf8_lossy(&out1.stderr);
                let stats = parse_loudnorm_json(&stderr1)?;
                af_parts.push(format!(
                    "loudnorm=I={target_lufs:.2}:TP={true_peak:.2}:LRA={lra:.2}:measured_I={:.2}:measured_TP={:.2}:measured_LRA={:.2}:measured_thresh={:.2}:offset={:.2}:linear=true",
                    stats.input_i, stats.input_tp, stats.input_lra, stats.input_thresh, stats.target_offset
                ));
                details.push(format!(
                    "normalize: loudnorm (target={target_lufs:.1} LUFS, TP={true_peak:.1} dBTP, measured={:.1} LUFS)",
                    stats.input_i
                ));
            }
            NormalizeMode::Peak => {
                let pass1_filter = if let Some(g) = gain_db {
                    format!("volume={g:.2}dB,volumedetect")
                } else {
                    "volumedetect".to_string()
                };
                let pass1_args = vec![
                    "-hide_banner".to_string(),
                    "-nostats".to_string(),
                    "-i".to_string(),
                    input.to_string_lossy().into_owned(),
                    "-vn".to_string(),
                    "-af".to_string(),
                    pass1_filter,
                    "-f".to_string(),
                    "null".to_string(),
                    "-".to_string(),
                ];
                let out1 =
                    run_media_process("ffmpeg", &pass1_args, timeout_secs, "audio_ops", "volume")
                        .await?;
                let stderr1 = String::from_utf8_lossy(&out1.stderr);
                let max_vol = parse_max_volume_db(&stderr1)?;
                let delta = true_peak - max_vol;
                af_parts.push(format!("volume={delta:.2}dB"));
                details.push(format!(
                    "normalize: peak (measured={max_vol:.2} dBFS, target={true_peak:.2} dBFS, applied={delta:+.2} dB)"
                ));
            }
        }
    }

    let mut cmd = base_ffmpeg_args();
    cmd.extend([
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
        "-vn".to_string(),
        "-af".to_string(),
        af_parts.join(","),
    ]);
    // Preserve input sample rate (`loudnorm` otherwise upsamples output to 192kHz).
    if let Some(sr) = probe.audio_sample_rate {
        cmd.extend(["-ar".to_string(), sr.to_string()]);
    }
    let bitrate = validate_bitrate(&args.bitrate)?;
    let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
    fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
    append_faststart_if_m4a(&mut cmd, &target.write_path, fmt);
    cmd.push(target.write_path.to_string_lossy().into_owned());

    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "volume").await?;
    Ok(finish_audio_output(
        "Adjusted audio volume.",
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "volume",
        ctx,
    )
    .await)
}

async fn run_speed(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "speed").await?;
    ensure_has_audio(&input, &probe)?;
    let sample_rate = probe.audio_sample_rate.unwrap_or(DEFAULT_SAMPLE_RATE);
    let filters = build_speed_filters(args.factor, args.pitch_semitones, sample_rate)?;

    let fmt = resolve_target_format(args, &input)?;
    let target = resolve_audio_output_target(args, &input, "speed", fmt, ctx)?;

    let mut cmd = base_ffmpeg_args();
    cmd.extend([
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
        "-vn".to_string(),
    ]);
    if !filters.is_empty() {
        cmd.extend(["-af".to_string(), filters.join(",")]);
    }
    let bitrate = validate_bitrate(&args.bitrate)?;
    let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
    fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
    append_faststart_if_m4a(&mut cmd, &target.write_path, fmt);
    cmd.push(target.write_path.to_string_lossy().into_owned());

    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "speed").await?;

    let mut details = vec![format!("source: {}", input.display())];
    if let Some(f) = args.factor {
        details.push(format!("factor: {f:.3}x"));
    }
    if let Some(s) = args.pitch_semitones {
        details.push(format!("pitch_semitones: {s:+.2}"));
    }
    Ok(finish_audio_output(
        "Adjusted audio speed/pitch.",
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "speed",
        ctx,
    )
    .await)
}

async fn run_fade(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    let has_in = args.fade_in.is_some_and(|v| v > 0.0);
    let has_out = args.fade_out.is_some_and(|v| v > 0.0);
    if !has_in && !has_out {
        bail!("`fade` requires `fade_in` and/or `fade_out` (> 0 seconds).");
    }
    let curve = validate_curve(&args.curve)?;

    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "fade").await?;
    ensure_has_audio(&input, &probe)?;
    let filters = build_fade_filters(args.fade_in, args.fade_out, curve, probe.duration)?;

    let fmt = resolve_target_format(args, &input)?;
    let target = resolve_audio_output_target(args, &input, "fade", fmt, ctx)?;

    let mut cmd = base_ffmpeg_args();
    cmd.extend([
        "-i".to_string(),
        input.to_string_lossy().into_owned(),
        "-vn".to_string(),
        "-af".to_string(),
        filters.join(","),
    ]);
    let bitrate = validate_bitrate(&args.bitrate)?;
    let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
    fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
    append_faststart_if_m4a(&mut cmd, &target.write_path, fmt);
    cmd.push(target.write_path.to_string_lossy().into_owned());

    run_ffmpeg_to_target(&cmd, &target, timeout_secs, "fade").await?;

    let mut details = vec![
        format!("source: {}", input.display()),
        format!("curve: {curve}"),
    ];
    if let Some(fi) = args.fade_in.filter(|&v| v > 0.0) {
        details.push(format!("fade_in: {fi:.3}s"));
    }
    if let Some(fo) = args.fade_out.filter(|&v| v > 0.0) {
        details.push(format!("fade_out: {fo:.3}s"));
    }
    Ok(finish_audio_output(
        "Applied audio fade.",
        &details,
        &target.final_path,
        Some(&input),
        timeout_secs,
        "fade",
        ctx,
    )
    .await)
}

async fn run_silence(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    let mode = SilenceMode::parse(&args.silence_mode)?;
    let threshold_db = validate_range(
        "threshold_db",
        args.threshold_db.unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
        -90.0,
        0.0,
    )?;
    let min_duration = validate_range(
        "min_duration",
        args.min_duration.unwrap_or(DEFAULT_SILENCE_MIN_DURATION),
        0.01,
        60.0,
    )?;

    let input = resolve_audio_input(&args.audio, ctx)?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let probe = probe_video(&input, timeout_secs, "audio_ops", "silence").await?;
    ensure_has_audio(&input, &probe)?;

    match mode {
        SilenceMode::Detect => {
            let cmd = vec![
                "-hide_banner".to_string(),
                "-nostats".to_string(),
                "-i".to_string(),
                input.to_string_lossy().into_owned(),
                "-vn".to_string(),
                "-af".to_string(),
                format!("silencedetect=noise={threshold_db:.2}dB:d={min_duration:.4}"),
                "-f".to_string(),
                "null".to_string(),
                "-".to_string(),
            ];
            let output =
                run_media_process("ffmpeg", &cmd, timeout_secs, "audio_ops", "silence").await?;
            let stderr = String::from_utf8_lossy(&output.stderr);
            let intervals = parse_silence_intervals(&stderr);
            let mut out = String::new();
            let _ = writeln!(
                out,
                "Silence detection: {} (threshold={threshold_db:.1} dB, min_duration={min_duration:.2}s)",
                input.display()
            );
            if intervals.is_empty() {
                let _ = writeln!(out, "  No silence intervals detected.");
            } else {
                let _ = writeln!(out, "  Found {} interval(s):", intervals.len());
                for (i, iv) in intervals.iter().enumerate() {
                    match (iv.end, iv.duration) {
                        (Some(e), Some(d)) => {
                            let _ = writeln!(
                                out,
                                "  {}. {:.3}s -> {:.3}s ({:.3}s)",
                                i + 1,
                                iv.start,
                                e,
                                d
                            );
                        }
                        _ => {
                            let _ = writeln!(out, "  {}. {:.3}s -> end", i + 1, iv.start);
                        }
                    }
                }
            }
            Ok(out.trim_end().to_string())
        }
        SilenceMode::Trim => {
            let position = SilencePosition::parse(&args.position)?;
            let fmt = resolve_target_format(args, &input)?;
            let target = resolve_audio_output_target(args, &input, "trimmed_silence", fmt, ctx)?;
            let af = build_silence_trim_filter(threshold_db, min_duration, position);
            let mut cmd = base_ffmpeg_args();
            cmd.extend([
                "-i".to_string(),
                input.to_string_lossy().into_owned(),
                "-vn".to_string(),
                "-af".to_string(),
                af,
            ]);
            let bitrate = validate_bitrate(&args.bitrate)?;
            let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
            fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
            append_faststart_if_m4a(&mut cmd, &target.write_path, fmt);
            cmd.push(target.write_path.to_string_lossy().into_owned());

            run_ffmpeg_to_target(&cmd, &target, timeout_secs, "silence").await?;
            let pos_label = match position {
                SilencePosition::Both => "both",
                SilencePosition::Start => "start",
                SilencePosition::End => "end",
            };
            let details = vec![
                format!("source: {}", input.display()),
                format!(
                    "position: {pos_label}  threshold: {threshold_db:.1} dB  min_duration: {min_duration:.2}s"
                ),
            ];
            Ok(finish_audio_output(
                "Trimmed silence from audio.",
                &details,
                &target.final_path,
                Some(&input),
                timeout_secs,
                "silence",
                ctx,
            )
            .await)
        }
    }
}

async fn resolve_multi_inputs(
    raw_list: &[String],
    action: &str,
    ctx: &ToolContext,
) -> Result<Vec<PathBuf>> {
    if raw_list.len() < 2 {
        bail!("`{action}` requires at least 2 inputs in `audios=[...]`.");
    }
    if raw_list.len() > MAX_MULTI_INPUTS {
        bail!(
            "Too many inputs for `{action}` ({}; maximum is {MAX_MULTI_INPUTS}).",
            raw_list.len()
        );
    }
    let mut paths = Vec::with_capacity(raw_list.len());
    for raw in raw_list {
        paths.push(resolve_input_audio_local(raw, ctx)?);
    }
    Ok(paths)
}

fn resolve_multi_output_format(args: &AudioOpsArgs, first_input: &Path) -> Result<AudioFormat> {
    if !args.format.trim().is_empty() {
        return AudioFormat::parse(&args.format);
    }
    if !args.output.trim().is_empty()
        && let Some(fmt) = AudioFormat::from_path(Path::new(args.output.trim()))
    {
        return Ok(fmt);
    }
    Ok(AudioFormat::from_path(first_input).unwrap_or(AudioFormat::Wav))
}

async fn run_concat(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    if args.in_place {
        bail!("`in_place=true` is not supported for `concat`.");
    }
    let inputs = resolve_multi_inputs(&args.audios, "concat", ctx).await?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let mut probes = Vec::with_capacity(inputs.len());
    for path in &inputs {
        let p = probe_video(path, timeout_secs, "audio_ops", "concat").await?;
        ensure_has_audio(path, &p)?;
        probes.push(p);
    }
    let crossfade_ms = args.crossfade_ms.unwrap_or(0);
    let (filter_complex, sr, ch, eff_cf_ms) = build_concat_filter_complex(&probes, crossfade_ms)?;

    let fmt = resolve_multi_output_format(args, &inputs[0])?;
    let default_name = format!("concat_{}.{}", unique_timestamp_micros(), fmt.ext());
    let out_path = resolve_local_audio_output_path(&args.output, &default_name, ctx)?;

    let mut cmd = base_ffmpeg_args();
    for path in &inputs {
        cmd.push("-i".to_string());
        cmd.push(path.to_string_lossy().into_owned());
    }
    cmd.extend([
        "-filter_complex".to_string(),
        filter_complex,
        "-map".to_string(),
        "[aout]".to_string(),
    ]);
    let bitrate = validate_bitrate(&args.bitrate)?;
    let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
    fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
    append_faststart_if_m4a(&mut cmd, &out_path, fmt);
    cmd.push(out_path.to_string_lossy().into_owned());

    run_media_process("ffmpeg", &cmd, timeout_secs, "audio_ops", "concat").await?;
    let meta = fs::metadata(&out_path).with_context(|| {
        format!(
            "ffmpeg did not produce concatenated output '{}'",
            out_path.display()
        )
    })?;
    if meta.len() == 0 {
        bail!(
            "ffmpeg produced an empty concatenated audio file '{}'.",
            out_path.display()
        );
    }

    let mut details: Vec<String> = inputs
        .iter()
        .enumerate()
        .map(|(i, p)| format!("track {}: {}", i + 1, p.display()))
        .collect();
    details.push(format!(
        "crossfade: {eff_cf_ms:.1}ms  target: {sr} Hz, {ch}ch"
    ));

    Ok(finish_audio_output(
        &format!("Concatenated {} audio track(s).", inputs.len()),
        &details,
        &out_path,
        inputs.first().map(PathBuf::as_path),
        timeout_secs,
        "concat",
        ctx,
    )
    .await)
}

async fn run_mix(args: &AudioOpsArgs, ctx: &ToolContext) -> Result<String> {
    if args.in_place {
        bail!("`in_place=true` is not supported for `mix`.");
    }
    let inputs = resolve_multi_inputs(&args.audios, "mix", ctx).await?;
    let timeout_secs = args.timeout_secs.unwrap_or(DEFAULT_FFMPEG_TIMEOUT_SECS);
    let mut probes = Vec::with_capacity(inputs.len());
    for path in &inputs {
        let p = probe_video(path, timeout_secs, "audio_ops", "mix").await?;
        ensure_has_audio(path, &p)?;
        probes.push(p);
    }
    let duration_mode = MixDurationMode::parse(&args.duration_mode)?;
    let normalize_mix = args.normalize_mix.unwrap_or(true);
    let (filter_complex, sr, ch) =
        build_mix_filter_complex(&probes, &args.weights, duration_mode, normalize_mix)?;

    let fmt = resolve_multi_output_format(args, &inputs[0])?;
    let default_name = format!("mix_{}.{}", unique_timestamp_micros(), fmt.ext());
    let out_path = resolve_local_audio_output_path(&args.output, &default_name, ctx)?;

    let mut cmd = base_ffmpeg_args();
    for path in &inputs {
        cmd.push("-i".to_string());
        cmd.push(path.to_string_lossy().into_owned());
    }
    cmd.extend([
        "-filter_complex".to_string(),
        filter_complex,
        "-map".to_string(),
        "[aout]".to_string(),
    ]);
    let bitrate = validate_bitrate(&args.bitrate)?;
    let sample_fmt = SampleFmt::parse(&args.sample_fmt)?;
    fmt.append_codec_args(&mut cmd, bitrate.as_deref(), sample_fmt)?;
    append_faststart_if_m4a(&mut cmd, &out_path, fmt);
    cmd.push(out_path.to_string_lossy().into_owned());

    run_media_process("ffmpeg", &cmd, timeout_secs, "audio_ops", "mix").await?;
    let meta = fs::metadata(&out_path).with_context(|| {
        format!(
            "ffmpeg did not produce mixed output '{}'",
            out_path.display()
        )
    })?;
    if meta.len() == 0 {
        bail!(
            "ffmpeg produced an empty mixed audio file '{}'.",
            out_path.display()
        );
    }

    let mut details: Vec<String> = inputs
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if let Some(w) = args.weights.get(i) {
                format!("track {} (w={w:.2}): {}", i + 1, p.display())
            } else {
                format!("track {}: {}", i + 1, p.display())
            }
        })
        .collect();
    details.push(format!(
        "duration_mode: {}  normalize: {normalize_mix}  target: {sr} Hz, {ch}ch",
        duration_mode.as_str()
    ));

    Ok(finish_audio_output(
        &format!("Mixed {} audio track(s).", inputs.len()),
        &details,
        &out_path,
        inputs.first().map(PathBuf::as_path),
        timeout_secs,
        "mix",
        ctx,
    )
    .await)
}

// ── Tool trait impls ─────────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "audio_ops";
    const DESCRIPTION: &'static str = "Deterministic local audio manipulation via `ffmpeg`/`ffprobe` (offline, no GPU server). Actions: `info` (inspect codec, sample rate, channels, duration, bit rate, size; optional `loudness=true` for EBU R128 LUFS/LRA/true peak), `trim` (cut segment with `start`/`end`/`duration`; `mode=\"accurate\"` re-encode or `mode=\"fast\"` stream copy; optional `fade_in`/`fade_out`), `convert` (transcode to `wav`/`mp3`/`flac`/`aac`/`m4a`/`ogg`/`opus` with optional `sample_rate`/`channels`/`bitrate`/`sample_fmt`), `volume` (`gain_db` and/or `normalize=true` using two-pass `loudnorm` or `peak`), `speed` (pitch-preserved tempo `factor` in `0.1..=10.0` via `atempo` and/or `pitch_semitones` in `-24..=24`), `fade` (`fade_in`/`fade_out` with `curve`), `silence` (`silence_mode=\"trim\"` removes leading/trailing silence while preserving internal pauses, or `silence_mode=\"detect\"` reports silence intervals), `concat` (join 2+ tracks in `audios=[...]` with optional `crossfade_ms`), and `mix` (layer 2+ tracks in `audios=[...]` via `amix` with optional `weights` and `duration_mode`). Accepts audio paths, session selectors (`a#N`, `last_audio`, `last_edited_audio`, `last_attached_audio`), and video paths (reads their audio stream). Outputs default to a new non-destructive file in `audio_output_dir` and are tracked via `a#N` lineage handles.";
    const SUBACTIONS: &'static [&'static str] = &[
        "info", "trim", "convert", "volume", "speed", "fade", "silence", "concat", "mix",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("info");
    const PARAM_HINT: &'static str =
        "<info|trim|convert|volume|speed|fade|silence|concat|mix> [audio] [key=value ...]";
    const SHORT_SUMMARY: &'static str = "Inspect, trim, convert, normalize/gain, speed/pitch, fade, silence-trim/detect, concat, or mix local audio via ffmpeg/ffprobe.";
    type Args = AudioOpsArgs;

    fn positional_keys(token: &str, map: &Map<String, Value>) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map.get("action").and_then(Value::as_str).unwrap_or("info") {
            "concat" | "mix" => &["output"],
            _ => &["audio"],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("info");
        match action {
            "info" if args.get("loudness").and_then(Value::as_bool) == Some(true) => {
                Some("info (loudness)".to_string())
            }
            "convert" => args
                .get("format")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|f| format!("convert -> {f}"))
                .or_else(|| Some("convert".to_string())),
            "speed" => args
                .get("factor")
                .and_then(Value::as_f64)
                .map(|f| format!("speed ({f:.2}x)"))
                .or_else(|| Some("speed".to_string())),
            "silence" => {
                let mode = args
                    .get("silence_mode")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("trim");
                Some(format!("silence ({mode})"))
            }
            "concat" | "mix" => {
                let count = args
                    .get("audios")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                if count > 0 {
                    Some(format!("{action} ({count} tracks)"))
                } else {
                    Some(action.to_string())
                }
            }
            _ => Some(action.to_string()),
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            AudioOpsAction::Info => run_info(&args, ctx).await,
            AudioOpsAction::Trim => run_trim(&args, ctx).await,
            AudioOpsAction::Convert => run_convert(&args, ctx).await,
            AudioOpsAction::Volume => run_volume(&args, ctx).await,
            AudioOpsAction::Speed => run_speed(&args, ctx).await,
            AudioOpsAction::Fade => run_fade(&args, ctx).await,
            AudioOpsAction::Silence => run_silence(&args, ctx).await,
            AudioOpsAction::Concat => run_concat(&args, ctx).await,
            AudioOpsAction::Mix => run_mix(&args, ctx).await,
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{ComfyUiSettings, Config};
    use crate::tools::SessionToolState;
    use serde_json::json;

    fn sample_audio_probe(dur: f64, sr: u32, ch: u32) -> VideoProbeInfo {
        VideoProbeInfo {
            width: None,
            height: None,
            fps: None,
            avg_fps: None,
            r_fps: None,
            frame_count: None,
            duration: Some(dur),
            video_codec: None,
            pix_fmt: None,
            bit_rate: Some(192_000),
            format_name: Some("wav".to_string()),
            file_size: Some(1024),
            has_audio: true,
            audio_codec: Some("pcm_s16le".to_string()),
            audio_sample_rate: Some(sr),
            audio_channels: Some(ch),
        }
    }

    fn test_ctx(out_dir: &Path, session_id: &str) -> ToolContext {
        let config = Config {
            comfyui: ComfyUiSettings {
                audio_output_dir: out_dir.to_string_lossy().into_owned(),
                ..ComfyUiSettings::default()
            },
            ..Config::default()
        };
        ToolContext {
            root: dunce::canonicalize(out_dir).unwrap(),
            max_output_size: 8192,
            active_skill: None,
            session_id: Some(session_id.to_string()),
            session_tools: SessionToolState::default(),
            config,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[test]
    fn validates_formats_bitrates_and_sample_fmts() {
        assert_eq!(AudioFormat::parse("m4a").unwrap(), AudioFormat::Aac);
        assert_eq!(AudioFormat::parse("opus").unwrap(), AudioFormat::Opus);
        assert!(AudioFormat::parse("midi").is_err());

        assert_eq!(validate_bitrate("192k").unwrap().as_deref(), Some("192k"));
        assert_eq!(validate_bitrate("320").unwrap().as_deref(), Some("320k"));
        assert!(validate_bitrate("1k").is_err());
        assert!(validate_bitrate("abc").is_err());

        let mut args = Vec::new();
        AudioFormat::Wav
            .append_codec_args(&mut args, None, Some(SampleFmt::S24))
            .unwrap();
        assert_eq!(args, vec!["-c:a", "pcm_s24le"]);

        let mut flac_bad = Vec::new();
        assert!(
            AudioFormat::Flac
                .append_codec_args(&mut flac_bad, None, Some(SampleFmt::S24))
                .is_err()
        );
        let mut wav_br = Vec::new();
        assert!(
            AudioFormat::Wav
                .append_codec_args(&mut wav_br, Some("192k"), None)
                .is_err()
        );
    }

    #[test]
    fn builds_trim_convert_speed_and_silence_filters() {
        let probe = sample_audio_probe(10.0, 48_000, 2);
        let src = Path::new("/tmp/in.wav");
        let dst = Path::new("/tmp/out.m4a");

        let trim_args: AudioOpsArgs = serde_json::from_value(json!({
            "action": "trim",
            "start": 1.0,
            "duration": 4.0,
            "fade_in": 0.5,
            "fade_out": 0.5,
            "curve": "qsin"
        }))
        .unwrap();
        let cmd = build_trim_args(src, dst, &probe, &trim_args, AudioFormat::Aac).unwrap();
        assert!(cmd.contains(&"-ss".to_string()));
        assert!(cmd.contains(&"-t".to_string()));
        assert!(cmd.contains(&"-vn".to_string()));
        assert!(cmd.contains(&"+faststart".to_string()));
        assert!(
            cmd.iter()
                .any(|a| a.contains("afade=t=in:st=0:d=0.500000:curve=qsin")
                    && a.contains("afade=t=out:st=3.500000:d=0.500000:curve=qsin"))
        );

        let fast_fade: AudioOpsArgs = serde_json::from_value(json!({
            "action": "trim",
            "start": 1.0,
            "mode": "fast",
            "fade_in": 0.5
        }))
        .unwrap();
        assert!(build_trim_args(src, dst, &probe, &fast_fade, AudioFormat::Wav).is_err());

        let speed_filters = build_speed_filters(Some(4.0), None, 48_000).unwrap();
        assert_eq!(speed_filters, vec!["atempo=2.0,atempo=2.000000"]);

        let pitch_filters = build_speed_filters(None, Some(12.0), 44_100).unwrap();
        assert_eq!(pitch_filters[0], "asetrate=88200");
        assert_eq!(pitch_filters[1], "aresample=44100");
        assert_eq!(pitch_filters[2], "atempo=0.500000");

        let trim_both = build_silence_trim_filter(-45.0, 0.25, SilencePosition::Both);
        assert!(trim_both.contains(",areverse,"));
    }

    #[test]
    fn builds_concat_and_mix_filter_complex() {
        let p1 = sample_audio_probe(5.0, 44_100, 1);
        let p2 = sample_audio_probe(8.0, 48_000, 2);

        let (fc, sr, ch, cf) = build_concat_filter_complex(&[p1.clone(), p2.clone()], 0).unwrap();
        assert_eq!((sr, ch), (48_000, 2));
        assert_eq!(cf, 0.0);
        assert!(fc.contains("concat=n=2:v=0:a=1[aout]"), "{fc}");

        // Crossfade capped to half of shortest track (2500ms).
        let (fc_cf, _, _, cf_eff) =
            build_concat_filter_complex(&[p1.clone(), p2.clone()], 8_000).unwrap();
        assert!((cf_eff - 2500.0).abs() < 1e-6);
        assert!(fc_cf.contains("acrossfade=d=2.5000"), "{fc_cf}");

        let (mix_fc, _, _) =
            build_mix_filter_complex(&[p1, p2], &[1.0, 0.5], MixDurationMode::Shortest, false)
                .unwrap();
        assert!(
            mix_fc.contains(
                "amix=inputs=2:duration=shortest:normalize=0:weights=1.0000 0.5000[aout]"
            ),
            "{mix_fc}"
        );
    }

    #[test]
    fn parses_ebur128_loudnorm_volumedetect_and_silence_stderr() {
        let ebu = "\
[Parsed_ebur128_0] Summary:

  Integrated loudness:
    I:         -14.2 LUFS
    Threshold: -24.5 LUFS

  Loudness range:
    LRA:         6.8 LU

  True peak:
    Peak:       -1.1 dBFS
";
        assert_eq!(
            parse_ebur128_summary(ebu),
            Some((Some(-14.2), Some(6.8), Some(-1.1)))
        );

        let ln = r#"
[Parsed_loudnorm_0]
{
    "input_i" : "-18.42",
    "input_tp" : "-2.10",
    "input_lra" : "7.50",
    "input_thresh" : "-29.00",
    "output_i" : "-16.00",
    "target_offset" : "0.12"
}
"#;
        let parsed = parse_loudnorm_json(ln).unwrap();
        assert!((parsed.input_i - (-18.42)).abs() < 1e-6);
        assert!((parsed.target_offset - 0.12).abs() < 1e-6);

        let vd = "[Parsed_volumedetect_0] max_volume: -3.5 dB\n";
        assert!((parse_max_volume_db(vd).unwrap() - (-3.5)).abs() < 1e-6);

        let sil = "\
[silencedetect @ 0x0] silence_start: 0
[silencedetect @ 0x0] silence_end: 1.25 | silence_duration: 1.25
[silencedetect @ 0x0] silence_start: 4.5
";
        let ivs = parse_silence_intervals(sil);
        assert_eq!(ivs.len(), 2);
        assert_eq!(ivs[0].end, Some(1.25));
        assert_eq!(ivs[0].duration, Some(1.25));
        assert_eq!(ivs[1].end, None);
    }

    #[test]
    fn enforces_in_place_format_and_security_guards() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let inside_file = dir.path().join("track.wav");
        let outside_file = outside.path().join("ext.wav");
        fs::write(&inside_file, b"wav").unwrap();
        fs::write(&outside_file, b"wav").unwrap();
        let ctx = test_ctx(dir.path(), "sess-aops-guard");

        let convert_args: AudioOpsArgs = serde_json::from_value(json!({
            "action": "convert",
            "format": "mp3",
            "in_place": true
        }))
        .unwrap();
        assert!(
            resolve_audio_output_target(
                &convert_args,
                &inside_file,
                "conv",
                AudioFormat::Mp3,
                &ctx
            )
            .is_err()
        );

        let same_fmt: AudioOpsArgs = serde_json::from_value(json!({
            "action": "volume",
            "gain_db": 2.0,
            "in_place": true
        }))
        .unwrap();
        assert!(
            resolve_audio_output_target(&same_fmt, &outside_file, "vol", AudioFormat::Wav, &ctx)
                .is_err()
        );
        let ok =
            resolve_audio_output_target(&same_fmt, &inside_file, "vol", AudioFormat::Wav, &ctx)
                .unwrap();
        assert!(ok.is_temp_swap);
        assert_eq!(ok.final_path, inside_file);
        assert_ne!(ok.write_path, inside_file);
    }

    #[test]
    fn metadata_and_positional_keys_match_contract() {
        assert_eq!(Tool::NAME, "audio_ops");
        let map = Map::new();
        assert_eq!(Tool::positional_keys("trim", &map), &["action"]);
        let mut concat_map = Map::new();
        concat_map.insert("action".into(), json!("concat"));
        assert_eq!(Tool::positional_keys("out.wav", &concat_map), &["output"]);
        assert_eq!(
            Tool::header_label(&json!({ "action": "convert", "format": "flac" })).as_deref(),
            Some("convert -> flac")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "concat", "audios": ["a.wav", "b.wav"] }))
                .as_deref(),
            Some("concat (2 tracks)")
        );
    }
}
