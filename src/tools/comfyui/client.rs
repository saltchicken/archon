//! Shared ComfyUI HTTP client, media upload/download, polling, cancellation,
//! input-media resolution, and background job helpers used by `image_gen`,
//! `video_gen`, and `audio_gen`.

use crate::config::{ComfyUiSettings, same_origin_url};
use crate::engine::{BackgroundTaskSpec, EngineEvent, cancel_hook};
use crate::tools::{
    ToolContext,
    executor::progress::TOOL_PROGRESS_TX,
    executor::utils::http::{SsrfPolicy, build_pinned_client_with_headers, validate_public_url},
};
use anyhow::{Context, Result, bail};
use reqwest::header::{self, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Url};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(in crate::tools) const CLIENT_ID: &str = "archon";

// ── Output directory resolution ──────────────────────────────────────────────

fn resolve_media_output_dir(raw: &str, default_subdir: &str, workspace_root: &Path) -> PathBuf {
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        let expanded = crate::config::expand_tilde(trimmed);
        return if expanded.is_absolute() {
            expanded
        } else {
            workspace_root.join(expanded)
        };
    }
    let base = dirs::cache_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("archon").join(default_subdir)
}

/// Resolve the image output directory from ComfyUI settings.
///
/// If `output_dir` is set and non-empty, expand `~/...` and `$VAR` references;
/// relative paths are anchored against `workspace_root` so output paths remain
/// consistent across `/cd` workspace switches and inline TUI image rendering.
/// Otherwise, fall back to `$XDG_CACHE_HOME/archon/images` (via
/// `dirs::cache_dir()`), `~/.cache/archon/images`, or
/// `std::env::temp_dir()/archon/images` as a last resort.
pub(crate) fn resolve_image_output_dir(
    settings: &ComfyUiSettings,
    workspace_root: &Path,
) -> PathBuf {
    resolve_media_output_dir(&settings.output_dir, "images", workspace_root)
}

/// Resolve the video output directory from ComfyUI settings.
///
/// Mirrors [`resolve_image_output_dir`], falling back to
/// `$XDG_CACHE_HOME/archon/videos` (or `~/.cache/archon/videos`).
pub(crate) fn resolve_video_output_dir(
    settings: &ComfyUiSettings,
    workspace_root: &Path,
) -> PathBuf {
    resolve_media_output_dir(&settings.video_output_dir, "videos", workspace_root)
}

/// Resolve the audio output directory from ComfyUI settings.
///
/// Mirrors [`resolve_image_output_dir`], falling back to
/// `$XDG_CACHE_HOME/archon/audio` (or `~/.cache/archon/audio`).
pub(crate) fn resolve_audio_output_dir(
    settings: &ComfyUiSettings,
    workspace_root: &Path,
) -> PathBuf {
    resolve_media_output_dir(&settings.audio_output_dir, "audio", workspace_root)
}

/// Resolve the temporary working directory for Archon media intermediates.
///
/// Uses `$XDG_CACHE_HOME/archon/tmp` (via `dirs::cache_dir()`), falling back
/// to `~/.cache/archon/tmp` or `std::env::temp_dir()/archon/tmp`.
pub(crate) fn resolve_media_temp_dir() -> PathBuf {
    let base = dirs::cache_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("archon").join("tmp")
}

/// Create a unique, auto-cleaned temporary directory inside
/// [`resolve_media_temp_dir`] (i.e. `~/.cache/archon/tmp/<prefix>...`).
pub(crate) fn create_media_temp_dir(prefix: &str) -> Result<tempfile::TempDir> {
    let root = resolve_media_temp_dir();
    std::fs::create_dir_all(&root).with_context(|| {
        format!(
            "Cannot create media temp root directory '{}'",
            root.display()
        )
    })?;
    tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(&root)
        .with_context(|| {
            format!(
                "Cannot create temporary directory inside '{}'",
                root.display()
            )
        })
}

// ── Shared LoRA types ────────────────────────────────────────────────────────

/// A single LoRA to stack in a ComfyUI workflow (multi-LoRA support).
///
/// Multiple entries are chained in order (`LoraLoaderModelOnly` → next), and
/// each entry's optional `trigger` phrase is appended to the prompt.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoraSpec {
    /// LoRA filename (e.g. `krea2/characters/char_meriel.safetensors`).
    pub name: String,
    /// LoRA model strength (default depends on the workflow when omitted).
    #[serde(default)]
    pub strength: Option<f64>,
    /// Trigger phrase appended to the prompt for this LoRA (optional).
    #[serde(default)]
    pub trigger: String,
}

/// A fully-resolved LoRA entry ready for graph construction.
#[derive(Debug, Clone)]
pub(in crate::tools) struct ResolvedLora {
    pub name: String,
    pub strength: f64,
    pub trigger: String,
}

// ── Shared output media types ────────────────────────────────────────────────

/// Optional media metadata reported by ComfyUI nodes (e.g. `SaveVideo`).
#[derive(Debug, Clone, Default, PartialEq)]
pub(in crate::tools) struct MediaMetadata {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fps: Option<f64>,
    pub duration: Option<f64>,
    pub frame_count: Option<u32>,
}

/// A single output entry extracted from ComfyUI `/history/{prompt_id}`.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::tools) struct OutputItem {
    pub node_id: String,
    pub filename: String,
    pub subfolder: String,
    pub typ: String,
    pub metadata: Option<MediaMetadata>,
}

/// A single generated image or video plus where (if anywhere) it was saved locally.
#[derive(Debug, Clone)]
pub(in crate::tools) struct SavedMedia {
    pub node_id: String,
    pub filename: String,
    pub subfolder: String,
    pub typ: String,
    /// Path in the configured output directory if the bytes were downloaded and
    /// written; `None` when the download failed (fall back to the ComfyUI `/view` URL).
    pub local_path: Option<PathBuf>,
    /// Human-readable reason the local download failed (set only when
    /// `local_path` is `None`) so the result can tell the user *why* instead of
    /// a generic "could not download" line.
    pub download_error: Option<String>,
    /// Optional metadata reported by ComfyUI (e.g. video duration, fps, dimensions).
    pub metadata: Option<MediaMetadata>,
    /// Assigned 1-based handle in the active session's `SessionImageRegistry`,
    /// populated when this output is registered as a session image.
    pub registry_id: Option<u64>,
}

// ── Aspect ratio / dimension helpers ─────────────────────────────────────────

/// Bounds on accepted aspect ratios so extreme inputs like `"1e-308"` or
/// `"1000:1"` cannot overflow or produce degenerate pixel dimensions.
const MIN_ASPECT_RATIO: f64 = 1.0 / 64.0;
const MAX_ASPECT_RATIO: f64 = 64.0;

/// Parse an aspect-ratio spec into a `width / height` ratio.
///
/// Accepts `"16:9"`, `"4:3"`, `"1:1"`, `"21:9"` (also `"16x9"` / `"16-9"`), or a
/// bare number like `"1.78"`. Returns `None` when the value is blank, non-finite,
/// non-positive, out of bounds (`1:64..=64:1`), or otherwise invalid.
pub(in crate::tools) fn parse_aspect_ratio(value: &str) -> Option<f64> {
    let s = value.trim();
    if s.is_empty() {
        return None;
    }
    // Parse bare numeric strings before scanning separators so values like
    // `"1e-308"` or `"-1.78"` are not split on `'-'`.
    if let Ok(r) = s.parse::<f64>() {
        return (r.is_finite() && (MIN_ASPECT_RATIO..=MAX_ASPECT_RATIO).contains(&r)).then_some(r);
    }
    for sep in [':', 'x', 'X', '-'] {
        if let Some(idx) = s.find(sep) {
            let (a, b) = (&s[..idx], &s[idx + sep.len_utf8()..]);
            let a: f64 = a.trim().parse().ok()?;
            let b: f64 = b.trim().parse().ok()?;
            if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
                return None;
            }
            let ratio = a / b;
            return (ratio.is_finite() && (MIN_ASPECT_RATIO..=MAX_ASPECT_RATIO).contains(&ratio))
                .then_some(ratio);
        }
    }
    None
}

/// Snap a pixel dimension to the nearest multiple of `multiple` (VAE-friendly),
/// clamped to at least `multiple`.
pub(in crate::tools) fn snap_dim(value: f64, multiple: u32) -> u32 {
    let m = multiple as f64;
    let snapped = (value / m).round() * m;
    (snapped as u32).max(multiple)
}

/// Cap downloaded bytes when probing a server-side input image's dimensions.
const MAX_PROBE_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Ignore tiny aspect-ratio rounding trims (<= 1.5%, such as snapping true 16:9
/// `1920×1080` to ×32 `1376×768`, which trims ~0.78% vertically) when deciding
/// whether to emit a user-facing crop/reframe note.
const CROP_NOTE_THRESHOLD: f64 = 0.015;

/// How a tool handles an input image whose aspect ratio differs from the
/// predetermined target canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tools) enum AspectMismatchMode {
    /// Pixel-aligned scaling (`img2img`, `img2vid` keyframes): cover-scales
    /// with Lanczos-3 and center-crops so aspect ratio is never skewed.
    CenterCrop,
    /// Visual-conditioning edit (`image_gen edit` / Qwen Image 2.1): passes
    /// `<image1>` uncropped into the encoder while sampling onto a target
    /// `EmptyLatentImage`, so the model reframes/crops/extends without skewing.
    Reframe,
}

/// Decision for how to scale a single input image to a predetermined target
/// canvas without skewing its aspect ratio.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::tools) struct ResizePlan {
    /// `false` only when probed dimensions already match `(dst_w, dst_h)`
    /// exactly — callers bypass the resize node completely for zero loss.
    pub needs_resize: bool,
    /// User-facing note emitted when a meaningful aspect-ratio mismatch
    /// (`> CROP_NOTE_THRESHOLD`) will require center-cropping or reframing.
    pub crop_note: Option<String>,
}

/// Plan whether an input image needs scaling and whether a meaningful crop or
/// reframe note should be shown to the user.
pub(in crate::tools) fn compute_resize_plan(
    src: Option<(u32, u32)>,
    dst: (u32, u32),
    label: &str,
    mode: AspectMismatchMode,
) -> ResizePlan {
    let (dw, dh) = dst;
    let Some((sw, sh)) = src else {
        return ResizePlan {
            needs_resize: true,
            crop_note: None,
        };
    };
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return ResizePlan {
            needs_resize: true,
            crop_note: None,
        };
    }
    if sw == dw && sh == dh {
        return ResizePlan {
            needs_resize: false,
            crop_note: None,
        };
    }

    let src_ratio = sw as f64 / sh as f64;
    let dst_ratio = dw as f64 / dh as f64;
    let (trim_frac, axis_desc, edges_desc) = if src_ratio > dst_ratio {
        (1.0 - dst_ratio / src_ratio, "width", "left/right edges")
    } else {
        (1.0 - src_ratio / dst_ratio, "height", "top/bottom edges")
    };

    let crop_note = if trim_frac > CROP_NOTE_THRESHOLD {
        let pct = (trim_frac * 100.0).round().max(1.0) as u32;
        Some(match mode {
            AspectMismatchMode::CenterCrop => format!(
                "{label} ({sw}x{sh}) aspect ratio differs from target {dw}x{dh}; center-cropping ~{pct}% of {axis_desc} ({edges_desc}) without skewing."
            ),
            AspectMismatchMode::Reframe => format!(
                "{label} ({sw}x{sh}) aspect ratio differs from target {dw}x{dh} (~{pct}% {axis_desc} delta); canvas is passed uncropped to Qwen Image 2.1, which will reframe to fit {dw}x{dh} without skewing."
            ),
        })
    } else {
        None
    };

    ResizePlan {
        needs_resize: true,
        crop_note,
    }
}

/// Read an image's display pixel dimensions, applying EXIF orientation so
/// rotated portrait JPEGs/WebPs/TIFFs swap width and height (matching
/// ComfyUI's `LoadImage` transpose).
pub(in crate::tools) fn read_image_dims_with_orientation<R: std::io::BufRead + std::io::Seek>(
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

pub(in crate::tools) async fn probe_local_image_dims(path: &Path) -> Option<(u32, u32)> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let file = std::fs::File::open(path).ok()?;
        read_image_dims_with_orientation(std::io::BufReader::new(file))
    })
    .await
    .ok()?
}

pub(in crate::tools) async fn probe_server_image_dims(
    client: &Client,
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

/// Probe display pixel dimensions of an [`InputImageSource`] (local file or
/// ComfyUI server-side `input/` image) without mutating or re-encoding it.
pub(in crate::tools) async fn probe_input_image_dims(
    client: &Client,
    base: &Url,
    source: &InputImageSource,
) -> Option<(u32, u32)> {
    match source {
        InputImageSource::LocalUpload(path) => probe_local_image_dims(path).await,
        InputImageSource::ServerFilename(name) => probe_server_image_dims(client, base, name).await,
    }
}

/// Insert a core ComfyUI `ImageScale` node using Lanczos-3 resampling and
/// center-cropping so images are scaled to `(width, height)` with minimal
/// quality loss and zero aspect-ratio skew.
pub(in crate::tools) fn insert_lanczos_center_scale<F>(
    graph: &mut serde_json::Map<String, Value>,
    new_id: &mut F,
    image_in: Value,
    width: u32,
    height: u32,
) -> String
where
    F: FnMut() -> String,
{
    let id = new_id();
    graph.insert(
        id.clone(),
        json!({
            "class_type": "ImageScale",
            "inputs": {
                "image": image_in,
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center"
            }
        }),
    );
    id
}

// ── HTTP helpers ─────────────────────────────────────────────────────────────

/// Resolved per-call ComfyUI timeout and polling cadence.
#[derive(Clone, Copy, Debug)]
pub(in crate::tools) struct ComfyTimeouts {
    pub request_secs: u64,
    pub download_secs: u64,
    pub poll_secs: u64,
    pub poll_interval_ms: u64,
}

impl ComfyTimeouts {
    pub(in crate::tools) fn for_images(
        timeout_secs: Option<u64>,
        settings: &ComfyUiSettings,
    ) -> Self {
        let request_secs = settings.resolved_request_timeout_secs();
        let poll_secs = timeout_secs
            .filter(|&t| t > 0)
            .unwrap_or_else(|| settings.resolved_poll_timeout_secs());
        Self {
            request_secs,
            download_secs: request_secs,
            poll_secs,
            poll_interval_ms: settings.resolved_poll_interval_ms(),
        }
    }

    pub(in crate::tools) fn for_videos(
        timeout_secs: Option<u64>,
        settings: &ComfyUiSettings,
    ) -> Self {
        let request_secs = settings.resolved_request_timeout_secs();
        let poll_secs = timeout_secs
            .filter(|&t| t > 0)
            .unwrap_or_else(|| settings.resolved_video_poll_timeout_secs());
        Self {
            request_secs,
            // Videos can be tens of megabytes; allow at least 120s for `/view` transfer.
            download_secs: request_secs.max(120),
            poll_secs,
            poll_interval_ms: settings.resolved_poll_interval_ms(),
        }
    }

    pub(in crate::tools) fn for_audio(
        timeout_secs: Option<u64>,
        settings: &ComfyUiSettings,
    ) -> Self {
        let request_secs = settings.resolved_request_timeout_secs();
        let poll_secs = timeout_secs
            .filter(|&t| t > 0)
            .unwrap_or_else(|| settings.resolved_audio_poll_timeout_secs());
        Self {
            request_secs,
            // Lossless FLAC tracks can be tens of megabytes; allow at least 120s for `/view`.
            download_secs: request_secs.max(120),
            poll_secs,
            poll_interval_ms: settings.resolved_poll_interval_ms(),
        }
    }
}

/// Resolve the ComfyUI server base URL from an optional per-call override or
/// `[comfyui] server_url` in config.
pub(in crate::tools) fn resolve_server_url<'a>(
    arg_url: &'a str,
    settings: &'a ComfyUiSettings,
) -> &'a str {
    let trimmed = arg_url.trim();
    if trimmed.is_empty() {
        settings.resolved_server_url()
    } else {
        trimmed
    }
}

/// Returns `true` when `a` and `b` share the same scheme, host, and effective port.
pub(in crate::tools) fn same_origin(a: &Url, b: &Url) -> bool {
    same_origin_url(a, b)
}

/// Build default HTTP headers (custom headers + optional Bearer token) from
/// `[comfyui]` settings. Blank header values are ignored so a placeholder
/// like `Authorization = ""` does not suppress `api_key`. Error messages
/// intentionally omit header/key values.
pub(in crate::tools) fn build_comfy_headers(settings: &ComfyUiSettings) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    let mut has_auth = false;

    for (raw_name, raw_value) in &settings.headers {
        let name = raw_name.trim();
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .with_context(|| format!("Invalid header name in comfyui.headers: '{name}'"))?;
        let val = raw_value.trim();
        if val.is_empty() {
            continue;
        }
        let mut header_value = HeaderValue::from_str(val)
            .with_context(|| format!("Invalid header value in comfyui.headers for '{name}'"))?;
        header_value.set_sensitive(true);
        if header_name == header::AUTHORIZATION {
            has_auth = true;
        }
        headers.insert(header_name, header_value);
    }

    if !has_auth && let Some(api_key) = settings.resolve_api_key() {
        let mut auth_val = HeaderValue::from_str(&format!("Bearer {api_key}"))
            .context("Invalid comfyui.api_key value for Authorization header")?;
        auth_val.set_sensitive(true);
        headers.insert(header::AUTHORIZATION, auth_val);
    }

    Ok(headers)
}

/// Compute the effective SSRF policy for ComfyUI requests.
///
/// `comfyui.allow_private = true` permits private/loopback/Tailscale addresses
/// only for the configured ComfyUI origin (not arbitrary per-call `server_url`
/// overrides), avoiding widening SSRF exposure beyond the configured server.
fn comfy_ssrf_policy(ctx: &ToolContext, is_configured_origin: bool) -> SsrfPolicy {
    if ctx.config.comfyui.allow_private && is_configured_origin {
        SsrfPolicy::from_config(true, &[])
    } else {
        SsrfPolicy::from_config(
            ctx.config.app.http_allow_private,
            &ctx.config.app.http_allowed_cidrs,
        )
    }
}

/// Resolve the ComfyUI base URL and build an SSRF-checked, IP-pinned client.
pub(in crate::tools) async fn build_client(
    server_url: &str,
    ctx: &ToolContext,
) -> Result<(Client, Url)> {
    let settings = &ctx.config.comfyui;
    let base_raw = resolve_server_url(server_url, settings);
    let mut base = Url::parse(base_raw)
        .with_context(|| format!("Invalid ComfyUI server URL: '{base_raw}'"))?;
    // Ensure the base path ends with '/' so that `Url::join("prompt")` appends
    // rather than replacing the last segment (e.g. `http://host/comfyui/prompt`
    // instead of `http://host/prompt`).
    if !base.path().ends_with('/') {
        base.set_path(&format!("{}/", base.path().trim_end_matches('/')));
    }
    // Scope both `comfyui.allow_private` and configured credentials/headers to
    // the configured ComfyUI origin so a per-call `server_url` override cannot
    // reach unintended private hosts or leak secrets to another server.
    let is_configured_origin = server_url.trim().is_empty()
        || Url::parse(settings.resolved_server_url())
            .ok()
            .is_some_and(|configured| same_origin(&base, &configured));
    let policy = comfy_ssrf_policy(ctx, is_configured_origin);
    let addrs = validate_public_url(&base, &policy)
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "ComfyUI server '{base}' is not reachable: {e}. For a local or private-network server, configure `server_url` and `allow_private = true` under `[comfyui]` (or add its CIDR to `app.http_allowed_cidrs`) in your config."
            )
        })?;
    let default_headers = if is_configured_origin {
        build_comfy_headers(settings)?
    } else {
        HeaderMap::new()
    };
    let client = build_pinned_client_with_headers(&base, &addrs, default_headers)?;
    Ok((client, base))
}

/// Build a ComfyUI API endpoint URL under the `/api/` prefix (e.g.
/// `api_url(&base, "prompt")` → `http://host:8188/api/prompt`).
///
/// ComfyUI v0.50.0 deprecated unprefixed API routes in favor of `/api/*`.
pub(in crate::tools) fn api_url(base: &Url, path: &str) -> Result<Url> {
    let trimmed = path.trim_start_matches('/');
    base.join(&format!("api/{trimmed}"))
        .with_context(|| format!("Failed to build ComfyUI /api/{trimmed} URL"))
}

/// Produce a pseudo-random seed from wall-clock nanos mixed with the process id.
/// Sufficient entropy for generation seeds without pulling in `rand`.
pub(in crate::tools) fn random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0) as u64;
    nanos ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Emit a live progress event to the UI so long generations don't look frozen.
///
/// No-ops when no task-local progress channel is scoped (e.g. in tests or when
/// run outside an engine-spawned tool task), mirroring `subagent::emit_progress`.
pub(in crate::tools) fn emit_progress(summary: String) {
    let _ = TOOL_PROGRESS_TX.try_with(|tx| {
        let _ = tx.send(EngineEvent::ToolStarted {
            summary,
            label: None,
        });
    });
}

/// Upload a local image file to ComfyUI's `/upload/image` endpoint and return
/// the server-side filename that can be referenced in a `LoadImage` node.
pub(in crate::tools) async fn upload_image(
    client: &Client,
    base: &Url,
    local_path: &Path,
    request_timeout_secs: u64,
) -> Result<String> {
    let url = api_url(base, "upload/image")?;
    let form = reqwest::multipart::Form::new()
        .file("image", local_path)
        .await
        .with_context(|| format!("Failed to read local media file: {}", local_path.display()))?;
    let resp = client
        .post(url)
        .multipart(form)
        .timeout(Duration::from_secs(request_timeout_secs))
        .send()
        .await
        .with_context(|| "Failed to POST file to ComfyUI /upload/image")?;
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

/// Upload in-memory PNG bytes to ComfyUI's `/upload/image` endpoint and return
/// the server-side filename (used for prepared inpaint crops and refined masks
/// without leaking temporary files on disk).
pub(in crate::tools) async fn upload_image_png_bytes(
    client: &Client,
    base: &Url,
    filename: &str,
    bytes: Vec<u8>,
    request_timeout_secs: u64,
) -> Result<String> {
    let url = api_url(base, "upload/image")?;
    let part = reqwest::multipart::Part::bytes(bytes)
        .file_name(filename.to_string())
        .mime_str("image/png")
        .context("Failed to build multipart PNG part")?;
    let form = reqwest::multipart::Form::new().part("image", part);
    let resp = client
        .post(url)
        .multipart(form)
        .timeout(Duration::from_secs(request_timeout_secs))
        .send()
        .await
        .with_context(|| "Failed to POST PNG bytes to ComfyUI /upload/image")?;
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

/// Best-effort check for whether a ComfyUI node class exists on the target
/// server via `GET /api/object_info/{node_name}`. Returns `false` on HTTP
/// errors, timeouts, or unrecognized schemas so workflows can degrade cleanly.
pub(in crate::tools) async fn check_comfy_node_exists(
    client: &Client,
    base: &Url,
    node_name: &str,
    timeout_secs: u64,
) -> bool {
    let Ok(url) = api_url(base, &format!("object_info/{node_name}")) else {
        return false;
    };
    let Ok(resp) = client
        .get(url)
        .timeout(Duration::from_secs(timeout_secs.min(5)))
        .send()
        .await
    else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(text) = resp.text().await else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    parsed.get(node_name).is_some_and(Value::is_object)
}

/// Download raw bytes of a ComfyUI server-side `input/` image (e.g. when a
/// caller passes a bare server filename to `inpaint`).
pub(in crate::tools) async fn download_server_input_image_bytes(
    client: &Client,
    base: &Url,
    server_name: &str,
    timeout_secs: u64,
) -> Result<Vec<u8>> {
    let (subfolder, filename) = server_name
        .rsplit_once(['/', '\\'])
        .unwrap_or(("", server_name));
    let url = view_url(base, filename, subfolder, "input");
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .with_context(|| format!("Failed to fetch ComfyUI input image '{server_name}'"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("ComfyUI /view (type=input) returned HTTP {status} for '{server_name}'");
    }
    let bytes = resp
        .bytes()
        .await
        .with_context(|| format!("Failed to read body for ComfyUI input image '{server_name}'"))?;
    if bytes.is_empty() {
        bail!("ComfyUI /view (type=input) returned an empty body for '{server_name}'");
    }
    Ok(bytes.to_vec())
}

/// Extract the most informative human-readable error message from a ComfyUI
/// `/history` status object. Prefers the `execution_error` entry's
/// `exception_message` (e.g. "Model not found: ..."), falling back to the raw
/// JSON so no diagnostic detail is lost when the shape is unexpected.
pub(in crate::tools) fn comfy_status_error_detail(status: &Value) -> String {
    if let Some(messages) = status.get("messages").and_then(Value::as_array) {
        // Scan newest-first so the terminal error wins over earlier lifecycle events.
        for msg in messages.iter().rev() {
            if msg.get(0).and_then(Value::as_str) == Some("execution_error")
                && let Some(detail) = msg
                    .get(1)
                    .and_then(|v| v.get("exception_message"))
                    .and_then(Value::as_str)
            {
                return detail.to_string();
            }
        }
    }
    status.to_string()
}

/// Submit a workflow graph to ComfyUI's `/prompt` endpoint and return the
/// assigned `prompt_id`.
///
/// Running submission synchronously before handing off polling ensures that
/// connectivity, SSRF, and ComfyUI validation errors fail fast as direct tool
/// errors even for backgrounded generations.
pub(in crate::tools) async fn submit_prompt(
    client: &Client,
    base: &Url,
    graph: Value,
    request_timeout_secs: u64,
) -> Result<String> {
    let prompt_url = api_url(base, "prompt")?;
    let body = json!({ "prompt": graph, "client_id": CLIENT_ID }).to_string();
    let resp = client
        .post(prompt_url)
        .body(body)
        .timeout(Duration::from_secs(request_timeout_secs))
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
    parsed
        .get("prompt_id")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| anyhow::anyhow!("ComfyUI /prompt response missing 'prompt_id': {text}"))
}

/// Pull output items from a ComfyUI `/history` `outputs` object across the
/// given array field names (e.g. `&["images"]` for images, or
/// `&["images", "videos", "gifs"]` for video nodes).
pub(in crate::tools) fn extract_outputs(outputs: &Value, keys: &[&str]) -> Vec<OutputItem> {
    let mut out = Vec::new();
    let Some(nodes) = outputs.as_object() else {
        return out;
    };
    for (node_id, node) in nodes {
        for &key in keys {
            if let Some(items) = node.get(key).and_then(Value::as_array) {
                for item in items {
                    let filename = item
                        .get("filename")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if filename.is_empty() {
                        continue;
                    }
                    let subfolder = item
                        .get("subfolder")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let typ = item
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("output")
                        .to_string();
                    let metadata = item.get("metadata").and_then(|m| {
                        let meta = MediaMetadata {
                            width: m.get("width").and_then(Value::as_u64).map(|v| v as u32),
                            height: m.get("height").and_then(Value::as_u64).map(|v| v as u32),
                            fps: m.get("fps").and_then(Value::as_f64),
                            duration: m.get("duration").and_then(Value::as_f64),
                            frame_count: m
                                .get("frame_count")
                                .and_then(Value::as_u64)
                                .map(|v| v as u32),
                        };
                        (meta.width.is_some()
                            || meta.height.is_some()
                            || meta.fps.is_some()
                            || meta.duration.is_some()
                            || meta.frame_count.is_some())
                        .then_some(meta)
                    });
                    out.push(OutputItem {
                        node_id: node_id.clone(),
                        filename: filename.to_string(),
                        subfolder,
                        typ,
                        metadata,
                    });
                }
            }
        }
    }
    out
}

/// Find the node ID of the first node with `class_type` in a ComfyUI prompt graph.
///
/// Used by `image_gen`, `video_gen`, and `audio_gen` to pass the exact `Save*`
/// node ID into [`SubmitSpec::output_node_id`] so UI previews emitted by loader
/// nodes (`LoadVideo`, `LoadAudio`, `LoadImage`, `LoadImageMask`) are never
/// confused with generated outputs.
pub(in crate::tools) fn find_node_id_by_class(graph: &Value, class_type: &str) -> Option<String> {
    let nodes = graph.as_object()?;
    nodes.iter().find_map(|(id, node)| {
        node.get("class_type")
            .and_then(Value::as_str)
            .filter(|ct| *ct == class_type)
            .map(|_| id.clone())
    })
}

/// Select generated media outputs from a ComfyUI `/history` `outputs` object.
///
/// 1. Always excludes items with `type == "input"` (those are uploaded input
///    files echoed by loader nodes such as `LoadVideo`, `LoadAudio`, or
///    `LoadImage`, never generated outputs).
/// 2. When `output_node_id` is `Some(target_id)`, returns only items emitted by
///    that exact save node when present. If the target node has not emitted
///    anything yet and `allow_fallback` is `false` (the prompt's `status`
///    reports `completed: false`), returns an empty vec so polling continues.
/// 3. Otherwise (when `output_node_id` is `None`, or when `allow_fallback` is
///    `true` and `target_id` is absent from `outputs`), falls back to all
///    non-`"input"` items, preferring `type == "output"` over `"temp"` previews
///    whenever any `"output"` item is present.
pub(in crate::tools) fn select_generated_outputs(
    outputs: &Value,
    keys: &[&str],
    output_node_id: Option<&str>,
    allow_fallback: bool,
) -> Vec<OutputItem> {
    let all: Vec<OutputItem> = extract_outputs(outputs, keys)
        .into_iter()
        .filter(|item| !item.typ.eq_ignore_ascii_case("input"))
        .collect();
    if all.is_empty() {
        return all;
    }

    if let Some(target_id) = output_node_id {
        let matched: Vec<OutputItem> = all
            .iter()
            .filter(|item| item.node_id == target_id)
            .cloned()
            .collect();
        if !matched.is_empty() {
            return matched;
        }
        if !allow_fallback {
            return Vec::new();
        }
    }

    let persisted: Vec<OutputItem> = all
        .iter()
        .filter(|item| item.typ.eq_ignore_ascii_case("output"))
        .cloned()
        .collect();
    if !persisted.is_empty() {
        persisted
    } else {
        all
    }
}

/// Combined media + text outputs returned from a completed ComfyUI `/history`
/// poll (e.g. `SaveAudioAdvanced` audio files plus `PreviewAny` text nodes such
/// as SheetSage2 ABC notation or YuE2 generated duration).
#[derive(Debug, Default)]
pub(in crate::tools) struct PollResult {
    pub media: Vec<SavedMedia>,
    pub texts: HashMap<String, Vec<String>>,
}

/// Extract text UI outputs (`"text": [...]`) emitted by nodes such as
/// `PreviewAny` from a ComfyUI `/history` `outputs` object.
pub(in crate::tools) fn extract_text_outputs(outputs: &Value) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    let Some(nodes) = outputs.as_object() else {
        return out;
    };
    for (node_id, node) in nodes {
        if let Some(items) = node.get("text").and_then(Value::as_array) {
            let texts: Vec<String> = items
                .iter()
                .filter_map(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    Value::Bool(b) => Some(b.to_string()),
                    _ => None,
                })
                .collect();
            if !texts.is_empty() {
                out.insert(node_id.clone(), texts);
            }
        }
    }
    out
}

/// Poll ComfyUI `/history/{prompt_id}` until the generation finishes (or times
/// out), then download all matched media outputs and return them together with
/// any `PreviewAny`-style text outputs.
///
/// When `output_keys` is empty (text-only workflows such as SheetSage2
/// transcription), polling finishes as soon as any text output appears or
/// `status.completed == true`.
#[allow(clippy::too_many_arguments)]
pub(in crate::tools) async fn poll_history_and_download<F>(
    client: &Client,
    base: &Url,
    prompt_id: &str,
    timeouts: ComfyTimeouts,
    output_dir: &Path,
    output_keys: &[&str],
    output_node_id: Option<&str>,
    media_noun: &str,
    mut on_progress: F,
) -> Result<PollResult>
where
    F: FnMut(String),
{
    let history_url = api_url(base, &format!("history/{prompt_id}"))?;
    let deadline = Instant::now() + Duration::from_secs(timeouts.poll_secs);
    let started = Instant::now();
    let mut last_emitted_secs: u64 = 0;
    loop {
        let resp = client
            .get(history_url.clone())
            .timeout(Duration::from_secs(timeouts.request_secs))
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
        if let Some(entry) = hist.get(prompt_id) {
            // Surface a hard failure early instead of polling to the deadline.
            if let Some(status_str) = entry
                .get("status")
                .and_then(|s| s.get("status_str"))
                .and_then(Value::as_str)
                && (status_str == "error" || status_str == "failure")
            {
                let detail = match entry.get("status") {
                    Some(s) => comfy_status_error_detail(s),
                    None => String::new(),
                };
                bail!("ComfyUI generation failed (prompt_id={prompt_id}): {detail}");
            }
            let has_status = entry.get("status").is_some();
            let completed = entry
                .get("status")
                .and_then(|s| s.get("completed"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(outputs) = entry.get("outputs") {
                let texts = extract_text_outputs(outputs);
                if output_keys.is_empty() {
                    if !texts.is_empty() || completed {
                        return Ok(PollResult {
                            media: Vec::new(),
                            texts,
                        });
                    }
                } else {
                    let items = select_generated_outputs(
                        outputs,
                        output_keys,
                        output_node_id,
                        completed || !has_status,
                    );
                    if !items.is_empty() {
                        let mut saved: Vec<SavedMedia> = Vec::with_capacity(items.len());
                        for item in items {
                            match download_and_save(
                                client,
                                base,
                                &item.filename,
                                &item.subfolder,
                                &item.typ,
                                output_dir,
                                timeouts.download_secs,
                            )
                            .await
                            {
                                Ok(path) => saved.push(SavedMedia {
                                    node_id: item.node_id,
                                    filename: item.filename,
                                    subfolder: item.subfolder,
                                    typ: item.typ,
                                    local_path: Some(path),
                                    download_error: None,
                                    metadata: item.metadata,
                                    registry_id: None,
                                }),
                                Err(e) => saved.push(SavedMedia {
                                    node_id: item.node_id,
                                    filename: item.filename,
                                    subfolder: item.subfolder,
                                    typ: item.typ,
                                    local_path: None,
                                    download_error: Some(format!("{e:#}")),
                                    metadata: item.metadata,
                                    registry_id: None,
                                }),
                            }
                        }
                        return Ok(PollResult {
                            media: saved,
                            texts,
                        });
                    }
                }
            } else if output_keys.is_empty() && completed {
                return Ok(PollResult::default());
            }
        }
        if Instant::now() >= deadline {
            bail!(
                "Timed out after {}s waiting for ComfyUI to finish (prompt_id={prompt_id}). The {media_noun} may still be rendering — check the ComfyUI UI or retry. You can raise `timeout_secs` for longer runs.",
                timeouts.poll_secs
            );
        }
        // Emit periodic progress so long generations don't look frozen.
        let elapsed = started.elapsed().as_secs();
        if elapsed >= last_emitted_secs + 5 {
            on_progress(format!("sampling... {elapsed}s elapsed"));
            last_emitted_secs = elapsed;
        }
        tokio::time::sleep(Duration::from_millis(timeouts.poll_interval_ms)).await;
    }
}

/// Submit a workflow graph to ComfyUI, poll until completion, and return both
/// downloaded media and any `PreviewAny` text outputs synchronously.
#[allow(clippy::too_many_arguments)]
pub(in crate::tools) async fn submit_and_collect_full(
    client: &Client,
    base: &Url,
    graph: Value,
    timeouts: ComfyTimeouts,
    output_dir: &Path,
    output_keys: &[&str],
    output_node_id: Option<&str>,
    media_noun: &str,
) -> Result<PollResult> {
    let prompt_id = submit_prompt(client, base, graph, timeouts.request_secs).await?;
    emit_progress(format!("submitted (prompt_id={prompt_id})"));
    poll_history_and_download(
        client,
        base,
        &prompt_id,
        timeouts,
        output_dir,
        output_keys,
        output_node_id,
        media_noun,
        emit_progress,
    )
    .await
}

/// Best-effort ComfyUI cancellation for a backgrounded prompt.
///
/// 1. Posts `{"delete": [prompt_id]}` to `/queue` to remove the prompt if it is
///    still waiting in `queue_pending`.
/// 2. Queries `GET /queue` and, only if `prompt_id` is currently executing in
///    `queue_running`, posts `{"prompt_id": prompt_id}` to `/interrupt` so we
///    never accidentally interrupt a different generation.
pub(in crate::tools) async fn cancel_comfy_prompt(client: Client, base: Url, prompt_id: String) {
    const CANCEL_REQ_TIMEOUT_SECS: u64 = 3;

    if let Ok(queue_url) = api_url(&base, "queue") {
        let _ = client
            .post(queue_url.clone())
            .json(&json!({ "delete": [&prompt_id] }))
            .timeout(Duration::from_secs(CANCEL_REQ_TIMEOUT_SECS))
            .send()
            .await;

        let is_running = match client
            .get(queue_url)
            .timeout(Duration::from_secs(CANCEL_REQ_TIMEOUT_SECS))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => resp
                .text()
                .await
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .is_some_and(|v| comfy_queue_contains_running(&v, &prompt_id)),
            _ => false,
        };

        if is_running && let Ok(interrupt_url) = api_url(&base, "interrupt") {
            let _ = client
                .post(interrupt_url)
                .json(&json!({ "prompt_id": &prompt_id }))
                .timeout(Duration::from_secs(CANCEL_REQ_TIMEOUT_SECS))
                .send()
                .await;
        }
    }
}

/// Returns `true` if a ComfyUI `GET /queue` payload lists `prompt_id` in its
/// `queue_running` array (where each item is `[number, prompt_id, ...]`).
pub(super) fn comfy_queue_contains_running(queue_json: &Value, prompt_id: &str) -> bool {
    queue_json
        .get("queue_running")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get(1).and_then(Value::as_str) == Some(prompt_id))
        })
}

/// Extract `prompt_id` strings from a ComfyUI `/queue` array (`queue_running`
/// or `queue_pending`), where each entry is `[number, prompt_id, ...]`.
pub(super) fn comfy_queue_prompt_ids(queue_json: &Value, array_key: &str) -> Vec<String> {
    queue_json
        .get(array_key)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get(1).and_then(Value::as_str).map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// Build a canonical correlation key linking an Archon background task to a
/// specific ComfyUI server and `prompt_id`.
///
/// Uses a space separator because `Url::origin()` and `Url::path()` cannot
/// contain unencoded spaces and `validate_path_segment` rejects whitespace in
/// `prompt_id`.
pub(in crate::tools) fn comfy_task_key(base: &Url, prompt_id: &str) -> String {
    format!(
        "comfyui:{}{} {}",
        base.origin().ascii_serialization(),
        base.path(),
        prompt_id
    )
}

/// Parameters controlling how [`submit_with_bg_support`] polls, saves, and
/// announces a ComfyUI workflow.
pub(in crate::tools) struct SubmitSpec<'a> {
    pub tool_name: &'a str,
    pub label: String,
    pub queued_header: &'a str,
    pub queued_summary: String,
    pub completion_notice: &'a str,
    pub output_dir: PathBuf,
    pub output_keys: &'static [&'static str],
    /// Optional ComfyUI graph node ID of the terminal `Save*` node (`SaveImage`,
    /// `SaveVideo`, `SaveAudioAdvanced`). When set, polling extracts and
    /// downloads only that node's outputs so UI previews emitted by loader
    /// nodes (`LoadVideo`, `LoadAudio`, `LoadImage`, `LoadImageMask`) are never
    /// downloaded, displayed, or registered as generated outputs.
    pub output_node_id: Option<String>,
    pub media_noun: &'static str,
    pub record_last_image: bool,
    /// Optional `#id` of the primary input image used to produce this output
    /// (recorded as `parent_id` lineage in `SessionImageRegistry`).
    pub parent_image_id: Option<u64>,
}

/// Shared execution pipeline for ComfyUI workflows with an optional CPU-bound
/// post-download hook (`post_process`, executed inside `spawn_blocking` after
/// downloading outputs and *before* recording/registering them in the session
/// image registry so workflows such as `image_gen inpaint` can stitch crops
/// back onto the original image before the TUI displays or indexes the result).
#[allow(clippy::too_many_arguments)]
pub(in crate::tools) async fn submit_with_bg_support_post_process<P, F>(
    client: Client,
    base: Url,
    graph: Value,
    timeouts: ComfyTimeouts,
    wait: Option<bool>,
    ctx: &ToolContext,
    spec: SubmitSpec<'_>,
    post_process: Option<P>,
    format_result: F,
) -> Result<String>
where
    P: FnOnce(&mut [SavedMedia]) -> Result<()> + Send + 'static,
    F: FnOnce(&Url, PollResult) -> Result<String> + Send + 'static,
{
    let run_in_background = !wait.unwrap_or(false);
    if run_in_background
        && let Some(spawner) = ctx.bg_tasks.as_ref()
        && let Some(session_id) = ctx.session_id.clone()
    {
        let prompt_id = submit_prompt(&client, &base, graph, timeouts.request_secs).await?;
        let prompt_id_bg = prompt_id.clone();
        let cancel_client = client.clone();
        let cancel_base = base.clone();
        let cancel_prompt_id = prompt_id.clone();
        let output_dir_bg = spec.output_dir.clone();
        let output_keys = spec.output_keys;
        let output_node_id_bg = spec.output_node_id.clone();
        let media_noun = spec.media_noun;
        let record_last_image = spec.record_last_image;
        let parent_image_id = spec.parent_image_id;
        let session_id_bg = session_id.clone();
        let attachments_bg = ctx.attachments.clone();

        let job_id = spawner.spawn_with_cancel(
            BackgroundTaskSpec {
                session_id,
                tool_name: spec.tool_name.to_string(),
                label: spec.label,
                include_in_context: true,
                external_key: Some(comfy_task_key(&base, &prompt_id)),
                quiet_on_success: false,
            },
            Some(cancel_hook(move || {
                cancel_comfy_prompt(cancel_client, cancel_base, cancel_prompt_id)
            })),
            move |progress| async move {
                progress.report(format!("submitted (prompt_id={prompt_id_bg})"));
                let mut poll = poll_history_and_download(
                    &client,
                    &base,
                    &prompt_id_bg,
                    timeouts,
                    &output_dir_bg,
                    output_keys,
                    output_node_id_bg.as_deref(),
                    media_noun,
                    |status| progress.report(status),
                )
                .await?;
                if let Some(pp) = post_process {
                    progress.report("compositing output".to_string());
                    let mut media = std::mem::take(&mut poll.media);
                    media = tokio::task::spawn_blocking(move || -> Result<Vec<SavedMedia>> {
                        pp(&mut media)?;
                        Ok(media)
                    })
                    .await
                    .map_err(|e| anyhow::anyhow!("Post-processing task panicked: {e}"))??;
                    poll.media = media;
                }
                if record_last_image {
                    record_generated_images(Some(&session_id_bg), &poll.media);
                    if let Some(reg) = attachments_bg.as_deref() {
                        register_generated_images_in_registry(
                            reg,
                            Some(&session_id_bg),
                            &mut poll.media,
                            parent_image_id,
                        );
                    }
                }
                format_result(&base, poll)
            },
        );

        return Ok(format!(
            "Queued {} in background (job={job_id}, prompt_id={prompt_id}).\n{}\n\n{}",
            spec.queued_header, spec.queued_summary, spec.completion_notice
        ));
    }

    let mut poll = submit_and_collect_full(
        &client,
        &base,
        graph,
        timeouts,
        &spec.output_dir,
        spec.output_keys,
        spec.output_node_id.as_deref(),
        spec.media_noun,
    )
    .await?;
    if let Some(pp) = post_process {
        let mut media = std::mem::take(&mut poll.media);
        media = tokio::task::spawn_blocking(move || -> Result<Vec<SavedMedia>> {
            pp(&mut media)?;
            Ok(media)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Post-processing task panicked: {e}"))??;
        poll.media = media;
    }
    if spec.record_last_image {
        record_generated_images(ctx.session_id.as_deref(), &poll.media);
        if let Some(reg) = ctx.attachments.as_deref() {
            register_generated_images_in_registry(
                reg,
                ctx.session_id.as_deref(),
                &mut poll.media,
                spec.parent_image_id,
            );
        }
    }
    format_result(&base, poll)
}

/// Shared execution pipeline for ComfyUI workflows (`image_gen`, `video_gen`,
/// and `audio_gen`), delivering both downloaded media and `PreviewAny` text
/// outputs to `format_result`.
///
/// Submits to `/prompt` synchronously so validation/connectivity errors fail
/// fast; when an engine [`crate::engine::BackgroundTaskSpawner`] is available
/// and `wait != Some(true)`, hands off polling/download to a background task
/// wired with a ComfyUI cancellation hook.
#[allow(clippy::too_many_arguments)]
pub(in crate::tools) async fn submit_with_bg_support_full<F>(
    client: Client,
    base: Url,
    graph: Value,
    timeouts: ComfyTimeouts,
    wait: Option<bool>,
    ctx: &ToolContext,
    spec: SubmitSpec<'_>,
    format_result: F,
) -> Result<String>
where
    F: FnOnce(&Url, PollResult) -> Result<String> + Send + 'static,
{
    submit_with_bg_support_post_process(
        client,
        base,
        graph,
        timeouts,
        wait,
        ctx,
        spec,
        None::<fn(&mut [SavedMedia]) -> Result<()>>,
        format_result,
    )
    .await
}

/// Shared execution pipeline for ComfyUI workflows (`image_gen` & `video_gen`).
///
/// Thin wrapper around [`submit_with_bg_support_full`] for workflows that only
/// consume downloaded media outputs.
#[allow(clippy::too_many_arguments)]
pub(in crate::tools) async fn submit_with_bg_support<F>(
    client: Client,
    base: Url,
    graph: Value,
    timeouts: ComfyTimeouts,
    wait: Option<bool>,
    ctx: &ToolContext,
    spec: SubmitSpec<'_>,
    format_result: F,
) -> Result<String>
where
    F: FnOnce(&Url, &[SavedMedia]) -> String + Send + 'static,
{
    submit_with_bg_support_full(
        client,
        base,
        graph,
        timeouts,
        wait,
        ctx,
        spec,
        move |base, poll| Ok(format_result(base, &poll.media)),
    )
    .await
}

// ── Input image resolution & session generated-image tracking ────────────────

/// Process-local map of `session_id -> most recently downloaded image path`,
/// so `image_gen` (`edit` / `img2img`) and `video_gen` (`img2vid`) can operate
/// directly on an image generated earlier in the same session even when no TUI
/// attachment is staged.
static LAST_GENERATED_IMAGES: OnceLock<Mutex<HashMap<String, PathBuf>>> = OnceLock::new();
const MAX_TRACKED_SESSIONS: usize = 64;

pub(in crate::tools) fn record_generated_image_path(session_id: Option<&str>, path: PathBuf) {
    let Some(sid) = session_id else {
        return;
    };
    let map = LAST_GENERATED_IMAGES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        if guard.len() >= MAX_TRACKED_SESSIONS && !guard.contains_key(sid) {
            guard.clear();
        }
        guard.insert(sid.to_string(), path);
    }
}

pub(in crate::tools) fn record_generated_images(session_id: Option<&str>, saved: &[SavedMedia]) {
    let generated_iter = saved
        .iter()
        .rev()
        .filter(|img| !img.typ.eq_ignore_ascii_case("input"));
    let path = generated_iter
        .clone()
        .find(|img| img.typ.eq_ignore_ascii_case("output") && img.local_path.is_some())
        .or_else(|| generated_iter.clone().find(|img| img.local_path.is_some()))
        .and_then(|img| img.local_path.as_ref());
    let Some(path) = path else {
        return;
    };
    record_generated_image_path(session_id, path.clone());
}

/// Register downloaded ComfyUI generated images into the active session's
/// [`SessionImageRegistry`](crate::attachments::SessionImageRegistry) without
/// copying their bytes into the temp staging directory, annotating each
/// [`SavedMedia::registry_id`] with its assigned `#id` handle.
pub(in crate::tools) fn register_generated_images_in_registry(
    registry: &crate::attachments::SessionImageRegistry,
    session_id: Option<&str>,
    saved: &mut [SavedMedia],
    parent_id: Option<u64>,
) {
    for img in saved {
        if img.typ.eq_ignore_ascii_case("input") {
            continue;
        }
        if let Some(path) = img.local_path.as_ref()
            && let Some(entry) = registry.register_external_for_session(
                session_id,
                path,
                crate::attachments::ImageKind::Generated,
                parent_id,
            )
        {
            img.registry_id = Some(entry.id);
        }
    }
}

pub(in crate::tools) fn last_generated_image(session_id: &str) -> Option<PathBuf> {
    let map = LAST_GENERATED_IMAGES.get()?;
    let guard = map.lock().ok()?;
    let path = guard.get(session_id)?.clone();
    path.is_file().then_some(path)
}

/// Dimensions and frame rate recorded for a generated video in a session so
/// `video_gen ref2vid` can preserve resolution and fps when continuing from a
/// session-generated clip without drift.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::tools) struct LastGeneratedVideo {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fps: Option<f64>,
}

fn video_attachment_to_last_generated(
    v: crate::video_registry::VideoAttachment,
) -> LastGeneratedVideo {
    LastGeneratedVideo {
        width: v.meta.width,
        height: v.meta.height,
        fps: v.meta.fps,
    }
}

#[cfg(test)]
pub(in crate::tools) fn record_generated_video(
    session_id: Option<&str>,
    video_path: PathBuf,
    entry: LastGeneratedVideo,
) {
    let _ = crate::video_registry::register_generated_video(
        session_id,
        video_path,
        None,
        crate::video_registry::VideoMetadata {
            width: entry.width,
            height: entry.height,
            fps: entry.fps,
            ..Default::default()
        },
    );
}

/// Return the local video file path for the most recently generated video in
/// `session_id` (used by `"last_video"` selectors in `video_gen` / `video_ops`).
pub(in crate::tools) fn last_generated_video_file(session_id: &str) -> Option<PathBuf> {
    crate::video_registry::latest_by_kind(session_id, crate::video_registry::VideoKind::Generated)
        .map(|v| v.path)
}

/// Record a video produced by local `video_ops` transforms so subsequent
/// `video_ops` or `video_gen ref2vid` calls can reference `"last_edited_video"`
/// (or `"last_video"` when no generated video exists yet) without polluting
/// `session_generated_video_files` used by auto-`stitch`.
#[cfg(test)]
pub(in crate::tools) fn record_edited_video_path(session_id: Option<&str>, path: PathBuf) {
    let _ = crate::video_registry::register_edited_video(
        session_id,
        path,
        None,
        crate::video_registry::VideoMetadata::default(),
    );
}

pub(in crate::tools) fn last_edited_video_file(session_id: &str) -> Option<PathBuf> {
    crate::video_registry::latest_by_kind(session_id, crate::video_registry::VideoKind::Edited)
        .map(|v| v.path)
}

pub(in crate::tools) fn session_edited_video_files(session_id: &str) -> Vec<PathBuf> {
    crate::video_registry::video_files_by_kind(session_id, crate::video_registry::VideoKind::Edited)
}

pub(in crate::tools) fn last_attached_video_file(session_id: &str) -> Option<PathBuf> {
    crate::video_registry::latest_by_kind(session_id, crate::video_registry::VideoKind::Attached)
        .map(|v| v.path)
}

pub(in crate::tools) fn session_attached_video_files(session_id: &str) -> Vec<PathBuf> {
    crate::video_registry::video_files_by_kind(
        session_id,
        crate::video_registry::VideoKind::Attached,
    )
}

/// Return all existing generated video file paths recorded for `session_id` in
/// chronological (oldest-first) order.
pub(in crate::tools) fn session_generated_video_files(session_id: &str) -> Vec<PathBuf> {
    crate::video_registry::video_files_by_kind(
        session_id,
        crate::video_registry::VideoKind::Generated,
    )
}

/// Look up the recorded [`LastGeneratedVideo`] metadata matching `video_path`
/// in `session_id`, if any (strictly `VideoKind::Generated` so external or
/// attached clips never dictate `ref2vid` canvas dimensions).
pub(in crate::tools) fn last_generated_video_entry_for_path(
    session_id: &str,
    video_path: &Path,
) -> Option<LastGeneratedVideo> {
    let entry = crate::video_registry::entry_for_path(session_id, video_path)?;
    (entry.kind == crate::video_registry::VideoKind::Generated)
        .then(|| video_attachment_to_last_generated(entry))
}

static LAST_GENERATED_ABCS: OnceLock<Mutex<HashMap<String, Vec<PathBuf>>>> = OnceLock::new();
const MAX_AUDIOS_PER_SESSION: usize = 32;

pub(in crate::tools) fn record_generated_audio_path(session_id: Option<&str>, path: PathBuf) {
    let _ = crate::audio_registry::register_generated_audio(
        session_id,
        path,
        None,
        crate::audio_registry::AudioMetadata::default(),
    );
}

pub(in crate::tools) fn last_generated_audio_file(session_id: &str) -> Option<PathBuf> {
    crate::audio_registry::latest_by_kind(session_id, crate::audio_registry::AudioKind::Generated)
        .map(|a| a.path)
}

pub(in crate::tools) fn session_generated_audio_files(session_id: &str) -> Vec<PathBuf> {
    crate::audio_registry::audio_files_by_kind(
        session_id,
        crate::audio_registry::AudioKind::Generated,
    )
}

pub(in crate::tools) fn last_edited_audio_file(session_id: &str) -> Option<PathBuf> {
    crate::audio_registry::latest_by_kind(session_id, crate::audio_registry::AudioKind::Edited)
        .map(|a| a.path)
}

pub(in crate::tools) fn session_edited_audio_files(session_id: &str) -> Vec<PathBuf> {
    crate::audio_registry::audio_files_by_kind(session_id, crate::audio_registry::AudioKind::Edited)
}

pub(in crate::tools) fn last_attached_audio_file(session_id: &str) -> Option<PathBuf> {
    crate::audio_registry::latest_by_kind(session_id, crate::audio_registry::AudioKind::Attached)
        .map(|a| a.path)
}

pub(in crate::tools) fn session_attached_audio_files(session_id: &str) -> Vec<PathBuf> {
    crate::audio_registry::audio_files_by_kind(
        session_id,
        crate::audio_registry::AudioKind::Attached,
    )
}

pub(in crate::tools) fn record_generated_abc_path(session_id: Option<&str>, path: PathBuf) {
    let Some(sid) = session_id else {
        return;
    };
    let map = LAST_GENERATED_ABCS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        if guard.len() >= MAX_TRACKED_SESSIONS && !guard.contains_key(sid) {
            guard.clear();
        }
        let history = guard.entry(sid.to_string()).or_default();
        if history.len() >= MAX_AUDIOS_PER_SESSION {
            history.remove(0);
        }
        history.push(path);
    }
}

pub(in crate::tools) fn last_generated_abc_file(session_id: &str) -> Option<PathBuf> {
    let map = LAST_GENERATED_ABCS.get()?;
    let guard = map.lock().ok()?;
    let history = guard.get(session_id)?;
    history.iter().rev().find(|p| p.is_file()).cloned()
}

pub(in crate::tools) fn session_generated_abc_files(session_id: &str) -> Vec<PathBuf> {
    let Some(map) = LAST_GENERATED_ABCS.get() else {
        return Vec::new();
    };
    let Ok(guard) = map.lock() else {
        return Vec::new();
    };
    let Some(history) = guard.get(session_id) else {
        return Vec::new();
    };
    history.iter().filter(|p| p.is_file()).cloned().collect()
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::tools) enum InputImageSource {
    /// Local image file that must be uploaded to ComfyUI's `/upload/image`.
    LocalUpload(PathBuf),
    /// Server-side filename already in ComfyUI's `input/` directory.
    ServerFilename(String),
}

pub(in crate::tools) fn has_image_extension(path: &Path) -> bool {
    crate::external_files::is_image_path(path)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gif"))
}

pub(in crate::tools) fn has_video_extension(path: &Path) -> bool {
    crate::external_files::is_video_path(path)
}

/// Extensions accepted by ComfyUI's `LoadAudio` node (PyAV decodes both audio
/// containers and audio tracks inside video containers).
pub(in crate::tools) fn has_audio_extension(path: &Path) -> bool {
    crate::external_files::is_audio_path(path)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "mp4" | "webm" | "mkv" | "mov"
                )
            })
}

/// Extensions accepted for local ABC notation files (`.abc` and `.txt`).
pub(in crate::tools) fn has_abc_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "abc" | "txt"))
}

fn is_single_normal_filename(s: &str) -> bool {
    if s.contains('/') || s.contains('\\') {
        return false;
    }
    let mut comps = Path::new(s).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_explicit_local_path(s: &str) -> bool {
    s.starts_with('/')
        || s.starts_with("./")
        || s.starts_with("../")
        || s.starts_with("~/")
        || s == "~"
        || Path::new(s).is_absolute()
}

pub(in crate::tools) fn canonical_if_under_root(path: &Path, root: &Path) -> Option<PathBuf> {
    if !path.is_file() {
        return None;
    }
    let canon_root = dunce::canonicalize(root).ok()?;
    let canon_path = dunce::canonicalize(path).ok()?;
    canon_path.starts_with(&canon_root).then_some(canon_path)
}

/// Check whether `path` is an existing file under either the configured image
/// output directory or the system temp dir (for backward compatibility with
/// images generated before the `output_dir` config was introduced).
pub(in crate::tools) fn canonical_if_under_image_dirs(
    path: &Path,
    output_dir: &Path,
) -> Option<PathBuf> {
    if let Some(canon) = canonical_if_under_root(path, output_dir) {
        return Some(canon);
    }
    let media_tmp = resolve_media_temp_dir();
    if let Some(canon) = canonical_if_under_root(path, &media_tmp) {
        return Some(canon);
    }
    // Backward compat: also accept images in the system temp dir.
    canonical_if_under_root(path, &std::env::temp_dir())
}

/// Resolve an input image reference for ComfyUI workflows (`edit`, `img2img`,
/// `img2vid`, `ref2vid`).
///
/// - When `raw_image` is empty: uses the most recent TUI attachment, falling
///   back to the most recently generated image in the current session.
/// - When `raw_image` is a session selector (`i#N`, `img:N`, `img:last`,
///   `attachment`, `attachment:N`, `attachment:last`, `last_generated`,
///   `last_edited`, or `last_screenshot`, with optional leading `@`): resolves
///   directly from the session image registry (failing fast if absent).
/// - When `raw_image` is a bare filename: checks the configured image output
///   directory, configured video output directory (for frames extracted via
///   `video_ops extract_frame`), system temp dir (for backward compatibility),
///   and the workspace first so bare names like `Krea2_turbo_00151_.png`
///   auto-upload seamlessly; otherwise passes the filename through as a ComfyUI
///   server-side input filename.
/// - When `raw_image` is a local path under the image/video output dir, temp
///   dir, workspace, or configured `read_roots`: validates it is an image file
///   and auto-uploads.
pub(in crate::tools) async fn resolve_input_image(
    raw_image: &str,
    ctx: &ToolContext,
) -> Result<InputImageSource> {
    let trimmed = raw_image.trim();
    if trimmed.is_empty() {
        return crate::tools::image_ref::resolve_empty_selector(
            crate::tools::image_ref::EmptyFallback::LatestAttachmentOrGenerated,
            ctx,
        )
        .map(|r| InputImageSource::LocalUpload(r.path));
    }

    if let Some(resolved) = crate::tools::image_ref::resolve_session_selector(trimmed, ctx) {
        return resolved.map(|r| InputImageSource::LocalUpload(r.path));
    }

    let output_dir = resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    let video_output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);

    if is_single_normal_filename(trimmed) {
        // Check configured image output dir first.
        let out_candidate = output_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&out_candidate, &output_dir)
            && has_image_extension(&canon)
        {
            return Ok(InputImageSource::LocalUpload(canon));
        }
        // Check configured video output dir (e.g. frames extracted via `video_ops extract_frame`).
        let vid_candidate = video_output_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&vid_candidate, &video_output_dir)
            && has_image_extension(&canon)
        {
            return Ok(InputImageSource::LocalUpload(canon));
        }
        // Check Archon cache temp dir, then system temp dir (backward compat).
        let cache_tmp_dir = resolve_media_temp_dir();
        let cache_tmp_candidate = cache_tmp_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&cache_tmp_candidate, &cache_tmp_dir)
            && has_image_extension(&canon)
        {
            return Ok(InputImageSource::LocalUpload(canon));
        }
        let tmp_candidate = std::env::temp_dir().join(trimmed);
        if let Some(canon) = canonical_if_under_root(&tmp_candidate, &std::env::temp_dir())
            && has_image_extension(&canon)
        {
            return Ok(InputImageSource::LocalUpload(canon));
        }
        if let Ok(local) = ctx.resolve_readable_path(trimmed)
            && local.is_file()
            && has_image_extension(&local)
        {
            return Ok(InputImageSource::LocalUpload(local));
        }
        return Ok(InputImageSource::ServerFilename(trimmed.to_string()));
    }

    let expanded = shellexpand::tilde(trimmed);
    let candidate = Path::new(expanded.as_ref());
    let is_explicit = is_explicit_local_path(trimmed) || candidate.is_absolute();

    // Accept files inside the configured image or video output directories
    // (absolute or workspace-relative), plus absolute paths inside the system
    // temp dir for backward compatibility with pre-`output_dir` images. Relative
    // paths never match the temp-dir fallback so workspace exclusion rules still
    // apply when `ctx.root` itself lives under `/tmp`.
    let allowed_media_dir_path = if candidate.is_absolute() {
        canonical_if_under_image_dirs(candidate, &output_dir)
            .or_else(|| canonical_if_under_root(candidate, &video_output_dir))
    } else {
        let joined = ctx.root.join(candidate);
        canonical_if_under_root(&joined, &output_dir)
            .or_else(|| canonical_if_under_root(&joined, &video_output_dir))
    };
    if let Some(canon) = allowed_media_dir_path {
        if !has_image_extension(&canon) {
            bail!("Refusing to upload non-image file: {}", canon.display());
        }
        return Ok(InputImageSource::LocalUpload(canon));
    }

    match ctx.resolve_readable_path(expanded.as_ref()) {
        Ok(local) if local.is_file() => {
            if !has_image_extension(&local) {
                bail!("Refusing to upload non-image file: {}", local.display());
            }
            return Ok(InputImageSource::LocalUpload(local));
        }
        Ok(_) if is_explicit => {
            bail!("Local image path is not a file: {trimmed}");
        }
        Err(err) if is_explicit => {
            let check_path = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                ctx.root.join(candidate)
            };
            if !check_path.exists() {
                bail!("Local image file not found: {trimmed}");
            }
            if check_path.is_dir() {
                bail!("Local image path is not a file: {trimmed}");
            }
            return Err(err).with_context(|| {
                format!(
                    "Local image path '{trimmed}' is not readable (must be inside the workspace, configured image/video output directory, temp directory, or configured read_roots)"
                )
            });
        }
        Ok(_) | Err(_) => {}
    }

    Ok(InputImageSource::ServerFilename(trimmed.to_string()))
}

pub(in crate::tools) fn resolve_session_video_token(
    trimmed: &str,
    ctx: &ToolContext,
) -> Option<Result<PathBuf>> {
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();

    // Direct handle selector: `v#N` or `video#N`.
    if let Some(id_str) = lower
        .strip_prefix("v#")
        .or_else(|| lower.strip_prefix("video#"))
    {
        let parsed = id_str.parse::<u64>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(id) => ctx
                .session_id
                .as_deref()
                .and_then(|sid| crate::video_registry::get_by_id(sid, id))
                .map(|v| v.path)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Video handle `{trimmed}` not found in this session (or file no longer exists)."
                    )
                }),
            None => Err(anyhow::anyhow!(
                "Invalid video handle `{trimmed}`. Use a 1-based handle like `v#1`, `v#2`."
            )),
        });
    }

    if lower == "last_attached_video" || lower == "attached_video" || lower == "attached_video:last"
    {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(last_attached_video_file)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No attached video found in this session for `{trimmed}`. Attach a video via drag-and-drop / Ctrl+V / Ctrl+F, or pass a local video path."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("attached_video:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let videos = ctx
                    .session_id
                    .as_deref()
                    .map(session_attached_video_files)
                    .unwrap_or_default();
                videos.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Attached video selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} attached video(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid attached video selector `{trimmed}`. Use `last_attached_video` or a 1-based index like `attached_video:1`."
            )),
        });
    }

    if lower == "last_edited_video" || lower == "edited_video:last" {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(last_edited_video_file)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No previously edited video found in this session for `{trimmed}`. Run `video_ops` first, or pass a local video path."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("edited_video:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let videos = ctx
                    .session_id
                    .as_deref()
                    .map(session_edited_video_files)
                    .unwrap_or_default();
                videos.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Edited video selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} edited video(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid edited video selector `{trimmed}`. Use `last_edited_video` (latest) or a 1-based index like `edited_video:1`, `edited_video:2` (oldest-first)."
            )),
        });
    }

    if trimmed.is_empty() || lower == "last_video" || lower == "video:last" {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(|sid| {
                    last_generated_video_file(sid)
                        .or_else(|| last_edited_video_file(sid))
                        .or_else(|| last_attached_video_file(sid))
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No video found in this session. Attach a video, process one with `video_ops`, or generate one with `video_gen` first, or pass a local video path."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("video:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let videos = ctx
                    .session_id
                    .as_deref()
                    .map(session_generated_video_files)
                    .unwrap_or_default();
                videos.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Video selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} generated video(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid video selector `{trimmed}`. Use `v#N`, `last_video`, or a 1-based index like `video:1`, `video:2` (oldest-first)."
            )),
        });
    }

    None
}

pub(in crate::tools) fn resolve_session_audio_token(
    trimmed: &str,
    ctx: &ToolContext,
) -> Option<Result<PathBuf>> {
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();

    // Direct handle selector: `a#N` or `audio#N`.
    if let Some(id_str) = lower
        .strip_prefix("a#")
        .or_else(|| lower.strip_prefix("audio#"))
    {
        let parsed = id_str.parse::<u64>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(id) => ctx
                .session_id
                .as_deref()
                .and_then(|sid| crate::audio_registry::get_by_id(sid, id))
                .map(|a| a.path)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Audio handle `{trimmed}` not found in this session (or file no longer exists)."
                    )
                }),
            None => Err(anyhow::anyhow!(
                "Invalid audio handle `{trimmed}`. Use a 1-based handle like `a#1`, `a#2`."
            )),
        });
    }

    if lower == "last_attached_audio" || lower == "attached_audio" || lower == "attached_audio:last"
    {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(last_attached_audio_file)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No attached audio found in this session for `{trimmed}`. Attach audio via drag-and-drop / Ctrl+V / Ctrl+F, or pass a local audio path."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("attached_audio:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let audios = ctx
                    .session_id
                    .as_deref()
                    .map(session_attached_audio_files)
                    .unwrap_or_default();
                audios.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Attached audio selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} attached audio file(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid attached audio selector `{trimmed}`. Use `last_attached_audio` or a 1-based index like `attached_audio:1`."
            )),
        });
    }

    if lower == "last_edited_audio" || lower == "edited_audio:last" {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(last_edited_audio_file)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No previously edited/extracted audio found in this session for `{trimmed}`. Process audio with `audio_ops` or extract it with `video_ops` first, or pass a local audio path."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("edited_audio:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let audios = ctx
                    .session_id
                    .as_deref()
                    .map(session_edited_audio_files)
                    .unwrap_or_default();
                audios.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Edited audio selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} edited audio file(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid edited audio selector `{trimmed}`. Use `last_edited_audio` (latest) or a 1-based index like `edited_audio:1`, `edited_audio:2` (oldest-first)."
            )),
        });
    }

    if lower == "last_audio" || lower == "audio:last" {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(|sid| {
                    last_generated_audio_file(sid)
                        .or_else(|| last_edited_audio_file(sid))
                        .or_else(|| last_attached_audio_file(sid))
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No audio found in this session for `{trimmed}`. Attach audio, process it with `audio_ops`, extract it with `video_ops`, or generate audio with `audio_gen` first, or pass a local audio path or ComfyUI server filename."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("audio:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let audios = ctx
                    .session_id
                    .as_deref()
                    .map(session_generated_audio_files)
                    .unwrap_or_default();
                audios.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Audio selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} generated audio file(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid audio selector `{trimmed}`. Use `a#N`, `last_audio` (latest), or a 1-based index like `audio:1`, `audio:2` (oldest-first)."
            )),
        });
    }

    None
}

fn resolve_session_abc_token(trimmed: &str, ctx: &ToolContext) -> Option<Result<PathBuf>> {
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let lower = token.to_ascii_lowercase();

    if lower == "last_abc" || lower == "abc:last" {
        return Some(
            ctx.session_id
                .as_deref()
                .and_then(last_generated_abc_file)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No previously saved `.abc` score found in this session for `{trimmed}`. Run `audio_gen` (`transcribe`, `cover`, or `txt2music`) first, or pass a local `.abc` file path."
                    )
                }),
        );
    }

    if let Some(idx_str) = lower.strip_prefix("abc:") {
        let parsed = idx_str.parse::<usize>().ok().filter(|&n| n >= 1);
        return Some(match parsed {
            Some(n) => {
                let abcs = ctx
                    .session_id
                    .as_deref()
                    .map(session_generated_abc_files)
                    .unwrap_or_default();
                abcs.into_iter().nth(n - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "ABC selector `{trimmed}` not found (1-based index out of range; this session currently has fewer than {n} saved `.abc` file(s))."
                    )
                })
            }
            None => Err(anyhow::anyhow!(
                "Invalid ABC selector `{trimmed}`. Use `last_abc` (latest) or a 1-based index like `abc:1`, `abc:2` (oldest-first)."
            )),
        });
    }

    None
}

fn resolve_local_or_server_media(
    trimmed: &str,
    ctx: &ToolContext,
    noun: &str,
    has_ext: fn(&Path) -> bool,
    allow_server_fallback: bool,
) -> Result<InputImageSource> {
    let audio_output_dir = resolve_audio_output_dir(&ctx.config.comfyui, &ctx.root);
    let video_output_dir = resolve_video_output_dir(&ctx.config.comfyui, &ctx.root);

    if is_single_normal_filename(trimmed) {
        let aud_candidate = audio_output_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&aud_candidate, &audio_output_dir) {
            if !has_ext(&canon) {
                bail!("Not a supported {noun} file: {}", canon.display());
            }
            return Ok(InputImageSource::LocalUpload(canon));
        }
        let vid_candidate = video_output_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&vid_candidate, &video_output_dir) {
            if !has_ext(&canon) {
                bail!("Not a supported {noun} file: {}", canon.display());
            }
            return Ok(InputImageSource::LocalUpload(canon));
        }
        let cache_tmp_dir = resolve_media_temp_dir();
        let cache_tmp_candidate = cache_tmp_dir.join(trimmed);
        if let Some(canon) = canonical_if_under_root(&cache_tmp_candidate, &cache_tmp_dir) {
            if !has_ext(&canon) {
                bail!("Not a supported {noun} file: {}", canon.display());
            }
            return Ok(InputImageSource::LocalUpload(canon));
        }
        let tmp_candidate = std::env::temp_dir().join(trimmed);
        if let Some(canon) = canonical_if_under_root(&tmp_candidate, &std::env::temp_dir()) {
            if !has_ext(&canon) {
                bail!("Not a supported {noun} file: {}", canon.display());
            }
            return Ok(InputImageSource::LocalUpload(canon));
        }
        if let Ok(local) = ctx.resolve_readable_path(trimmed)
            && local.is_file()
        {
            if !has_ext(&local) {
                bail!("Not a supported {noun} file: {}", local.display());
            }
            return Ok(InputImageSource::LocalUpload(local));
        }
        if allow_server_fallback {
            return Ok(InputImageSource::ServerFilename(trimmed.to_string()));
        }
        bail!(
            "{} file not found: '{trimmed}' (checked {}, {}, temp dir, and workspace).",
            noun.chars()
                .next()
                .map(|c| format!("{}{}", c.to_ascii_uppercase(), &noun[c.len_utf8()..]))
                .unwrap_or_else(|| noun.to_string()),
            audio_output_dir.display(),
            video_output_dir.display()
        );
    }

    let expanded = shellexpand::tilde(trimmed);
    let candidate = Path::new(expanded.as_ref());
    let is_explicit = is_explicit_local_path(trimmed) || candidate.is_absolute();

    let allowed_media_dir_path = if candidate.is_absolute() {
        let cache_tmp_dir = resolve_media_temp_dir();
        canonical_if_under_root(candidate, &audio_output_dir)
            .or_else(|| canonical_if_under_root(candidate, &video_output_dir))
            .or_else(|| canonical_if_under_root(candidate, &cache_tmp_dir))
            .or_else(|| canonical_if_under_root(candidate, &std::env::temp_dir()))
    } else {
        let joined = ctx.root.join(candidate);
        canonical_if_under_root(&joined, &audio_output_dir)
            .or_else(|| canonical_if_under_root(&joined, &video_output_dir))
    };
    if let Some(canon) = allowed_media_dir_path {
        if !has_ext(&canon) {
            bail!("Not a supported {noun} file: {}", canon.display());
        }
        return Ok(InputImageSource::LocalUpload(canon));
    }

    // Explicitly user-attached (or session-tracked) external media files
    // (videos or audio) are readable by media tools even when they reside
    // outside `read_roots`.
    if let Some(sid) = ctx.session_id.as_deref() {
        let check_path = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            ctx.root.join(candidate)
        };
        if check_path.is_file()
            && crate::external_files::is_session_allowed_media_path(sid, &check_path)
        {
            let canon = dunce::canonicalize(&check_path).unwrap_or(check_path);
            if !has_ext(&canon) {
                bail!("Not a supported {noun} file: {}", canon.display());
            }
            return Ok(InputImageSource::LocalUpload(canon));
        }
    }

    match ctx.resolve_readable_path(expanded.as_ref()) {
        Ok(local) if local.is_file() => {
            if !has_ext(&local) {
                bail!("Not a supported {noun} file: {}", local.display());
            }
            Ok(InputImageSource::LocalUpload(local))
        }
        Ok(_) if is_explicit || !allow_server_fallback => {
            bail!("Local {noun} path is not a file: {trimmed}");
        }
        Err(err) if is_explicit || !allow_server_fallback => {
            let check_path = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                ctx.root.join(candidate)
            };
            if !check_path.exists() {
                bail!("Local {noun} file not found: {trimmed}");
            }
            if check_path.is_dir() {
                bail!("Local {noun} path is not a file: {trimmed}");
            }
            Err(err).with_context(|| {
                format!(
                    "Local {noun} path '{trimmed}' is not readable (must be inside the workspace, configured audio/video output directory, temp directory, or configured read_roots)"
                )
            })
        }
        Ok(_) | Err(_) => Ok(InputImageSource::ServerFilename(trimmed.to_string())),
    }
}

/// Resolve a local input video reference for local `video_ops` actions.
pub(in crate::tools) fn resolve_input_video(raw_video: &str, ctx: &ToolContext) -> Result<PathBuf> {
    let trimmed = raw_video.trim();
    if let Some(resolved) = resolve_session_video_token(trimmed, ctx) {
        return resolved;
    }
    match resolve_local_or_server_media(trimmed, ctx, "video", has_video_extension, false)? {
        InputImageSource::LocalUpload(path) => Ok(path),
        InputImageSource::ServerFilename(name) => bail!("Local video file not found: {name}"),
    }
}

/// Resolve a local audio (or video-with-audio) reference for local `video_ops`
/// actions (e.g. `audio` track replacement).
pub(in crate::tools) fn resolve_input_audio_local(
    raw_audio: &str,
    ctx: &ToolContext,
) -> Result<PathBuf> {
    let trimmed = raw_audio.trim();
    if trimmed.is_empty() {
        bail!(
            "Empty `audio_input`. Pass a local audio/video path or a session selector like `last_audio`, `audio:1`, `last_video`, or `last_edited_video`."
        );
    }
    if let Some(resolved) = resolve_session_audio_token(trimmed, ctx) {
        return resolved;
    }
    if let Some(resolved) = resolve_session_video_token(trimmed, ctx) {
        return resolved;
    }
    match resolve_local_or_server_media(trimmed, ctx, "audio", has_audio_extension, false)? {
        InputImageSource::LocalUpload(path) => Ok(path),
        InputImageSource::ServerFilename(name) => bail!("Local audio file not found: {name}"),
    }
}

/// Resolve a reference video for ComfyUI `LoadVideo` (`ref2vid`), accepting
/// session selectors (`"last_video"`, `"video:N"`), local video paths, or
/// filenames already present in ComfyUI's `input/` directory.
pub(in crate::tools) fn resolve_input_video_or_server(
    raw_video: &str,
    ctx: &ToolContext,
) -> Result<InputImageSource> {
    let trimmed = raw_video.trim();
    if trimmed.is_empty() {
        bail!(
            "Empty entry in `ref_videos`. Pass a video path, ComfyUI filename, or `last_video` / `video:N`."
        );
    }
    if let Some(resolved) = resolve_session_video_token(trimmed, ctx) {
        return resolved.map(InputImageSource::LocalUpload);
    }
    resolve_local_or_server_media(trimmed, ctx, "video", has_video_extension, true)
}

/// Resolve a standalone reference audio file for ComfyUI `LoadAudio`
/// (`video_gen ref2vid`, `audio_gen cover` / `transcribe`), accepting audio
/// files, video files (whose audio track PyAV extracts), session selectors
/// (`"last_audio"`, `"audio:N"`, `"last_video"`, `"video:N"`), or filenames
/// already in ComfyUI's `input/` directory.
pub(in crate::tools) fn resolve_input_audio_or_server(
    raw_audio: &str,
    ctx: &ToolContext,
) -> Result<InputImageSource> {
    let trimmed = raw_audio.trim();
    if trimmed.is_empty() {
        bail!(
            "Empty audio reference. Pass an audio/video path, ComfyUI filename, or `last_audio` / `audio:N` / `last_video` / `video:N`."
        );
    }
    if let Some(resolved) = resolve_session_audio_token(trimmed, ctx) {
        return resolved.map(InputImageSource::LocalUpload);
    }
    if let Some(resolved) = resolve_session_video_token(trimmed, ctx) {
        return resolved.map(InputImageSource::LocalUpload);
    }
    resolve_local_or_server_media(trimmed, ctx, "audio", has_audio_extension, true)
}

/// Resolve a local `.abc` (or `.txt`) notation file for `audio_gen`, accepting
/// session selectors (`"last_abc"`, `"abc:last"`, `"abc:N"`), bare filenames in
/// `audio_output_dir` / temp dir / workspace, or local paths in workspace,
/// `audio_output_dir`, temp dir, or configured `read_roots`.
pub(in crate::tools) fn resolve_input_abc_file(
    raw_abc: &str,
    ctx: &ToolContext,
) -> Result<PathBuf> {
    let trimmed = raw_abc.trim();
    if trimmed.is_empty() {
        bail!(
            "Empty `abc_file`. Pass a local `.abc` path or a session selector like `last_abc` / `abc:1`."
        );
    }
    if let Some(resolved) = resolve_session_abc_token(trimmed, ctx) {
        return resolved;
    }
    if has_audio_extension(Path::new(trimmed)) {
        bail!(
            "'{trimmed}' looks like an audio/video file, not an ABC score. Pass it to `audio=` instead of `abc_file=`."
        );
    }
    match resolve_local_or_server_media(trimmed, ctx, "ABC score", has_abc_extension, false)? {
        InputImageSource::LocalUpload(path) => Ok(path),
        InputImageSource::ServerFilename(name) => bail!("Local ABC score file not found: {name}"),
    }
}

// ── Download / view URL helpers ──────────────────────────────────────────────

/// Build a ComfyUI `/api/view` URL for a saved output file.
pub(in crate::tools) fn view_url(base: &Url, filename: &str, subfolder: &str, typ: &str) -> String {
    let mut url = match api_url(base, "view") {
        Ok(u) => u,
        Err(_) => {
            let sep = if base.as_str().ends_with('/') {
                ""
            } else {
                "/"
            };
            return format!("{base}{sep}api/view?filename={filename}&type={typ}");
        }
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

/// Resolve a destination path inside `root` for a downloaded file, rejecting
/// absolute paths and any `..` traversal so an LLM- or server-supplied filename
/// cannot write outside the target directory. Pure and unit-testable.
pub(in crate::tools) fn dest_path(root: &Path, filename: &str) -> Result<PathBuf> {
    let name = filename.trim();
    if name.is_empty() || Path::new(name).is_absolute() {
        bail!("Refusing to write output outside the target directory: '{name}'");
    }
    if Path::new(name)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        bail!("Refusing to write output outside the target directory (traversal): '{name}'");
    }
    Ok(root.join(name))
}

const DEFAULT_PREFIX_SLUG_MAX_LEN: usize = 36;
const DERIVED_STEM_MAX_LEN: usize = 80;
const MAX_COLLISION_ATTEMPTS: usize = 10_000;
const COMPARE_BUF_SIZE: usize = 64 * 1024;

/// Convert freeform text (such as a prompt or style description) into a
/// lowercase ASCII filename slug (`[a-z0-9_]`), collapsing non-alphanumeric
/// runs to a single `_` and truncating cleanly at a word boundary when
/// possible.
pub(in crate::tools) fn slugify_for_filename(text: &str, max_len: usize) -> String {
    if max_len == 0 {
        return String::new();
    }
    let mut slug = String::with_capacity(text.len().min(max_len + 16));
    let mut prev_sep = true;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug.len() <= max_len {
        return slug;
    }
    // `slug` is guaranteed pure ASCII so byte slicing is UTF-8 safe.
    if slug.as_bytes().get(max_len) == Some(&b'_') {
        return slug[..max_len].trim_end_matches('_').to_string();
    }
    let cut = match slug[..max_len].rfind('_') {
        Some(pos) if pos >= max_len / 2 => pos,
        _ => max_len,
    };
    slug[..cut].trim_end_matches('_').to_string()
}

/// Strip a trailing ComfyUI save-node counter such as `_00001_` or `_00001`
/// (4+ digits preceded by `_`, optional trailing `_`) from a filename stem.
pub(in crate::tools) fn strip_comfy_counter(stem: &str) -> &str {
    let trimmed = stem.strip_suffix('_').unwrap_or(stem);
    if let Some((head, digits)) = trimmed.rsplit_once('_')
        && !head.is_empty()
        && digits.len() >= 4
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        return head.trim_end_matches('_');
    }
    stem
}

/// Strip a leading `YYYYMMDD_HHMMSS_` or `YYYYMMDD_` timestamp prefix from a
/// stem when followed by non-empty content.
fn strip_leading_timestamp(stem: &str) -> &str {
    let b = stem.as_bytes();
    if b.len() > 16
        && b[0..8].iter().all(u8::is_ascii_digit)
        && b[8] == b'_'
        && b[9..15].iter().all(u8::is_ascii_digit)
        && b[15] == b'_'
    {
        return &stem[16..];
    }
    if b.len() > 9 && b[0..8].iter().all(u8::is_ascii_digit) && b[8] == b'_' {
        return &stem[9..];
    }
    stem
}

/// Extract a clean slug from a local path or server filename, stripping
/// directories, extensions, trailing ComfyUI counters (`_00001_`), and leading
/// timestamps (`YYYYMMDD_HHMMSS_`).
pub(in crate::tools) fn clean_stem_for_slug(path_or_name: &str, max_len: usize) -> String {
    let base = path_or_name.trim().rsplit(['/', '\\']).next().unwrap_or("");
    let stem = match base.rsplit_once('.') {
        Some((s, ext)) if !s.is_empty() && !ext.is_empty() => s,
        _ => base,
    };
    let no_counter = strip_comfy_counter(stem);
    let no_ts = strip_leading_timestamp(no_counter);
    slugify_for_filename(no_ts, max_len)
}

fn local_filename_timestamp() -> String {
    chrono::Local::now().format("%Y%m%d_%H%M%S").to_string()
}

/// Build a chronologically sortable, descriptive ComfyUI `filename_prefix`:
/// `{YYYYMMDD_HHMMSS}_{slug}` (or `{subdir}/{YYYYMMDD_HHMMSS}_{slug}`).
pub(in crate::tools) fn build_default_filename_prefix(
    subdir: Option<&str>,
    primary_text: &str,
    fallback_tag: &str,
) -> String {
    let mut slug = slugify_for_filename(primary_text, DEFAULT_PREFIX_SLUG_MAX_LEN);
    if slug.is_empty() {
        slug = slugify_for_filename(fallback_tag, DEFAULT_PREFIX_SLUG_MAX_LEN);
    }
    if slug.is_empty() {
        slug = "media".to_string();
    }
    let ts = local_filename_timestamp();
    match subdir.map(str::trim).filter(|s| !s.is_empty()) {
        Some(dir) => format!("{dir}/{ts}_{slug}"),
        None => format!("{ts}_{slug}"),
    }
}

/// Return `explicit` trimmed if non-empty; otherwise build a default
/// timestamped slug prefix via [`build_default_filename_prefix`].
pub(in crate::tools) fn resolve_filename_prefix(
    explicit: &str,
    subdir: Option<&str>,
    primary_text: &str,
    fallback_tag: &str,
) -> String {
    let trimmed = explicit.trim();
    if !trimmed.is_empty() {
        return trimmed.to_string();
    }
    build_default_filename_prefix(subdir, primary_text, fallback_tag)
}

/// Build a timestamped ComfyUI `filename_prefix` derived from a source file's
/// stem plus an operation tag (e.g. `20261231_143205_cyberpunk_alley_upscale`
/// or `audio/20261231_143205_frogs_theme_cover`).
pub(in crate::tools) fn build_stem_op_prefix(
    subdir: Option<&str>,
    source_name: &str,
    op_tag: &str,
    fallback_tag: &str,
) -> String {
    let tag = slugify_for_filename(op_tag, 16);
    let stem_budget = DEFAULT_PREFIX_SLUG_MAX_LEN
        .saturating_sub(tag.len().saturating_add(1))
        .max(8);
    let stem = clean_stem_for_slug(source_name, stem_budget);
    let combined = if !stem.is_empty() && !tag.is_empty() {
        if stem == tag || stem.ends_with(&format!("_{tag}")) {
            stem
        } else {
            format!("{stem}_{tag}")
        }
    } else if !stem.is_empty() {
        stem
    } else {
        String::new()
    };
    build_default_filename_prefix(subdir, &combined, fallback_tag)
}

/// Choose a non-colliding path in `dir` for `{stem}.{ext}`, appending `_2`,
/// `_3`, ... when files already exist (with a microsecond fallback after
/// [`MAX_COLLISION_ATTEMPTS`]).
pub(in crate::tools) fn unique_path_in_dir(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let stem = if stem.is_empty() { "media" } else { stem };
    let join_name = |base: &str| {
        if ext.is_empty() {
            dir.join(base)
        } else {
            dir.join(format!("{base}.{ext}"))
        }
    };
    let first = join_name(stem);
    if !first.exists() {
        return first;
    }
    let sep = if stem.ends_with('_') { "" } else { "_" };
    for n in 2..=MAX_COLLISION_ATTEMPTS {
        let cand = join_name(&format!("{stem}{sep}{n}"));
        if !cand.exists() {
            return cand;
        }
    }
    let micros = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    join_name(&format!("{stem}{sep}{micros}"))
}

/// Build a readable, stem-preserving, non-colliding output path in `dir` for
/// local media operations (e.g. `20261231_143205_cyberpunk_alley_crop.png`,
/// then `..._crop_2.png`). Keeps any existing leading timestamp on `input` so
/// derived edits sort beside their source while stripping trailing ComfyUI
/// `_00001_` counters.
pub(in crate::tools) fn unique_derived_output_path(
    dir: &Path,
    input: &Path,
    op_tag: &str,
    suffix_idx: Option<usize>,
    ext: &str,
) -> PathBuf {
    let raw_stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let no_counter = strip_comfy_counter(raw_stem);
    let clean_tag = slugify_for_filename(op_tag, 24);
    let idx_extra = suffix_idx.map_or(0, |i| i.to_string().len() + 1);
    let tag_extra = if clean_tag.is_empty() {
        0
    } else {
        clean_tag.len() + 1
    };
    let stem_budget = DERIVED_STEM_MAX_LEN
        .saturating_sub(tag_extra + idx_extra)
        .max(16);

    // Preserve safe filename chars (including case and `-`) while sanitizing
    // whitespace/punctuation so existing stems stay recognizable.
    let mut sanitized = String::with_capacity(no_counter.len().min(stem_budget + 8));
    let mut prev_sep = true;
    for ch in no_counter.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            sanitized.push(ch);
            prev_sep = false;
        } else if !prev_sep {
            sanitized.push('_');
            prev_sep = true;
        }
    }
    while sanitized.ends_with('_') {
        sanitized.pop();
    }
    if sanitized.len() > stem_budget {
        let cut = if sanitized.as_bytes().get(stem_budget) == Some(&b'_') {
            stem_budget
        } else {
            match sanitized[..stem_budget].rfind('_') {
                Some(pos) if pos >= stem_budget / 2 => pos,
                _ => stem_budget,
            }
        };
        sanitized.truncate(cut);
        while sanitized.ends_with('_') {
            sanitized.pop();
        }
    }

    let mut base = if !sanitized.is_empty() && !clean_tag.is_empty() {
        let lower = sanitized.to_ascii_lowercase();
        if lower == clean_tag || lower.ends_with(&format!("_{clean_tag}")) {
            sanitized
        } else {
            format!("{sanitized}_{clean_tag}")
        }
    } else if !sanitized.is_empty() {
        sanitized
    } else if !clean_tag.is_empty() {
        clean_tag
    } else {
        "output".to_string()
    };

    if let Some(i) = suffix_idx {
        let _ = write!(base, "_{i}");
    }

    unique_path_in_dir(dir, &base, ext)
}

/// Build a timestamped, non-colliding output path in `dir` for multi-input
/// operations that have no single source stem (e.g. `20261231_143205_concat.flac`).
pub(in crate::tools) fn unique_tagged_output_path(dir: &Path, tag: &str, ext: &str) -> PathBuf {
    let clean_tag = slugify_for_filename(tag, 32);
    let label = if clean_tag.is_empty() {
        "output"
    } else {
        clean_tag.as_str()
    };
    let stem = format!("{}_{label}", local_filename_timestamp());
    unique_path_in_dir(dir, &stem, ext)
}

fn file_matches_bytes(path: &Path, expected: &[u8]) -> Result<bool> {
    use std::io::Read as _;
    let Ok(meta) = std::fs::metadata(path) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("failed to open existing file {}", path.display()))?;
    let mut buf = [0u8; COMPARE_BUF_SIZE];
    let mut offset = 0usize;
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("failed to read existing file {}", path.display()));
            }
        };
        if offset + n > expected.len() || buf[..n] != expected[offset..offset + n] {
            return Ok(false);
        }
        offset += n;
    }
    Ok(offset == expected.len())
}

/// Atomically write `bytes` under `root` at `filename` without clobbering
/// existing files that have different content.
///
/// - If a file already exists at the destination with identical bytes, returns
///   that path (making re-downloads such as `comfyui fetch_output` idempotent).
/// - If a file exists with different bytes (e.g. ComfyUI's output directory was
///   cleared and its counter reset to `00001_`), appends `_2`, `_3`, ... (or
///   `2`, `3`, ... when the stem already ends in `_`) instead of overwriting.
/// - Writes through a temporary file in the destination directory and finalizes
///   with `persist_noclobber` so partial writes and concurrent races cannot
///   corrupt or clobber files.
pub(in crate::tools) fn write_bytes_noclobber(
    root: &Path,
    filename: &str,
    bytes: &[u8],
) -> Result<PathBuf> {
    use std::io::Write as _;

    let base_dest = dest_path(root, filename)?;
    let parent = base_dest.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot determine parent directory for '{}'",
            base_dest.display()
        )
    })?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let base_name = base_dest
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(filename);
    let (stem, ext) = match base_name.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() && !e.is_empty() => (s, e),
        _ => (base_name, ""),
    };
    let sep = if stem.ends_with('_') { "" } else { "_" };

    for attempt in 0..MAX_COLLISION_ATTEMPTS {
        let candidate_name = if attempt == 0 {
            base_name.to_string()
        } else if ext.is_empty() {
            format!("{stem}{sep}{}", attempt + 1)
        } else {
            format!("{stem}{sep}{}.{ext}", attempt + 1)
        };
        let candidate = parent.join(&candidate_name);

        if candidate.exists() {
            if file_matches_bytes(&candidate, bytes)? {
                return Ok(candidate);
            }
            continue;
        }

        let mut tmp = tempfile::Builder::new()
            .prefix(".archon-dl-")
            .tempfile_in(parent)
            .with_context(|| format!("failed to create temporary file in {}", parent.display()))?;
        tmp.write_all(bytes)
            .and_then(|()| tmp.flush())
            .with_context(|| format!("failed to write temporary download for '{filename}'"))?;

        match tmp.persist_noclobber(&candidate) {
            Ok(_) => return Ok(candidate),
            Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err.error).with_context(|| {
                    format!("failed to finalize output at {}", candidate.display())
                });
            }
        }
    }

    bail!(
        "Could not find an available filename for '{filename}' in {} after {MAX_COLLISION_ATTEMPTS} attempts",
        parent.display()
    )
}

/// Download a generated file from ComfyUI's `/view` endpoint and write it into
/// the configured output directory (`root`) without clobbering existing files.
/// Returns a specific, human-readable error on any failure so callers can
/// report *why* the download failed rather than silently falling back to the
/// remote `/view` URL.
pub(in crate::tools) async fn download_and_save(
    client: &Client,
    base: &Url,
    filename: &str,
    subfolder: &str,
    typ: &str,
    root: &Path,
    download_timeout_secs: u64,
) -> Result<PathBuf> {
    let url = view_url(base, filename, subfolder, typ);
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(download_timeout_secs))
        .send()
        .await
        .with_context(|| format!("network request to ComfyUI /view failed for '{filename}'"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("ComfyUI /view returned HTTP {status} for '{filename}'");
    }
    let bytes = resp
        .bytes()
        .await
        .with_context(|| format!("failed to read file body from ComfyUI /view for '{filename}'"))?;
    if bytes.is_empty() {
        bail!("ComfyUI /view returned an empty body for '{filename}'");
    }
    // Validate traversal before spawning blocking I/O.
    let _ = dest_path(root, filename)?;
    let root_owned = root.to_path_buf();
    let filename_owned = filename.to_string();
    tokio::task::spawn_blocking(move || write_bytes_noclobber(&root_owned, &filename_owned, &bytes))
        .await
        .map_err(|e| anyhow::anyhow!("Media download save task failed: {e}"))?
}

// ── Label formatting helpers ─────────────────────────────────────────────────

pub(in crate::tools) fn format_prompt_label_str(action: &str, prompt: &str) -> String {
    let prompt = prompt.trim();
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

pub(in crate::tools) fn format_prompt_label(action: &str, args: &Value) -> String {
    let prompt = args.get("prompt").and_then(Value::as_str).unwrap_or("");
    format_prompt_label_str(action, prompt)
}

// ── Shared LoRA / media formatting helpers (image_gen & video_gen) ──────────

/// Return `raw` trimmed, or `default` when `raw` is blank. Collapses the repeated
/// `if args.X.trim().is_empty() { DEFAULT } else { ... }` idiom in the per-tool
/// parameter resolvers.
pub(in crate::tools) fn str_or_default(raw: &str, default: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        default.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolve a multi-LoRA `loras` array into ordered [`ResolvedLora`] entries,
/// skipping blank names and applying `default_strength` where omitted. Shared by
/// `image_gen` and `video_gen` (their single-LoRA fallbacks differ and stay local).
pub(in crate::tools) fn resolve_lora_specs(
    loras: &[LoraSpec],
    default_strength: f64,
) -> Vec<ResolvedLora> {
    loras
        .iter()
        .filter(|l| !l.name.trim().is_empty())
        .map(|l| ResolvedLora {
            name: l.name.trim().to_string(),
            strength: l.strength.unwrap_or(default_strength),
            trigger: l.trigger.trim().to_string(),
        })
        .collect()
}

/// Append each LoRA's non-empty `trigger` phrase to `prompt`, comma-separated.
pub(in crate::tools) fn append_lora_triggers(prompt: &str, loras: &[ResolvedLora]) -> String {
    let mut out = prompt.to_string();
    for lora in loras {
        if !lora.trigger.is_empty() {
            out.push_str(", ");
            out.push_str(&lora.trigger);
        }
    }
    out
}

/// Chain `LoraLoaderModelOnly` nodes (in order) onto `model_in`, inserting each
/// into `graph` with a fresh id from `new_id`. Returns the final model reference
/// (or `model_in` unchanged when `loras` is empty).
pub(in crate::tools) fn chain_loras<F>(
    graph: &mut serde_json::Map<String, Value>,
    new_id: &mut F,
    model_in: Value,
    loras: &[(String, f64)],
) -> Value
where
    F: FnMut() -> String,
{
    let mut model_out = model_in;
    for (name, strength) in loras {
        let id = new_id();
        graph.insert(
            id.clone(),
            json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": name,
                    "strength_model": strength,
                    "model": model_out
                }
            }),
        );
        model_out = json!([id, 0]);
    }
    model_out
}

/// Resolve an [`InputImageSource`] to a ComfyUI server-side filename, uploading
/// local files to `/upload/image` as needed. Collapses the repeated match in the
/// `edit` / `img2img` / `img2vid` run paths.
pub(in crate::tools) async fn upload_source(
    client: &Client,
    base: &Url,
    source: InputImageSource,
    request_timeout_secs: u64,
) -> Result<String> {
    match source {
        InputImageSource::LocalUpload(path) => {
            upload_image(client, base, &path, request_timeout_secs).await
        }
        InputImageSource::ServerFilename(name) => Ok(name),
    }
}

/// Format a list of downloaded [`SavedMedia`] for display. `noun` is the label
/// prefix (`"image"` / `"video"`); `include_metadata` additionally prints the
/// ComfyUI-reported metadata block (used by `video_gen`).
pub(in crate::tools) fn format_saved_media(
    out: &mut String,
    base: &Url,
    media: &[SavedMedia],
    noun: &str,
    include_metadata: bool,
) {
    for item in media {
        let handle_tag = item
            .registry_id
            .map(|id| format!(" [i#{id}]"))
            .unwrap_or_default();
        if let Some(local) = &item.local_path {
            let _ = writeln!(out, "  {noun}: {}{handle_tag}", local.display());
        } else {
            let url = view_url(base, &item.filename, &item.subfolder, &item.typ);
            let _ = writeln!(out, "  {noun}: {}", item.filename);
            let _ = writeln!(out, "    view: {url}");
            let _ = writeln!(
                out,
                "    (could not download locally — open the URL in a browser)"
            );
            if let Some(reason) = &item.download_error {
                let _ = writeln!(out, "    reason: {reason}");
            }
        }
        if include_metadata && let Some(meta) = &item.metadata {
            let mut parts = Vec::new();
            if let (Some(w), Some(h)) = (meta.width, meta.height) {
                parts.push(format!("{w}x{h}"));
            }
            if let Some(dur) = meta.duration {
                parts.push(format!("{dur:.2}s"));
            }
            if let Some(frames) = meta.frame_count {
                if let Some(fps) = meta.fps {
                    parts.push(format!("{frames} frames @ {fps}fps"));
                } else {
                    parts.push(format!("{frames} frames"));
                }
            } else if let Some(fps) = meta.fps {
                parts.push(format!("{fps}fps"));
            }
            if !parts.is_empty() {
                let _ = writeln!(out, "    metadata: {}", parts.join(", "));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn compute_resize_plan_bypasses_on_exact_match() {
        let plan = compute_resize_plan(
            Some((1200, 1600)),
            (1200, 1600),
            "input image",
            AspectMismatchMode::CenterCrop,
        );
        assert!(!plan.needs_resize);
        assert!(plan.crop_note.is_none());
    }

    #[test]
    fn compute_resize_plan_scales_without_crop_note_on_same_aspect_or_tiny_snap() {
        // Exact 3:4 downscale: 1200x1600 -> 768x1024 (0% crop).
        let exact = compute_resize_plan(
            Some((1200, 1600)),
            (768, 1024),
            "first_frame",
            AspectMismatchMode::CenterCrop,
        );
        assert!(exact.needs_resize);
        assert!(exact.crop_note.is_none());

        // True 16:9 -> 1376x768 (~0.78% vertical trim from ×32 snap): ignored.
        let snap_16_9 = compute_resize_plan(
            Some((1920, 1080)),
            (1376, 768),
            "first_frame",
            AspectMismatchMode::CenterCrop,
        );
        assert!(snap_16_9.needs_resize);
        assert!(snap_16_9.crop_note.is_none());

        // Unknown source dimensions: defensively resize, no spurious crop note.
        let unknown = compute_resize_plan(
            None,
            (1200, 1600),
            "input image",
            AspectMismatchMode::CenterCrop,
        );
        assert!(unknown.needs_resize);
        assert!(unknown.crop_note.is_none());
    }

    #[test]
    fn compute_resize_plan_emits_crop_and_reframe_notes_on_mismatch() {
        // 16:9 landscape -> 3:4 portrait: trims left/right width (~58%).
        let crop_w = compute_resize_plan(
            Some((1920, 1080)),
            (1200, 1600),
            "input image",
            AspectMismatchMode::CenterCrop,
        );
        assert!(crop_w.needs_resize);
        let note_w = crop_w.crop_note.expect("expected width crop note");
        assert!(note_w.contains("1920x1080"), "{note_w}");
        assert!(note_w.contains("1200x1600"), "{note_w}");
        assert!(note_w.contains("~58% of width"), "{note_w}");
        assert!(note_w.contains("left/right edges"), "{note_w}");

        // 3:4 portrait -> 16:9 landscape video: trims top/bottom height (~58%).
        let crop_h = compute_resize_plan(
            Some((1200, 1600)),
            (1376, 768),
            "first_frame",
            AspectMismatchMode::CenterCrop,
        );
        assert!(crop_h.needs_resize);
        let note_h = crop_h.crop_note.expect("expected height crop note");
        assert!(note_h.contains("first_frame"), "{note_h}");
        assert!(note_h.contains("~58% of height"), "{note_h}");
        assert!(note_h.contains("top/bottom edges"), "{note_h}");

        // Edit reframe note (Option A): uncropped canvas passed to Qwen Image 2.1.
        let reframe = compute_resize_plan(
            Some((1600, 1200)),
            (1200, 1600),
            "canvas (<image1>)",
            AspectMismatchMode::Reframe,
        );
        assert!(reframe.needs_resize);
        let note_r = reframe.crop_note.expect("expected reframe note");
        assert!(note_r.contains("uncropped to Qwen Image 2.1"), "{note_r}");
        assert!(note_r.contains("1200x1600"), "{note_r}");
    }

    #[test]
    fn resolve_audio_supports_handles_attached_edited_and_session_allowlist() {
        let ws = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let attached_path = outside.path().join("external_track.flac");
        let edited_path = outside.path().join("extracted.wav");
        let generated_path = outside.path().join("cover.mp3");
        std::fs::write(&attached_path, b"flac").unwrap();
        std::fs::write(&edited_path, b"wav").unwrap();
        std::fs::write(&generated_path, b"mp3").unwrap();

        let sid = format!("sess-aud-resolve-{}", std::process::id());
        let ctx = ToolContext {
            root: dunce::canonicalize(ws.path()).unwrap(),
            max_output_size: 8192,
            active_skill: None,
            session_id: Some(sid.clone()),
            session_tools: crate::tools::SessionToolState::default(),
            config: crate::config::Config::default(),
            attachments: None,
            bg_tasks: None,
        };

        // Before attaching, the session allowlist does not include the file.
        assert!(!crate::external_files::is_session_allowed_media_path(
            &sid,
            &attached_path
        ));

        // Attach external audio -> allowlisted and resolvable via `a#1`, `last_attached_audio`, and `last_audio`.
        let a1 = crate::audio_registry::attach_audio(
            &sid,
            &attached_path,
            crate::audio_registry::AudioMetadata::default(),
        )
        .unwrap();
        assert_eq!(a1.id, 1);
        assert!(crate::external_files::is_session_allowed_media_path(
            &sid,
            &attached_path
        ));

        let canon_attached = dunce::canonicalize(&attached_path).unwrap();
        assert_eq!(
            resolve_input_audio_local(&attached_path.to_string_lossy(), &ctx).unwrap(),
            canon_attached
        );
        assert_eq!(
            resolve_input_audio_local("a#1", &ctx).unwrap(),
            canon_attached
        );
        assert_eq!(
            resolve_input_audio_local("last_attached_audio", &ctx).unwrap(),
            canon_attached
        );
        assert_eq!(
            resolve_input_audio_local("last_audio", &ctx).unwrap(),
            canon_attached
        );

        // Register edited audio -> `last_audio` now prefers edited over attached.
        let _ = crate::audio_registry::register_edited_audio(
            Some(&sid),
            edited_path.clone(),
            None,
            crate::audio_registry::AudioMetadata::default(),
        )
        .unwrap();
        let canon_edited = dunce::canonicalize(&edited_path).unwrap();
        assert_eq!(
            resolve_input_audio_local("last_edited_audio", &ctx).unwrap(),
            canon_edited
        );
        assert_eq!(
            resolve_input_audio_local("last_audio", &ctx).unwrap(),
            canon_edited
        );

        // Register generated audio -> `last_audio` now prefers generated over edited.
        let _ = crate::audio_registry::register_generated_audio(
            Some(&sid),
            generated_path.clone(),
            Some(&attached_path),
            crate::audio_registry::AudioMetadata::default(),
        )
        .unwrap();
        let canon_gen = dunce::canonicalize(&generated_path).unwrap();
        assert_eq!(
            resolve_input_audio_local("last_audio", &ctx).unwrap(),
            canon_gen
        );
        assert_eq!(resolve_input_audio_local("a#3", &ctx).unwrap(), canon_gen);
    }

    #[test]
    fn find_node_id_by_class_locates_save_nodes() {
        let graph = json!({
            "4": { "class_type": "LoadImage", "inputs": { "image": "src.png" } },
            "10": { "class_type": "SaveImage", "inputs": { "filename_prefix": "out" } },
            "19": { "class_type": "SaveVideo", "inputs": { "filename_prefix": "vid" } }
        });
        assert_eq!(
            find_node_id_by_class(&graph, "SaveImage").as_deref(),
            Some("10")
        );
        assert_eq!(
            find_node_id_by_class(&graph, "SaveVideo").as_deref(),
            Some("19")
        );
        assert_eq!(find_node_id_by_class(&graph, "SaveAudioAdvanced"), None);
    }

    #[test]
    fn select_generated_outputs_prefers_save_node_and_excludes_input_previews() {
        // BTreeMap iterates "19" before "6" lexicographically — exactly the
        // ordering that made `.last()` pick LoadVideo ("6") over SaveVideo ("19").
        let outputs = json!({
            "6": {
                "images": [{
                    "filename": "MiniMax_H3_00022_.mp4",
                    "subfolder": "",
                    "type": "input"
                }]
            },
            "7": {
                "images": [{
                    "filename": "preview_tmp.mp4",
                    "subfolder": "",
                    "type": "temp"
                }]
            },
            "19": {
                "images": [{
                    "filename": "MiniMax_H3_00002_.mp4",
                    "subfolder": "video",
                    "type": "output"
                }]
            }
        });

        let matched =
            select_generated_outputs(&outputs, &["images", "videos", "gifs"], Some("19"), true);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].node_id, "19");
        assert_eq!(matched[0].filename, "MiniMax_H3_00002_.mp4");

        // Even if a non-save node somehow emitted `type: "output"`, targeting the
        // save node ID still returns ONLY the save node's output.
        let both_output = json!({
            "6": {
                "images": [{
                    "filename": "MiniMax_H3_00022_.mp4",
                    "subfolder": "",
                    "type": "output"
                }]
            },
            "19": {
                "images": [{
                    "filename": "MiniMax_H3_00002_.mp4",
                    "subfolder": "video",
                    "type": "output"
                }]
            }
        });
        let matched_strict =
            select_generated_outputs(&both_output, &["images", "videos"], Some("19"), true);
        assert_eq!(matched_strict.len(), 1);
        assert_eq!(matched_strict[0].filename, "MiniMax_H3_00002_.mp4");

        // While still running (`allow_fallback = false`) and target save node
        // hasn't emitted yet, do not prematurely return another node's output.
        let partial = json!({
            "7": {
                "images": [{
                    "filename": "preview_tmp.mp4",
                    "subfolder": "",
                    "type": "temp"
                }]
            }
        });
        assert!(
            select_generated_outputs(&partial, &["images"], Some("19"), false).is_empty(),
            "must keep polling while target save node is pending"
        );

        // Fallback (e.g. mock server with hardcoded node ID "92") excludes
        // `type == "input"` and prefers `type == "output"` over `"temp"`.
        let fallback_outputs = json!({
            "6": {
                "images": [{ "filename": "ref.png", "subfolder": "", "type": "input" }]
            },
            "7": {
                "images": [{ "filename": "preview.png", "subfolder": "", "type": "temp" }]
            },
            "92": {
                "images": [{ "filename": "gen.png", "subfolder": "", "type": "output" }]
            }
        });
        let fallback = select_generated_outputs(&fallback_outputs, &["images"], Some("10"), true);
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].filename, "gen.png");

        // Input-only outputs never count as generated outputs.
        let input_only = json!({
            "6": {
                "images": [{ "filename": "ref.png", "subfolder": "", "type": "input" }]
            }
        });
        assert!(select_generated_outputs(&input_only, &["images"], None, true).is_empty());
    }

    #[test]
    fn record_and_register_generated_images_ignore_input_items() {
        let tmp = tempfile::tempdir().unwrap();
        let gen_path = tmp.path().join("gen.png");
        let ref_path = tmp.path().join("ref.png");
        image::RgbImage::new(8, 8).save(&gen_path).unwrap();
        image::RgbImage::new(8, 8).save(&ref_path).unwrap();

        let mut saved = vec![
            SavedMedia {
                node_id: "10".into(),
                filename: "gen.png".into(),
                subfolder: String::new(),
                typ: "output".into(),
                local_path: Some(gen_path.clone()),
                download_error: None,
                metadata: None,
                registry_id: None,
            },
            SavedMedia {
                node_id: "4".into(),
                filename: "ref.png".into(),
                subfolder: String::new(),
                typ: "input".into(),
                local_path: Some(ref_path.clone()),
                download_error: None,
                metadata: None,
                registry_id: None,
            },
        ];

        let sid = "test-ignore-input-images";
        record_generated_images(Some(sid), &saved);
        assert_eq!(
            last_generated_image(sid).as_deref(),
            Some(gen_path.as_path())
        );

        let reg = crate::attachments::SessionImageRegistry::new().unwrap();
        register_generated_images_in_registry(&reg, Some(sid), &mut saved, None);
        assert!(saved[0].registry_id.is_some());
        assert!(saved[1].registry_id.is_none());
    }

    #[test]
    fn slugify_for_filename_normalizes_and_truncates_on_word_boundary() {
        assert_eq!(
            slugify_for_filename("Cyberpunk Alley in Rain!! (neon lights)", 36),
            "cyberpunk_alley_in_rain_neon_lights"
        );
        // Word-boundary truncation when exceeding max_len.
        assert_eq!(
            slugify_for_filename("a dramatic cinematic shot of mountain peaks at dawn", 24),
            "a_dramatic_cinematic"
        );
        // Non-ASCII / punctuation-only text returns empty so callers fall back.
        assert_eq!(slugify_for_filename("!!! --- 日本語", 36), "");
        // Single long token truncates hard at max_len.
        assert_eq!(
            slugify_for_filename("abcdefghijklmnopqrstuvwxyz", 10),
            "abcdefghij"
        );
    }

    #[test]
    fn strip_comfy_counter_and_clean_stem_strip_generated_clutter() {
        assert_eq!(
            strip_comfy_counter("20261231_143205_cyberpunk_alley_00001_"),
            "20261231_143205_cyberpunk_alley"
        );
        assert_eq!(strip_comfy_counter("Krea2_turbo_00012"), "Krea2_turbo");
        // Short numeric suffixes like scene_2 are preserved.
        assert_eq!(strip_comfy_counter("scene_2"), "scene_2");

        assert_eq!(
            clean_stem_for_slug("/tmp/20261231_143205_cyberpunk_alley_00001_.png", 36),
            "cyberpunk_alley"
        );
        assert_eq!(
            clean_stem_for_slug("audio/frogs_theme.mp3", 36),
            "frogs_theme"
        );
    }

    #[test]
    fn resolve_and_build_filename_prefixes_format_timestamp_slug_and_overrides() {
        // Explicit override is returned verbatim (trimmed).
        assert_eq!(
            resolve_filename_prefix("  my_custom_shot  ", Some("video"), "prompt", "fallback"),
            "my_custom_shot"
        );

        let p = resolve_filename_prefix("", None, "Neon Tokyo street at night", "krea2");
        let (ts, rest) = p.split_at(16);
        assert_eq!(ts.as_bytes()[8], b'_');
        assert_eq!(ts.as_bytes()[15], b'_');
        assert!(ts[0..8].bytes().all(|b| b.is_ascii_digit()));
        assert!(ts[9..15].bytes().all(|b| b.is_ascii_digit()));
        assert_eq!(rest, "neon_tokyo_street_at_night");

        // Subdir is preserved for video/audio workflows.
        let v = resolve_filename_prefix("", Some("video"), "Ocean waves crashing", "minimax_h3");
        assert!(v.starts_with("video/"));
        assert!(v.ends_with("_ocean_waves_crashing"));

        // Non-ASCII prompt falls back cleanly to workflow tag.
        let fb = resolve_filename_prefix("", Some("audio"), "♪♪♪", "YuE2_cover");
        assert!(fb.starts_with("audio/"));
        assert!(fb.ends_with("_yue2_cover"));

        // Stem + op avoids duplicating the op tag.
        let up = build_stem_op_prefix(
            None,
            "20261231_143205_cyberpunk_alley_00001_.png",
            "upscale",
            "seedvr2_upscale",
        );
        assert!(up.ends_with("_cyberpunk_alley_upscale"));
        let up_again = build_stem_op_prefix(
            None,
            "20261231_143500_cyberpunk_alley_upscale_00001_.png",
            "upscale",
            "seedvr2_upscale",
        );
        assert!(up_again.ends_with("_cyberpunk_alley_upscale"));
    }

    #[test]
    fn unique_derived_output_path_preserves_stem_and_avoids_collisions() {
        let dir = tempfile::tempdir().unwrap();
        let src = Path::new("/cache/20261231_143205_cyberpunk_alley_00001_.png");

        let p1 = unique_derived_output_path(dir.path(), src, "crop", None, "png");
        assert_eq!(
            p1.file_name().and_then(|n| n.to_str()),
            Some("20261231_143205_cyberpunk_alley_crop.png")
        );
        std::fs::write(&p1, b"crop1").unwrap();

        let p2 = unique_derived_output_path(dir.path(), src, "crop", None, "png");
        assert_eq!(
            p2.file_name().and_then(|n| n.to_str()),
            Some("20261231_143205_cyberpunk_alley_crop_2.png")
        );

        // Chaining the same op on the already-cropped file does not produce `_crop_crop`.
        let p3 = unique_derived_output_path(dir.path(), &p1, "crop", None, "png");
        assert_eq!(
            p3.file_name().and_then(|n| n.to_str()),
            Some("20261231_143205_cyberpunk_alley_crop_2.png")
        );

        // Multi-output index suffix (e.g. face_crop).
        let pf = unique_derived_output_path(dir.path(), src, "face_crop", Some(0), "png");
        assert_eq!(
            pf.file_name().and_then(|n| n.to_str()),
            Some("20261231_143205_cyberpunk_alley_face_crop_0.png")
        );
    }

    #[test]
    fn write_bytes_noclobber_is_idempotent_and_suffixes_collisions() {
        let dir = tempfile::tempdir().unwrap();

        let p1 = write_bytes_noclobber(dir.path(), "Krea2_turbo_00001_.png", b"image-v1").unwrap();
        assert_eq!(p1, dir.path().join("Krea2_turbo_00001_.png"));
        assert_eq!(std::fs::read(&p1).unwrap(), b"image-v1");

        // Re-downloading identical bytes returns the existing file without duplicating.
        let p1_again =
            write_bytes_noclobber(dir.path(), "Krea2_turbo_00001_.png", b"image-v1").unwrap();
        assert_eq!(p1_again, p1);

        // Different bytes with the same filename (e.g. ComfyUI counter reset) must NOT clobber.
        // Trailing `_` in ComfyUI stem avoids producing a double underscore (`__2`).
        let p2 = write_bytes_noclobber(dir.path(), "Krea2_turbo_00001_.png", b"image-v2").unwrap();
        assert_eq!(p2, dir.path().join("Krea2_turbo_00001_2.png"));
        assert_eq!(std::fs::read(&p1).unwrap(), b"image-v1");
        assert_eq!(std::fs::read(&p2).unwrap(), b"image-v2");

        // Normal stem without trailing `_` gets `_2`.
        let n1 = write_bytes_noclobber(dir.path(), "clip.mp4", b"vid-1").unwrap();
        let n2 = write_bytes_noclobber(dir.path(), "clip.mp4", b"vid-2").unwrap();
        assert_eq!(n1, dir.path().join("clip.mp4"));
        assert_eq!(n2, dir.path().join("clip_2.mp4"));

        // Path traversal is still rejected.
        assert!(write_bytes_noclobber(dir.path(), "../escape.png", b"x").is_err());
    }
}
