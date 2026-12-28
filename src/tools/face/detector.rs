//! SCRFD ONNX face detector built on `ort` (ONNX Runtime, CPU).
//!
//! Supports standard InsightFace SCRFD models (`det_10g.onnx` from `buffalo_l`,
//! `det_2.5g.onnx` from `buffalo_s`, `det_500m.onnx`, etc.) with FPN strides
//! `[8, 16, 32]` (and optional 5-level `[8, 16, 32, 64, 128]`), returning
//! bounding boxes, confidence scores, and 5-point facial landmarks
//! (`left_eye`, `right_eye`, `nose`, `left_mouth`, `right_mouth`).

use crate::config::FaceSettings;
use crate::tools::knowledge::sha256_hex;
use anyhow::{Context, Result, anyhow, bail};
use image::{DynamicImage, GenericImageView, imageops::FilterType};
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Upper bound on downloaded ONNX model size (320 MiB; covers `w600k_r50.onnx` at ~166 MiB).
pub(crate) const MAX_MODEL_DOWNLOAD_BYTES: usize = 320 * 1024 * 1024;
const MODEL_DOWNLOAD_TIMEOUT_SECS: u64 = 300;

#[derive(Debug, Clone, Copy)]
pub(crate) struct KnownDetectorModel {
    pub filename: &'static str,
    pub urls: &'static [&'static str],
    pub sha256: &'static str,
}

/// Verified InsightFace SCRFD ONNX models eligible for automatic on-demand download.
const KNOWN_DETECTOR_MODELS: &[KnownDetectorModel] = &[
    KnownDetectorModel {
        filename: "det_10g.onnx",
        urls: &[
            "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx",
            "https://huggingface.co/immich-app/buffalo_l/resolve/main/detection/model.onnx",
        ],
        sha256: "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    },
    KnownDetectorModel {
        filename: "det_2.5g.onnx",
        urls: &["https://huggingface.co/immich-app/buffalo_m/resolve/main/detection/model.onnx"],
        sha256: "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9",
    },
    KnownDetectorModel {
        filename: "det_500m.onnx",
        urls: &["https://huggingface.co/immich-app/buffalo_s/resolve/main/detection/model.onnx"],
        sha256: "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
    },
];

pub(crate) fn lookup_known_detector(model_path: &Path) -> Option<&'static KnownDetectorModel> {
    let fname = model_path.file_name()?.to_str()?;
    KNOWN_DETECTOR_MODELS
        .iter()
        .find(|m| m.filename.eq_ignore_ascii_case(fname))
}

pub(crate) fn manual_install_hint(model_path: &Path) -> String {
    let parent = model_path
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.local/share/archon/models/face".into());
    let dest = model_path.display();
    let url = lookup_known_detector(model_path)
        .and_then(|spec| spec.urls.first().copied())
        .unwrap_or(KNOWN_DETECTOR_MODELS[0].urls[0]);

    format!(
        "To install manually:\n  \
         mkdir -p \"{parent}\"\n  \
         curl -L --fail -o \"{dest}\" \"{url}\"\n\
         Or point `[face]` (`model_dir` / `detector_model`) in ~/.config/archon/config.toml at an existing InsightFace SCRFD `.onnx` file (e.g. `det_10g.onnx`, `det_2.5g.onnx`, or `det_500m.onnx`)."
    )
}

static MODEL_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn download_lock() -> &'static tokio::sync::Mutex<()> {
    MODEL_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Download an ONNX model from the first succeeding URL in `urls`, verify its
/// SHA-256 digest, and atomically move it into `dest`. `max_bytes` bounds the
/// accepted remote/downloaded size (callers pass their own cap; face models use
/// [`MAX_MODEL_DOWNLOAD_BYTES`]).
pub(crate) async fn download_and_verify_model(
    urls: &[&str],
    expected_sha256: &str,
    dest: &Path,
    max_bytes: usize,
) -> Result<()> {
    if urls.is_empty() {
        bail!("No download URLs configured for '{}'.", dest.display());
    }
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("Cannot create model directory '{}'", parent.display()))?;
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(MODEL_DOWNLOAD_TIMEOUT_SECS))
        .user_agent("archon-face/1.0")
        .build()
        .context("Failed to build HTTP client for face model download")?;

    let mut errors: Vec<String> = Vec::new();
    for &url in urls {
        match fetch_and_verify_single(&client, url, expected_sha256, dest, max_bytes).await {
            Ok(()) => return Ok(()),
            Err(e) => {
                tracing::warn!(url, error = %e, "Face model download attempt failed");
                errors.push(format!("{url}: {e}"));
            }
        }
    }

    bail!(
        "All download sources failed:\n  - {}",
        errors.join("\n  - ")
    )
}

async fn fetch_and_verify_single(
    client: &reqwest::Client,
    url: &str,
    expected_sha256: &str,
    dest: &Path,
    max_bytes: usize,
) -> Result<()> {
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("HTTP request failed for {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("HTTP {status}");
    }
    if let Some(len) = resp.content_length()
        && len as usize > max_bytes
    {
        bail!("Remote file size ({len} bytes) exceeds maximum allowed ({max_bytes} bytes)");
    }

    let bytes = resp
        .bytes()
        .await
        .with_context(|| format!("Failed reading response body from {url}"))?;
    if bytes.is_empty() {
        bail!("Downloaded file was empty");
    }
    if bytes.len() > max_bytes {
        bail!(
            "Downloaded size ({} bytes) exceeds maximum allowed ({max_bytes} bytes)",
            bytes.len()
        );
    }

    let actual_sha = sha256_hex(&bytes);
    if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
        bail!("SHA-256 mismatch (expected {expected_sha256}, got {actual_sha})");
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_name = format!(
        ".{}.{}.{ts}.part",
        dest.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.onnx"),
        std::process::id()
    );
    let tmp_path = dest.with_file_name(tmp_name);

    if let Err(e) = fs::write(&tmp_path, &bytes) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "Failed writing temporary model file '{}'",
                tmp_path.display()
            )
        });
    }
    if let Err(e) = fs::rename(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "Failed moving downloaded model into place at '{}'",
                dest.display()
            )
        });
    }
    Ok(())
}

/// Ensure the configured SCRFD detector `.onnx` file exists on disk.
///
/// If missing and `settings.auto_download` is enabled for a known InsightFace
/// model (`det_10g.onnx`, `det_2.5g.onnx`, `det_500m.onnx`), downloads and
/// SHA-256 verifies it automatically on first use. Otherwise returns an error
/// with exact manual download and `[face]` config instructions.
pub async fn ensure_detector_model(settings: &FaceSettings) -> Result<PathBuf> {
    let model_path = settings.resolved_detector_path();
    if model_path.is_file() {
        return Ok(model_path);
    }

    let Some(spec) = lookup_known_detector(&model_path) else {
        bail!(
            "SCRFD face detector model not found at '{}'.\n\
             Automatic download is only available for known InsightFace models (`det_10g.onnx`, `det_2.5g.onnx`, `det_500m.onnx`).\n{}",
            model_path.display(),
            manual_install_hint(&model_path)
        );
    };

    if !settings.auto_download {
        bail!(
            "SCRFD face detector model not found at '{}' (`face.auto_download` is disabled).\n{}",
            model_path.display(),
            manual_install_hint(&model_path)
        );
    }

    let _guard = download_lock().lock().await;
    if model_path.is_file() {
        return Ok(model_path);
    }

    tracing::info!(
        model = spec.filename,
        dest = %model_path.display(),
        "Auto-downloading SCRFD face detector model"
    );
    if let Err(e) = download_and_verify_model(
        spec.urls,
        spec.sha256,
        &model_path,
        MAX_MODEL_DOWNLOAD_BYTES,
    )
    .await
    {
        bail!(
            "SCRFD face detector model not found at '{}' and automatic download failed: {e}\n{}",
            model_path.display(),
            manual_install_hint(&model_path)
        );
    }

    Ok(model_path)
}

/// A single detected face in original image pixel coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceDetection {
    /// Bounding box `[x1, y1, x2, y2]` in original image pixel coordinates,
    /// clamped to `[0, width] × [0, height]`.
    pub bbox: [f32; 4],
    /// Detection confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// 5-point facial landmarks when the model emits keypoints:
    /// `[left_eye, right_eye, nose, left_mouth, right_mouth]`.
    pub landmarks: Option<[[f32; 2]; 5]>,
}

impl FaceDetection {
    #[inline]
    pub fn width(&self) -> f32 {
        (self.bbox[2] - self.bbox[0]).max(0.0)
    }

    #[inline]
    pub fn height(&self) -> f32 {
        (self.bbox[3] - self.bbox[1]).max(0.0)
    }

    #[inline]
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }
}

/// Runtime parameters for a single SCRFD inference pass.
#[derive(Debug, Clone, Copy)]
pub struct DetectOptions {
    pub min_confidence: f32,
    pub nms_iou: f32,
    pub input_size: u32,
}

impl DetectOptions {
    pub fn from_settings(
        settings: &FaceSettings,
        min_confidence: Option<f32>,
        nms_iou: Option<f32>,
    ) -> Self {
        let min_conf = min_confidence
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.01, 0.99))
            .unwrap_or_else(|| settings.effective_min_confidence());
        let iou = nms_iou
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.05, 0.99))
            .unwrap_or_else(|| settings.effective_nms_iou());
        Self {
            min_confidence: min_conf,
            nms_iou: iou,
            input_size: settings.effective_input_size(),
        }
    }
}

// ── Shared ORT environment & lazy detector session cache ─────────────────────

static SHARED_ORT_ENV: OnceLock<Mutex<Option<Environment>>> = OnceLock::new();

/// Initialize (once) and borrow the process-wide ONNX Runtime [`Environment`]
/// shared by both the SCRFD detector and ArcFace recognizer sessions.
pub(crate) fn with_shared_ort_env<T>(f: impl FnOnce(&Environment) -> Result<T>) -> Result<T> {
    let lock = SHARED_ORT_ENV.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| anyhow!("ONNX Runtime environment lock poisoned"))?;
    if guard.is_none() {
        let env = ort::init()
            .with_name("archon-face")
            .build()
            .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
        *guard = Some(env);
    }
    let env = guard
        .as_ref()
        .ok_or_else(|| anyhow!("ONNX Runtime environment not initialized"))?;
    f(env)
}

struct DetectorCache {
    cached: Option<CachedSession>,
}

struct CachedSession {
    model_path: PathBuf,
    threads: usize,
    input_name: String,
    session: Session,
}

static DETECTOR_CACHE: OnceLock<Mutex<DetectorCache>> = OnceLock::new();

fn cache_mutex() -> &'static Mutex<DetectorCache> {
    DETECTOR_CACHE.get_or_init(|| Mutex::new(DetectorCache { cached: None }))
}

fn ensure_session<'a>(
    cache: &'a mut DetectorCache,
    model_path: &Path,
    threads: usize,
) -> Result<&'a mut CachedSession> {
    if !model_path.is_file() {
        bail!(
            "SCRFD face detector model not found at '{}'.\n{}",
            model_path.display(),
            manual_install_hint(model_path)
        );
    }

    let needs_reload = match &cache.cached {
        Some(existing) => existing.model_path != model_path || existing.threads != threads,
        None => true,
    };

    if needs_reload {
        let session = with_shared_ort_env(|env| {
            let mut builder = Session::builder(env)
                .map_err(|e| anyhow!("Failed to create ONNX Runtime session builder: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("Failed to set ONNX optimization level: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| anyhow!("Failed to set ONNX intra-op threads ({threads}): {e}"))?;

            builder.commit_from_file(model_path).map_err(|e| {
                anyhow!(
                    "Failed to load SCRFD ONNX model '{}': {e}",
                    model_path.display()
                )
            })
        })?;

        let input_name = session
            .inputs()
            .first()
            .map(|outlet| outlet.name().to_string())
            .ok_or_else(|| {
                anyhow!(
                    "ONNX model '{}' has no declared inputs",
                    model_path.display()
                )
            })?;

        cache.cached = Some(CachedSession {
            model_path: model_path.to_path_buf(),
            threads,
            input_name,
            session,
        });
    }

    cache
        .cached
        .as_mut()
        .ok_or_else(|| anyhow!("Cached SCRFD session unavailable"))
}

// ── Public entry point ───────────────────────────────────────────────────────

/// Run SCRFD face detection on `img` using the configured ONNX model.
pub fn detect_faces(
    img: &DynamicImage,
    settings: &FaceSettings,
    opts: DetectOptions,
) -> Result<Vec<FaceDetection>> {
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        bail!("Cannot run face detection on a zero-sized image ({orig_w}x{orig_h}).");
    }

    let model_path = settings.resolved_detector_path();
    let threads = settings.effective_threads();
    let prep = preprocess_scrfd(img, opts.input_size);

    let input_tensor = Tensor::from_array((
        [
            1usize,
            3,
            prep.input_size as usize,
            prep.input_size as usize,
        ],
        prep.nchw,
    ))
    .map_err(|e| anyhow!("Failed to construct ONNX input tensor: {e}"))?;

    let mut guard = cache_mutex()
        .lock()
        .map_err(|_| anyhow!("Face detector session lock poisoned"))?;
    let cached = ensure_session(&mut guard, &model_path, threads)?;
    let input_name = cached.input_name.clone();

    let outputs = cached
        .session
        .run(ort::inputs![input_name => input_tensor])
        .map_err(|e| anyhow!("SCRFD ONNX inference failed: {e}"))?;

    let mut raw_tensors: Vec<RawOutputTensor> = Vec::with_capacity(outputs.len());
    for (_, val) in outputs.iter() {
        let (shape, data) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract f32 output tensor from SCRFD model: {e}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        raw_tensors.push(RawOutputTensor {
            dims,
            data: data.to_vec(),
        });
    }
    drop(outputs);
    drop(guard);

    decode_scrfd_outputs(
        &raw_tensors,
        prep.input_size,
        prep.scale_x,
        prep.scale_y,
        orig_w,
        orig_h,
        opts.min_confidence,
        opts.nms_iou,
    )
    .context("Failed to decode SCRFD model outputs")
}

// ── Preprocessing ────────────────────────────────────────────────────────────

pub(crate) struct PreprocessedInput {
    pub input_size: u32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub nchw: Vec<f32>,
}

/// Top-left zero-padded aspect-preserving resize to `input_size × input_size`,
/// converted to RGB NCHW normalized as `(pixel - 127.5) / 128.0` (exact match
/// to InsightFace `scrfd.py` `blobFromImage(..., 1/128, ..., (127.5, 127.5, 127.5), swapRB=True)`).
pub(crate) fn preprocess_scrfd(img: &DynamicImage, input_size: u32) -> PreprocessedInput {
    let (orig_w, orig_h) = img.dimensions();
    let im_ratio = orig_h as f64 / orig_w as f64;
    let (new_w, new_h) = if im_ratio > 1.0 {
        let nh = input_size;
        let nw = ((f64::from(nh) / im_ratio).floor() as u32).clamp(1, input_size);
        (nw, nh)
    } else {
        let nw = input_size;
        let nh = ((f64::from(nw) * im_ratio).floor() as u32).clamp(1, input_size);
        (nw, nh)
    };

    let scale_x = new_w as f32 / orig_w as f32;
    let scale_y = new_h as f32 / orig_h as f32;

    let resized = img
        .resize_exact(new_w, new_h, FilterType::Triangle)
        .to_rgb8();

    let side = input_size as usize;
    let plane = side * side;
    // Zero-padded region has raw pixel 0 -> (0.0 - 127.5) / 128.0.
    let pad_val = -127.5_f32 / 128.0_f32;
    let mut nchw = vec![pad_val; 3 * plane];

    let raw = resized.as_raw();
    let rw = new_w as usize;
    let rh = new_h as usize;

    let (r_plane, rest) = nchw.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    for y in 0..rh {
        let dst_row = y * side;
        let src_row = y * rw * 3;
        for x in 0..rw {
            let si = src_row + x * 3;
            let di = dst_row + x;
            r_plane[di] = (f32::from(raw[si]) - 127.5) / 128.0;
            g_plane[di] = (f32::from(raw[si + 1]) - 127.5) / 128.0;
            b_plane[di] = (f32::from(raw[si + 2]) - 127.5) / 128.0;
        }
    }

    PreprocessedInput {
        input_size,
        scale_x,
        scale_y,
        nchw,
    }
}

// ── SCRFD Output Decoding & NMS ──────────────────────────────────────────────

pub(crate) struct RawOutputTensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

struct StrideOutputs<'a> {
    stride: usize,
    num_anchors: usize,
    scores: Option<&'a [f32]>,
    bboxes: Option<&'a [f32]>,
    kps: Option<&'a [f32]>,
}

/// Normalize tensor dims like `[1, N, C]` or `[N, C]` or `[N]` into `(rows, cols)`.
fn tensor_rows_cols(dims: &[usize], len: usize) -> Option<(usize, usize)> {
    match dims {
        [n] => Some((*n, 1)),
        [n, c] => Some((*n, *c)),
        [1, n, c] => Some((*n, *c)),
        [b, n, c] if *b * *n * *c == len && *b == 1 => Some((*n, *c)),
        _ => None,
    }
}

/// Infer `(stride, num_anchors)` from the row count for a square `input_size`.
fn infer_stride_and_anchors(rows: usize, input_size: usize) -> Option<(usize, usize)> {
    const CANDIDATE_STRIDES: &[usize] = &[8, 16, 32, 64, 128];
    const CANDIDATE_ANCHORS: &[usize] = &[2, 1];
    for &num_anchors in CANDIDATE_ANCHORS {
        for &stride in CANDIDATE_STRIDES {
            if !input_size.is_multiple_of(stride) {
                continue;
            }
            let grid = input_size / stride;
            if grid * grid * num_anchors == rows {
                return Some((stride, num_anchors));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_scrfd_outputs(
    tensors: &[RawOutputTensor],
    input_size: u32,
    scale_x: f32,
    scale_y: f32,
    orig_w: u32,
    orig_h: u32,
    min_confidence: f32,
    nms_iou: f32,
) -> Result<Vec<FaceDetection>> {
    let side = input_size as usize;
    let mut by_stride: BTreeMap<usize, StrideOutputs<'_>> = BTreeMap::new();

    for t in tensors {
        let Some((rows, cols)) = tensor_rows_cols(&t.dims, t.data.len()) else {
            continue;
        };
        if rows * cols != t.data.len() {
            continue;
        }
        let Some((stride, num_anchors)) = infer_stride_and_anchors(rows, side) else {
            continue;
        };
        let entry = by_stride.entry(stride).or_insert(StrideOutputs {
            stride,
            num_anchors,
            scores: None,
            bboxes: None,
            kps: None,
        });
        match cols {
            1 => entry.scores = Some(&t.data),
            4 => entry.bboxes = Some(&t.data),
            10 => entry.kps = Some(&t.data),
            _ => {}
        }
    }

    if by_stride.is_empty() {
        bail!(
            "Unrecognized ONNX output layout (expected SCRFD score/bbox tensors for strides [8, 16, 32] at input_size={input_size})"
        );
    }

    let max_x = orig_w as f32;
    let max_y = orig_h as f32;
    let mut candidates: Vec<FaceDetection> = Vec::new();

    for level in by_stride.values() {
        let (Some(scores), Some(bboxes)) = (level.scores, level.bboxes) else {
            continue;
        };
        let stride_f = level.stride as f32;
        let fw = side / level.stride;
        let num_anchors = level.num_anchors;

        for (idx, &score) in scores.iter().enumerate() {
            if !score.is_finite() || score < min_confidence {
                continue;
            }
            let cell = idx / num_anchors;
            let cx = (cell % fw) as f32 * stride_f;
            let cy = (cell / fw) as f32 * stride_f;

            let b = idx * 4;
            let x1 = ((cx - bboxes[b] * stride_f) / scale_x).clamp(0.0, max_x);
            let y1 = ((cy - bboxes[b + 1] * stride_f) / scale_y).clamp(0.0, max_y);
            let x2 = ((cx + bboxes[b + 2] * stride_f) / scale_x).clamp(0.0, max_x);
            let y2 = ((cy + bboxes[b + 3] * stride_f) / scale_y).clamp(0.0, max_y);

            if x2 <= x1 || y2 <= y1 {
                continue;
            }

            let landmarks = level.kps.map(|kps| {
                let k = idx * 10;
                let mut pts = [[0.0_f32; 2]; 5];
                for (p, pt) in pts.iter_mut().enumerate() {
                    pt[0] = ((cx + kps[k + p * 2] * stride_f) / scale_x).clamp(0.0, max_x);
                    pt[1] = ((cy + kps[k + p * 2 + 1] * stride_f) / scale_y).clamp(0.0, max_y);
                }
                pts
            });

            candidates.push(FaceDetection {
                bbox: [x1, y1, x2, y2],
                score,
                landmarks,
            });
        }
    }

    let mut kept = nms(candidates, nms_iou);
    sort_detections_primary_first(&mut kept);
    Ok(kept)
}

/// Compute Intersection-over-Union of two `[x1, y1, x2, y2]` bounding boxes.
pub(crate) fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Standard greedy Non-Maximum Suppression sorted by confidence descending.
pub(crate) fn nms(mut dets: Vec<FaceDetection>, iou_threshold: f32) -> Vec<FaceDetection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<FaceDetection> = Vec::with_capacity(dets.len());
    for det in dets {
        let suppressed = kept
            .iter()
            .any(|k| bbox_iou(k.bbox, det.bbox) > iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }
    kept
}

/// Deterministic ordering: largest face area first (so index `0` is always the
/// primary/largest face), breaking ties by score descending, then `x1` ascending.
pub(crate) fn sort_detections_primary_first(dets: &mut [FaceDetection]) {
    dets.sort_by(|a, b| {
        b.area()
            .total_cmp(&a.area())
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
    });
}
