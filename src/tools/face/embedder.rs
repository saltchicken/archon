//! ArcFace ONNX face recognition embedder built on `ort` (ONNX Runtime, CPU).
//!
//! Supports InsightFace ArcFace recognition models (`w600k_r50.onnx` from
//! `buffalo_l` by default, plus lightweight `w600k_mbf.onnx` from `buffalo_s`),
//! turning aligned `112×112` face crops into L2-normalized 512-dim identity
//! embeddings for `compare`, `rank`, and `cluster`.

use super::{
    align::align_arcface_112,
    detector::{
        FaceDetection, KnownDetectorModel, MAX_MODEL_DOWNLOAD_BYTES, download_and_verify_model,
        with_shared_ort_env,
    },
};
use crate::config::FaceSettings;
use anyhow::{Result, anyhow, bail};
use image::{DynamicImage, GenericImageView, RgbaImage, imageops::FilterType};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

/// Canonical ArcFace input edge length (112×112 RGB).
pub const ARCFACE_INPUT_SIZE: u32 = 112;

/// A detected face paired with its L2-normalized ArcFace identity embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedFace {
    pub detection: FaceDetection,
    pub embedding: Vec<f32>,
}

/// Verified InsightFace ArcFace ONNX models eligible for automatic on-demand download.
const KNOWN_RECOGNIZER_MODELS: &[KnownDetectorModel] = &[
    KnownDetectorModel {
        filename: "w600k_r50.onnx",
        urls: &[
            "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
            "https://huggingface.co/immich-app/buffalo_l/resolve/main/recognition/model.onnx",
        ],
        sha256: "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    },
    KnownDetectorModel {
        filename: "w600k_mbf.onnx",
        urls: &["https://huggingface.co/immich-app/buffalo_s/resolve/main/recognition/model.onnx"],
        sha256: "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
    },
];

pub(crate) fn lookup_known_recognizer(model_path: &Path) -> Option<&'static KnownDetectorModel> {
    let fname = model_path.file_name()?.to_str()?;
    KNOWN_RECOGNIZER_MODELS
        .iter()
        .find(|m| m.filename.eq_ignore_ascii_case(fname))
}

pub(crate) fn manual_recognizer_install_hint(model_path: &Path) -> String {
    let parent = model_path
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.local/share/archon/models/face".into());
    let dest = model_path.display();
    let url = lookup_known_recognizer(model_path)
        .and_then(|spec| spec.urls.first().copied())
        .unwrap_or(KNOWN_RECOGNIZER_MODELS[0].urls[0]);

    format!(
        "To install manually:\n  \
         mkdir -p \"{parent}\"\n  \
         curl -L --fail -o \"{dest}\" \"{url}\"\n\
         Or point `[face]` (`model_dir` / `recognizer_model`) in ~/.config/archon/config.toml at an existing InsightFace ArcFace `.onnx` file (e.g. `w600k_r50.onnx` or `w600k_mbf.onnx`)."
    )
}

static RECOGNIZER_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn download_lock() -> &'static tokio::sync::Mutex<()> {
    RECOGNIZER_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Ensure the configured ArcFace recognizer `.onnx` file exists on disk.
///
/// If missing and `settings.auto_download` is enabled for a known InsightFace
/// recognizer (`w600k_r50.onnx`, `w600k_mbf.onnx`), downloads and SHA-256
/// verifies it automatically on first use.
pub async fn ensure_recognizer_model(settings: &FaceSettings) -> Result<PathBuf> {
    let model_path = settings.resolved_recognizer_path();
    if model_path.is_file() {
        return Ok(model_path);
    }

    let Some(spec) = lookup_known_recognizer(&model_path) else {
        bail!(
            "ArcFace recognition model not found at '{}'.\n\
             Automatic download is only available for known InsightFace models (`w600k_r50.onnx`, `w600k_mbf.onnx`).\n{}",
            model_path.display(),
            manual_recognizer_install_hint(&model_path)
        );
    };

    if !settings.auto_download {
        bail!(
            "ArcFace recognition model not found at '{}' (`face.auto_download` is disabled).\n{}",
            model_path.display(),
            manual_recognizer_install_hint(&model_path)
        );
    }

    let _guard = download_lock().lock().await;
    if model_path.is_file() {
        return Ok(model_path);
    }

    tracing::info!(
        model = spec.filename,
        dest = %model_path.display(),
        "Auto-downloading ArcFace face recognition model"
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
            "ArcFace recognition model not found at '{}' and automatic download failed: {e}\n{}",
            model_path.display(),
            manual_recognizer_install_hint(&model_path)
        );
    }

    Ok(model_path)
}

// ── Lazy recognizer session cache ────────────────────────────────────────────

struct RecognizerCache {
    cached: Option<CachedRecognizer>,
}

struct CachedRecognizer {
    model_path: PathBuf,
    threads: usize,
    input_name: String,
    session: Session,
}

static RECOGNIZER_CACHE: OnceLock<Mutex<RecognizerCache>> = OnceLock::new();

fn recognizer_mutex() -> &'static Mutex<RecognizerCache> {
    RECOGNIZER_CACHE.get_or_init(|| Mutex::new(RecognizerCache { cached: None }))
}

fn ensure_recognizer_session<'a>(
    cache: &'a mut RecognizerCache,
    model_path: &Path,
    threads: usize,
) -> Result<&'a mut CachedRecognizer> {
    if !model_path.is_file() {
        bail!(
            "ArcFace recognition model not found at '{}'.\n{}",
            model_path.display(),
            manual_recognizer_install_hint(model_path)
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
                    "Failed to load ArcFace ONNX model '{}': {e}",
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
                    "ArcFace ONNX model '{}' has no declared inputs",
                    model_path.display()
                )
            })?;

        cache.cached = Some(CachedRecognizer {
            model_path: model_path.to_path_buf(),
            threads,
            input_name,
            session,
        });
    }

    cache
        .cached
        .as_mut()
        .ok_or_else(|| anyhow!("Cached ArcFace session unavailable"))
}

// ── Preprocessing & vector math ──────────────────────────────────────────────

/// Convert a `112×112` aligned face crop into ArcFace's RGB NCHW `[1, 3, 112, 112]`
/// tensor normalized as `(pixel - 127.5) / 127.5` (exact match to InsightFace
/// `ArcFaceONNX::get_feat` with `input_mean = 127.5`, `input_std = 127.5`, `swapRB = True`).
pub(crate) fn preprocess_arcface(aligned: &RgbaImage) -> Vec<f32> {
    let side = ARCFACE_INPUT_SIZE as usize;
    let img_112 = if aligned.width() == ARCFACE_INPUT_SIZE && aligned.height() == ARCFACE_INPUT_SIZE
    {
        std::borrow::Cow::Borrowed(aligned)
    } else {
        std::borrow::Cow::Owned(image::imageops::resize(
            aligned,
            ARCFACE_INPUT_SIZE,
            ARCFACE_INPUT_SIZE,
            FilterType::Triangle,
        ))
    };

    let plane = side * side;
    let mut nchw = vec![0.0_f32; 3 * plane];
    let (r_plane, rest) = nchw.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    let raw = img_112.as_raw();
    for i in 0..plane {
        let si = i * 4;
        r_plane[i] = (f32::from(raw[si]) - 127.5) / 127.5;
        g_plane[i] = (f32::from(raw[si + 1]) - 127.5) / 127.5;
        b_plane[i] = (f32::from(raw[si + 2]) - 127.5) / 127.5;
    }
    nchw
}

/// Normalize an embedding vector in place to unit L2 length.
pub fn l2_normalize(vec: &mut [f32]) -> Result<()> {
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        bail!("Cannot L2-normalize zero or non-finite face embedding");
    }
    for v in vec.iter_mut() {
        *v = (f64::from(*v) / norm) as f32;
    }
    Ok(())
}

/// Cosine similarity between two L2-normalized embeddings in `[-1.0, 1.0]`.
/// Falls back to full cosine formula if inputs are not unit-length.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if !denom.is_finite() || denom < 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Average one or more L2-normalized reference embeddings and re-normalize to
/// form a multi-angle identity centroid.
pub fn centroid_embedding(embeddings: &[&[f32]]) -> Result<Vec<f32>> {
    let Some(first) = embeddings.first() else {
        bail!("Cannot compute centroid from an empty list of embeddings");
    };
    let dim = first.len();
    if dim == 0 {
        bail!("Cannot compute centroid of empty embeddings");
    }
    let mut acc = vec![0.0_f64; dim];
    for &emb in embeddings {
        if emb.len() != dim {
            bail!(
                "Embedding dimension mismatch while computing centroid (expected {dim}, got {})",
                emb.len()
            );
        }
        for (a, &v) in acc.iter_mut().zip(emb.iter()) {
            *a += f64::from(v);
        }
    }
    let count = embeddings.len() as f64;
    let mut out: Vec<f32> = acc.into_iter().map(|v| (v / count) as f32).collect();
    l2_normalize(&mut out)?;
    Ok(out)
}

// ── Inference entry points ───────────────────────────────────────────────────

/// Compute an L2-normalized ArcFace embedding from an already-aligned `112×112`
/// face crop.
pub fn embed_aligned_face(aligned: &RgbaImage, settings: &FaceSettings) -> Result<Vec<f32>> {
    let model_path = settings.resolved_recognizer_path();
    let threads = settings.effective_threads();
    let nchw = preprocess_arcface(aligned);

    let side = ARCFACE_INPUT_SIZE as usize;
    let input_tensor = Tensor::from_array(([1usize, 3, side, side], nchw))
        .map_err(|e| anyhow!("Failed to construct ArcFace input tensor: {e}"))?;

    let mut guard = recognizer_mutex()
        .lock()
        .map_err(|_| anyhow!("Face recognizer session lock poisoned"))?;
    let cached = ensure_recognizer_session(&mut guard, &model_path, threads)?;
    let input_name = cached.input_name.clone();

    let outputs = cached
        .session
        .run(ort::inputs![input_name => input_tensor])
        .map_err(|e| anyhow!("ArcFace ONNX inference failed: {e}"))?;

    let (_, first_val) = outputs
        .iter()
        .next()
        .ok_or_else(|| anyhow!("ArcFace ONNX model produced no output tensors"))?;
    let (_, data) = first_val
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("Failed to extract f32 embedding tensor from ArcFace model: {e}"))?;

    let mut embedding = data.to_vec();
    drop(outputs);
    drop(guard);

    if embedding.is_empty() {
        bail!("ArcFace ONNX model returned an empty embedding vector");
    }
    l2_normalize(&mut embedding)?;
    Ok(embedding)
}

/// Align and embed every detected face in `img`.
pub fn embed_detected_faces(
    img: &DynamicImage,
    faces: &[FaceDetection],
    settings: &FaceSettings,
) -> Result<Vec<EmbeddedFace>> {
    if faces.is_empty() {
        return Ok(Vec::new());
    }
    let rgba = img.to_rgba8();
    let (img_w, img_h) = img.dimensions();
    let mut out = Vec::with_capacity(faces.len());

    for face in faces {
        let aligned = if let Some(lms) = face.landmarks.as_ref() {
            align_arcface_112(&rgba, lms)?
        } else {
            // Fallback when using a custom landmark-less detector: crop bbox & resize to 112x112.
            let x1 = (face.bbox[0].floor() as u32).min(img_w.saturating_sub(1));
            let y1 = (face.bbox[1].floor() as u32).min(img_h.saturating_sub(1));
            let x2 = (face.bbox[2].ceil() as u32).clamp(x1 + 1, img_w);
            let y2 = (face.bbox[3].ceil() as u32).clamp(y1 + 1, img_h);
            let sub = image::imageops::crop_imm(&rgba, x1, y1, x2 - x1, y2 - y1).to_image();
            image::imageops::resize(
                &sub,
                ARCFACE_INPUT_SIZE,
                ARCFACE_INPUT_SIZE,
                FilterType::Triangle,
            )
        };
        let embedding = embed_aligned_face(&aligned, settings)?;
        out.push(EmbeddedFace {
            detection: face.clone(),
            embedding,
        });
    }

    Ok(out)
}
