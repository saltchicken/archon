//! BiRefNet v2 binary segmentation (background removal) built on `ort`
//! (ONNX Runtime, CPU).
//!
//! Wraps the official ONNX exports of the `ZhengPeng7/BiRefNet-V2-*` family
//! (DINOv3-L backbone): 1024×1024-input dichotomous image segmentation models
//! producing a soft foreground matte. Used by the `image_ops` tool's
//! `background` action to remove (or replace) an image background.
//!
//! Preprocessing matches the HF `preprocessor_config.json`: squash-resize to
//! 1024×1024 (bilinear), rescale to `[0, 1]`, then ImageNet normalization
//! (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`). The raw
//! model output (`output_image`, 1×1×1024×1024) is a logit map that must be
//! sigmoid-activated before use as an alpha matte.

use crate::config::BiRefNetSettings;
use crate::tools::face::detector::{download_and_verify_model, with_shared_ort_env};
use anyhow::{Context, Result, anyhow, bail};
use image::{
    DynamicImage, GenericImageView, GrayImage,
    imageops::{self, FilterType},
};
use ort::{
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

/// Canonical BiRefNet input edge length (1024×1024 RGB).
pub const BIREFNET_INPUT_SIZE: u32 = 1024;

/// Upper bound on the downloaded ONNX model size (2 GiB; the fp32
/// BiRefNet-V2 exports are ~1.25 GB, well above the face models' cap).
const MAX_MODEL_DOWNLOAD_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// ImageNet normalization constants from the HF `preprocessor_config.json`.
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone, Copy)]
struct KnownBiRefNetModel {
    filename: &'static str,
    urls: &'static [&'static str],
    sha256: &'static str,
}

/// Verified BiRefNet ONNX models eligible for automatic on-demand download.
///
/// The v2 entries are the official fp32 `onnx/model.onnx` exports of the
/// `ZhengPeng7/BiRefNet-V2-*` checkpoints (input `input_image`, output
/// `output_image` logits, 1024×1024 fixed). The v1 entry is kept so existing
/// `[birefnet] model = "birefnet-general.onnx"` configs keep auto-downloading.
const KNOWN_BIREFNET_MODELS: &[KnownBiRefNetModel] = &[
    KnownBiRefNetModel {
        filename: "birefnet-v2-dis5k.onnx",
        urls: &["https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K/resolve/main/onnx/model.onnx"],
        sha256: "7d0e39e5daf93491f0266424908e6abd9ae1871bca5780459d347e2bea69576a",
    },
    KnownBiRefNetModel {
        filename: "birefnet-v2-lite-dis5k.onnx",
        urls: &[
            "https://huggingface.co/ZhengPeng7/BiRefNet-V2_lite-DIS5K/resolve/main/onnx/model.onnx",
        ],
        sha256: "76ab71c2558d9cc77f53b63724edcd2bf7a42da8eeda48abc41b3332d42e8a52",
    },
    KnownBiRefNetModel {
        filename: "birefnet-v2-cod.onnx",
        urls: &["https://huggingface.co/ZhengPeng7/BiRefNet-V2-COD/resolve/main/onnx/model.onnx"],
        sha256: "6e306bbdc008c4186ee2572944090b2c67e28d900fdd378a4ce29de5d7369c82",
    },
    KnownBiRefNetModel {
        filename: "birefnet-v2-hrsod.onnx",
        urls: &["https://huggingface.co/ZhengPeng7/BiRefNet-V2-HRSOD/resolve/main/onnx/model.onnx"],
        sha256: "27119d5e03757077f18f040ca9c6c2597a611aea56f78d12845df4c0650765d0",
    },
    KnownBiRefNetModel {
        filename: "birefnet-general.onnx",
        urls: &["https://huggingface.co/onnx-community/BiRefNet-ONNX/resolve/main/onnx/model.onnx"],
        sha256: "58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c",
    },
];

fn lookup_known_model(model_path: &Path) -> Option<&'static KnownBiRefNetModel> {
    let fname = model_path.file_name()?.to_str()?;
    KNOWN_BIREFNET_MODELS
        .iter()
        .find(|m| m.filename.eq_ignore_ascii_case(fname))
}

fn manual_install_hint(model_path: &Path) -> String {
    let parent = model_path
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.local/share/archon/models/birefnet".into());
    let dest = model_path.display();
    let url = lookup_known_model(model_path)
        .and_then(|spec| spec.urls.first().copied())
        .unwrap_or(KNOWN_BIREFNET_MODELS[0].urls[0]);

    format!(
        "To install manually:\n  \
         mkdir -p \"{parent}\"\n  \
         curl -L --fail -o \"{dest}\" \"{url}\"\n\
         Or point `[birefnet]` (`model_dir` / `model`) in ~/.config/archon/config.toml at an existing BiRefNet `.onnx` file (e.g. `birefnet-v2-dis5k.onnx` from `ZhengPeng7/BiRefNet-V2-DIS5K`)."
    )
}

static MODEL_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn download_lock() -> &'static tokio::sync::Mutex<()> {
    MODEL_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Ensure the configured BiRefNet `.onnx` file exists on disk.
///
/// If missing and `settings.auto_download` is enabled for a known model
/// (see [`KNOWN_BIREFNET_MODELS`]), downloads and SHA-256 verifies it
/// automatically on first use (~1.25 GB for the v2 fp32 exports). Otherwise
/// returns an error with exact manual download and `[birefnet]` config
/// instructions.
pub async fn ensure_model(settings: &BiRefNetSettings) -> Result<PathBuf> {
    let model_path = settings.resolved_model_path();
    if model_path.is_file() {
        return Ok(model_path);
    }

    let Some(spec) = lookup_known_model(&model_path) else {
        bail!(
            "BiRefNet segmentation model not found at '{}'.\n\
             Automatic download is only available for known models (see `KNOWN_BIREFNET_MODELS`, \
             e.g. `birefnet-v2-dis5k.onnx`).\n{}",
            model_path.display(),
            manual_install_hint(&model_path)
        );
    };

    if !settings.auto_download {
        bail!(
            "BiRefNet segmentation model not found at '{}' (`birefnet.auto_download` is disabled).\n{}",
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
        "Auto-downloading BiRefNet segmentation model (~1.25 GB for v2 fp32)"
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
            "BiRefNet segmentation model not found at '{}' and automatic download failed: {e}\n{}",
            model_path.display(),
            manual_install_hint(&model_path)
        );
    }

    Ok(model_path)
}

/// Synchronous bridge for [`ensure_model`] from blocking-pool tool code.
///
/// `image_ops` runs on `spawn_blocking` inside the Tokio runtime, so the
/// ambient handle is normally available; a temporary current-thread runtime is
/// built as a fallback for non-Tokio callers (e.g. plain unit tests).
fn ensure_model_sync(settings: &BiRefNetSettings) -> Result<PathBuf> {
    let settings = settings.clone();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.block_on(ensure_model(&settings))
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("Failed to build temporary Tokio runtime for BiRefNet model download")?;
        rt.block_on(ensure_model(&settings))
    }
}

// ── Lazy session cache ───────────────────────────────────────────────────────

struct BiRefNetCache {
    cached: Option<CachedSession>,
}

struct CachedSession {
    model_path: PathBuf,
    threads: usize,
    input_name: String,
    session: Session,
}

static SESSION_CACHE: OnceLock<Mutex<BiRefNetCache>> = OnceLock::new();

fn cache_mutex() -> &'static Mutex<BiRefNetCache> {
    SESSION_CACHE.get_or_init(|| Mutex::new(BiRefNetCache { cached: None }))
}

fn ensure_session<'a>(
    cache: &'a mut BiRefNetCache,
    model_path: &Path,
    threads: usize,
) -> Result<&'a mut CachedSession> {
    if !model_path.is_file() {
        bail!(
            "BiRefNet segmentation model not found at '{}'.\n{}",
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
                    "Failed to load BiRefNet ONNX model '{}': {e}",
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
        .ok_or_else(|| anyhow!("Cached BiRefNet session unavailable"))
}

// ── Preprocessing & postprocessing ───────────────────────────────────────────

pub(crate) struct PreprocessedInput {
    pub width: u32,
    pub height: u32,
    pub nchw: Vec<f32>,
}

/// Squash-resize to [`BIREFNET_INPUT_SIZE`]² (bilinear, matching the HF
/// processor's `resample: 2`), rescale pixels to `[0, 1]`, apply ImageNet
/// normalization, and lay out as RGB NCHW f32.
pub(crate) fn preprocess_birefnet(img: &DynamicImage) -> PreprocessedInput {
    let side = BIREFNET_INPUT_SIZE as usize;
    let resized = img
        .resize_exact(
            BIREFNET_INPUT_SIZE,
            BIREFNET_INPUT_SIZE,
            FilterType::Triangle,
        )
        .to_rgb8();

    let plane = side * side;
    let mut nchw = vec![0.0f32; 3 * plane];
    let raw = resized.as_raw();

    let (r_plane, rest) = nchw.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    let (chunks, _) = raw.as_chunks::<3>();
    for (i, px) in chunks.iter().enumerate() {
        r_plane[i] = (f32::from(px[0]) / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        g_plane[i] = (f32::from(px[1]) / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        b_plane[i] = (f32::from(px[2]) / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }

    PreprocessedInput {
        width: BIREFNET_INPUT_SIZE,
        height: BIREFNET_INPUT_SIZE,
        nchw,
    }
}

/// Numerically stable logistic sigmoid.
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Convert raw model logits to a soft alpha matte in `[0, 255]` at model
/// resolution. When `threshold` is `Some(t)`, the matte is binarized at `t`
/// instead of staying soft.
pub(crate) fn logits_to_alpha(data: &[f32], threshold: Option<f64>) -> GrayImage {
    let side = (data.len() as f64).sqrt().floor() as u32;
    debug_assert_eq!(side as usize * side as usize, data.len());
    let mut buf = vec![0u8; data.len()];
    match threshold {
        Some(t) => {
            let t = t.clamp(0.0, 1.0) as f32;
            for (o, &v) in buf.iter_mut().zip(data.iter()) {
                *o = if sigmoid_f32(v) >= t { 255 } else { 0 };
            }
        }
        None => {
            for (o, &v) in buf.iter_mut().zip(data.iter()) {
                *o = (sigmoid_f32(v).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    GrayImage::from_raw(side, side, buf).unwrap_or_else(|| GrayImage::new(side, side))
}

/// Runtime parameters for a single BiRefNet segmentation pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaskOptions {
    /// When `Some(t)`, binarize the matte at `t` (in `[0, 1]`) instead of
    /// keeping the model's soft alpha values.
    pub threshold: Option<f64>,
}

// ── Public entry point ───────────────────────────────────────────────────────

/// Run BiRefNet foreground segmentation on `img`, returning a soft alpha matte
/// (`GrayImage`) at the **original** image dimensions (255 = keep, 0 = remove).
///
/// Downloads and SHA-256 verifies the model on first use when missing and
/// `settings.auto_download` is enabled.
pub fn compute_alpha_mask(
    img: &DynamicImage,
    settings: &BiRefNetSettings,
    opts: MaskOptions,
) -> Result<GrayImage> {
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        bail!("Cannot run background segmentation on a zero-sized image ({orig_w}x{orig_h}).");
    }

    let model_path = ensure_model_sync(settings)?;
    let threads = settings.effective_threads();
    let prep = preprocess_birefnet(img);

    let input_tensor = Tensor::from_array((
        [1usize, 3, prep.height as usize, prep.width as usize],
        prep.nchw,
    ))
    .map_err(|e| anyhow!("Failed to construct ONNX input tensor: {e}"))?;

    let mut guard = cache_mutex()
        .lock()
        .map_err(|_| anyhow!("BiRefNet session lock poisoned"))?;
    let cached = ensure_session(&mut guard, &model_path, threads)?;
    let input_name = cached.input_name.clone();

    let outputs = cached
        .session
        .run(ort::inputs![input_name => input_tensor])
        .map_err(|e| anyhow!("BiRefNet ONNX inference failed: {e}"))?;

    let (_, val) = outputs
        .iter()
        .next()
        .ok_or_else(|| anyhow!("BiRefNet model produced no outputs"))?;
    let (shape, data) = val
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("Failed to extract f32 output tensor from BiRefNet model: {e}"))?;
    let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
    // Copy into an owned buffer so `outputs` and the cache guard can be
    // released before postprocessing (mirrors the face detector's approach).
    let logits: Vec<f32> = data.to_vec();
    let logits: &[f32] = &logits;

    drop(outputs);
    drop(guard);

    // Accept [1, 1, H, W], [1, H, W], or flat [H*W] outputs.
    let expected = dims.iter().product::<usize>();
    if expected != logits.len() || logits.is_empty() {
        bail!(
            "Unexpected BiRefNet output shape {:?} ({} elements)",
            dims,
            logits.len()
        );
    }

    let side = (logits.len() as f64).sqrt().floor() as u32;
    if side as usize * side as usize != logits.len() {
        bail!(
            "BiRefNet output has {} elements, which is not a perfect square",
            logits.len()
        );
    }

    let mask = logits_to_alpha(logits, opts.threshold);
    if side == orig_w && side == orig_h {
        return Ok(mask);
    }
    Ok(imageops::resize(
        &mask,
        orig_w,
        orig_h,
        FilterType::CatmullRom,
    ))
}

/// Returns `true` when the configured BiRefNet model file already exists on
/// disk (used by tests to skip model-gated end-to-end runs).
#[allow(dead_code)] // Only consumed from `#[cfg(test)]` code today.
pub fn model_available(settings: &BiRefNetSettings) -> bool {
    let p = settings.resolved_model_path();
    p.is_file() && fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use image::{ImageBuffer, Rgba};

    #[test]
    fn preprocess_normalizes_with_imagenet_stats() {
        // 2x2 white image -> every normalized channel value must equal
        // (1.0 - mean) / std for that channel.
        let img =
            DynamicImage::ImageRgba8(ImageBuffer::from_pixel(2, 2, Rgba([255, 255, 255, 255])));
        let prep = preprocess_birefnet(&img);
        assert_eq!(prep.width, BIREFNET_INPUT_SIZE);
        assert_eq!(prep.height, BIREFNET_INPUT_SIZE);
        assert_eq!(prep.nchw.len(), 3 * 1024 * 1024);

        let expected = [
            (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0],
            (1.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1],
            (1.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2],
        ];
        for c in 0..3 {
            let plane = &prep.nchw[c * 1024 * 1024..(c + 1) * 1024 * 1024];
            assert!(
                plane.iter().all(|&v| (v - expected[c]).abs() < 1e-6),
                "channel {c} mismatch"
            );
        }
    }

    #[test]
    fn sigmoid_is_monotonic_and_bounded() {
        assert!((sigmoid_f32(0.0) - 0.5).abs() < 1e-6);
        let mut prev = -1.0f32;
        for i in -16..=16 {
            let x = i as f32 / 2.0;
            let y = sigmoid_f32(x);
            assert!(y > 0.0 && y < 1.0, "sigmoid({x}) = {y} out of bounds");
            assert!(y >= prev, "sigmoid not monotonic at {x}");
            prev = y;
        }
        // Numerically stable for extreme logits (no NaN/inf).
        assert_eq!(sigmoid_f32(f32::INFINITY), 1.0);
        assert_eq!(sigmoid_f32(f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn logits_to_alpha_soft_and_thresholded() {
        // 2x2 logits: strong foreground, strong background, borderline pair.
        let data = vec![5.0f32, -5.0, 0.0, 1.0];
        let soft = logits_to_alpha(&data, None);
        assert_eq!(soft.dimensions(), (2, 2));
        assert_eq!(soft.get_pixel(0, 0)[0], 253); // sigmoid(5) ~ 0.993 -> 253
        assert_eq!(soft.get_pixel(1, 0)[0], 2); // sigmoid(-5) ~ 0.007 -> 2
        assert_eq!(soft.get_pixel(0, 1)[0], 128); // sigmoid(0) = 0.5

        let hard = logits_to_alpha(&data, Some(0.5));
        assert_eq!(hard.get_pixel(0, 0)[0], 255);
        assert_eq!(hard.get_pixel(1, 0)[0], 0);
        assert_eq!(hard.get_pixel(0, 1)[0], 255); // sigmoid(0) >= 0.5
        assert_eq!(hard.get_pixel(1, 1)[0], 255); // sigmoid(1) > 0.5
    }

    #[tokio::test]
    async fn ensure_model_respects_auto_download_false_and_unknown_models() {
        let dir = tempfile::tempdir().unwrap();

        let disabled = BiRefNetSettings {
            model_dir: dir.path().to_string_lossy().into_owned(),
            auto_download: false,
            ..BiRefNetSettings::default()
        };
        let err = ensure_model(&disabled).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("auto_download"), "{msg}");
        assert!(msg.contains("curl -L --fail"), "{msg}");

        let unknown = BiRefNetSettings {
            model_dir: dir.path().to_string_lossy().into_owned(),
            model: "my_custom_birefnet.onnx".into(),
            ..BiRefNetSettings::default()
        };
        let err2 = ensure_model(&unknown).await.unwrap_err();
        let msg2 = format!("{err2:#}");
        assert!(msg2.contains("my_custom_birefnet.onnx"), "{msg2}");
        assert!(msg2.contains("curl -L --fail"), "{msg2}");
    }

    /// End-to-end segmentation test, gated on the configured model being
    /// present
    /// (skipped silently otherwise so CI/dev machines without the model still
    /// pass). Run once manually to populate `~/.local/share/archon/models/birefnet`.
    #[tokio::test]
    async fn compute_alpha_mask_end_to_end_when_model_present() {
        let settings = BiRefNetSettings::default();
        if !model_available(&settings) {
            eprintln!(
                "skipping: {} not downloaded",
                settings.resolved_model_path().display()
            );
            return;
        }

        // 64x32 image: white left half, black right half.
        let img = DynamicImage::ImageRgba8(ImageBuffer::from_fn(64, 32, |x, _| {
            if x < 32 {
                Rgba([255, 255, 255, 255])
            } else {
                Rgba([0, 0, 0, 255])
            }
        }));
        // Run through `spawn_blocking` like the production `image_ops` path:
        // `ensure_model_sync` uses `Handle::block_on`, which panics when called
        // directly from an async task on a current-thread runtime.
        let mask = tokio::task::spawn_blocking(move || {
            compute_alpha_mask(&img, &settings, MaskOptions::default())
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(mask.dimensions(), (64, 32));

        // The model must produce *some* differentiation between the halves;
        // exact segmentation of a synthetic split is not guaranteed, so only
        // assert the matte is valid and not uniformly saturated.
        let mut min = 255u8;
        let mut max = 0u8;
        for p in mask.pixels() {
            min = min.min(p[0]);
            max = max.max(p[0]);
        }
        assert!(max > min, "mask is uniform ({min}..{max})");
    }
}
