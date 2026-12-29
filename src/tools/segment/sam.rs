//! SAM 2.1 (Segment Anything Model 2.1 Hiera) prompted segmentation built on
//! `ort` (ONNX Runtime, CPU).
//!
//! Wraps the official Apache-2.0 `onnx-community/sam2.1-hiera-*-ONNX` exports
//! (`vision_encoder.onnx` + `prompt_encoder_mask_decoder.onnx` with companion
//! `.onnx_data` external weights).
//!
//! Preprocessing matches HF `preprocessor_config.json` (`Sam2ImageProcessorFast`):
//! bilinear squash-resize to `1024×1024`, rescale to `[0, 1]`, and ImageNet
//! normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
//! Prompt boxes and points are scaled independently (`x * 1024 / w`,
//! `y * 1024 / h`). Image embeddings (`image_embeddings.{0,1,2}`) are cached in
//! an in-memory LRU keyed by `(variant_dir, image_fingerprint, crop_frame)` so
//! iterative point refinements re-run only the ~20 ms mask decoder.

use crate::config::SegmentSettings;
use crate::tools::birefnet::sigmoid_f32;
use crate::tools::knowledge::sha256_hex;
use crate::tools::onnx::{ModelFileSpec, ensure_model_files, load_cpu_session};
use anyhow::{Context, Result, anyhow, bail};
use image::{DynamicImage, GenericImageView, GrayImage, imageops::FilterType};
use ort::{session::Session, value::Tensor};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

/// Canonical SAM 2.1 encoder input edge length (`1024×1024` RGB).
pub const SAM_INPUT_SIZE: u32 = 1024;

/// Upper bound on any single downloaded SAM 2.1 ONNX asset (512 MiB; covers
/// `sam2.1-hiera-base-plus` fp32 `vision_encoder.onnx_data` at ~306 MB).
const MAX_SAM_DOWNLOAD_BYTES: usize = 512 * 1024 * 1024;

/// Maximum cached image-embedding sets kept in memory (~16 MiB each → ~64 MiB max).
const MAX_CACHED_EMBEDDINGS: usize = 4;

/// ImageNet normalization constants from `preprocessor_config.json`.
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Default crop padding multiplier around small prompt boxes.
pub const DEFAULT_CROP_PAD: f32 = 1.75;

// ── Verified SAM 2.1 variant registry ────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
pub(crate) struct KnownSamVariant {
    pub name: &'static str,
    pub hf_repo: &'static str,
    pub encoder_file: &'static str,
    pub decoder_file: &'static str,
    pub approx_mb: u32,
    pub files: &'static [ModelFileSpec],
}

const SAM21_SMALL_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "vision_encoder.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder.onnx",
        ],
        sha256: "aacf1f7137bb6fffcf6bf166abcfabe28f57a76059254f3fb611c4a64a208119",
    },
    ModelFileSpec {
        filename: "vision_encoder.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder.onnx_data",
        ],
        sha256: "260fd1f0a34e72a3dc79a739e563b4facc0ba75504818b433a1f808e66637456",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx",
        ],
        sha256: "079c59b261f723ff5c6a125e69b0170a957b21c58738c28d2b0394ecd0587d7f",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx_data",
        ],
        sha256: "f9e59a584ab8ced21fa812c211bc01084204db1c9e92a5ef4fb3a49972b4e864",
    },
];

const SAM21_SMALL_INT8_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "vision_encoder_int8.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder_int8.onnx",
        ],
        sha256: "7100280540d274d3b05551b452f8ee09254fcd98e0ec10f0696bf704a147291b",
    },
    ModelFileSpec {
        filename: "vision_encoder_int8.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/vision_encoder_int8.onnx_data",
        ],
        sha256: "95f8bf65fb498976bd76e7dc2fd3c7fc0dd1bd2dd38b939fbad2621666cb0967",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder_int8.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_int8.onnx",
        ],
        sha256: "f627de5d0067bb0cecd4dedc47e3a402e0d746f9f46edd9169cd7bf3d5d0b638",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder_int8.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_int8.onnx_data",
        ],
        sha256: "95ffcc679712b94e038428fc7d4875bcfd9e42b068bd833f166db3526dfcb07c",
    },
];

const SAM21_TINY_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "vision_encoder.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder.onnx",
        ],
        sha256: "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
    },
    ModelFileSpec {
        filename: "vision_encoder.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder.onnx_data",
        ],
        sha256: "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx",
        ],
        sha256: "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx_data",
        ],
        sha256: "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
    },
];

const SAM21_TINY_INT8_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "vision_encoder_int8.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder_int8.onnx",
        ],
        sha256: "d848e08b747ba44ee59b31246988528d5ecc67d1e1c0a2f5c08395c86d92176f",
    },
    ModelFileSpec {
        filename: "vision_encoder_int8.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/vision_encoder_int8.onnx_data",
        ],
        sha256: "4359d45f8aafcbc69f945e714af7fb06b74b24c753b5af86b6a230ecd0e737bc",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder_int8.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_int8.onnx",
        ],
        sha256: "e53727dc441a3c8716dd4a606d5bbf920e33e7545d1a6ff843c9fb804c7d19b6",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder_int8.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_int8.onnx_data",
        ],
        sha256: "fdb3179a32388267a944a416c0f992c77a138b69a4bfd94f0bbf7089430d7489",
    },
];

const SAM21_BASE_PLUS_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "vision_encoder.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/vision_encoder.onnx",
        ],
        sha256: "6fd992cf796e6ad5a29f3b92a127f2ce33f7f320d63c8b3f02bf3775f5f692f4",
    },
    ModelFileSpec {
        filename: "vision_encoder.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/vision_encoder.onnx_data",
        ],
        sha256: "f8a5f1b14d02eb7ed3b3576ad6774b8ebcfef6cc20674d5f316d6144c60a08a5",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx",
        ],
        sha256: "f39eeec20243ed1c8f2cd013812e77813d937ddbc800fa4bc703761adc7e63cd",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder.onnx_data",
        ],
        sha256: "445cd3f72a218815db10e336f4f1c46a6eb2713a0160a85af5365134607f32a7",
    },
];

const SAM21_BASE_PLUS_INT8_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        filename: "vision_encoder_int8.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/vision_encoder_int8.onnx",
        ],
        sha256: "b5ae3e42e4914f0cc7664f77254d59b7ff6d0c9db37572d32503b08ef60ee504",
    },
    ModelFileSpec {
        filename: "vision_encoder_int8.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/vision_encoder_int8.onnx_data",
        ],
        sha256: "84658f64b27f90551178cd72f1e16a4db7aef41b97788ff0956eee742acd00e6",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder_int8.onnx",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_int8.onnx",
        ],
        sha256: "ca3fab7bbf469dddd6ded470bfe0d3c5a01ef1ff133d10f724aa51d9681d0c66",
    },
    ModelFileSpec {
        filename: "prompt_encoder_mask_decoder_int8.onnx_data",
        urls: &[
            "https://huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX/resolve/main/onnx/prompt_encoder_mask_decoder_int8.onnx_data",
        ],
        sha256: "f16703d34f023f6bf7a6fdd174d1cd764d7ec7b0c5b9acc5623ee5fb5922f166",
    },
];

/// Verified Apache-2.0 SAM 2.1 Hiera ONNX variants eligible for automatic download.
pub(crate) const KNOWN_SAM_VARIANTS: &[KnownSamVariant] = &[
    KnownSamVariant {
        name: "sam2.1-hiera-small",
        hf_repo: "onnx-community/sam2.1-hiera-small-ONNX",
        encoder_file: "vision_encoder.onnx",
        decoder_file: "prompt_encoder_mask_decoder.onnx",
        approx_mb: 184,
        files: SAM21_SMALL_FP32_FILES,
    },
    KnownSamVariant {
        name: "sam2.1-hiera-small-int8",
        hf_repo: "onnx-community/sam2.1-hiera-small-ONNX",
        encoder_file: "vision_encoder_int8.onnx",
        decoder_file: "prompt_encoder_mask_decoder_int8.onnx",
        approx_mb: 68,
        files: SAM21_SMALL_INT8_FILES,
    },
    KnownSamVariant {
        name: "sam2.1-hiera-tiny",
        hf_repo: "onnx-community/sam2.1-hiera-tiny-ONNX",
        encoder_file: "vision_encoder.onnx",
        decoder_file: "prompt_encoder_mask_decoder.onnx",
        approx_mb: 155,
        files: SAM21_TINY_FP32_FILES,
    },
    KnownSamVariant {
        name: "sam2.1-hiera-tiny-int8",
        hf_repo: "onnx-community/sam2.1-hiera-tiny-ONNX",
        encoder_file: "vision_encoder_int8.onnx",
        decoder_file: "prompt_encoder_mask_decoder_int8.onnx",
        approx_mb: 61,
        files: SAM21_TINY_INT8_FILES,
    },
    KnownSamVariant {
        name: "sam2.1-hiera-base-plus",
        hf_repo: "onnx-community/sam2.1-hiera-base-plus-ONNX",
        encoder_file: "vision_encoder.onnx",
        decoder_file: "prompt_encoder_mask_decoder.onnx",
        approx_mb: 327,
        files: SAM21_BASE_PLUS_FP32_FILES,
    },
    KnownSamVariant {
        name: "sam2.1-hiera-base-plus-int8",
        hf_repo: "onnx-community/sam2.1-hiera-base-plus-ONNX",
        encoder_file: "vision_encoder_int8.onnx",
        decoder_file: "prompt_encoder_mask_decoder_int8.onnx",
        approx_mb: 108,
        files: SAM21_BASE_PLUS_INT8_FILES,
    },
];

pub(crate) fn lookup_known_variant(variant_dir: &Path) -> Option<&'static KnownSamVariant> {
    let name = variant_dir.file_name()?.to_str()?;
    KNOWN_SAM_VARIANTS
        .iter()
        .find(|v| v.name.eq_ignore_ascii_case(name))
}

#[derive(Debug, Clone)]
pub struct ResolvedSamModel {
    pub variant_dir: PathBuf,
    pub encoder_path: PathBuf,
    pub decoder_path: PathBuf,
}

fn manual_install_hint(variant_dir: &Path) -> String {
    let dir = variant_dir.display();
    let spec = lookup_known_variant(variant_dir).unwrap_or(&KNOWN_SAM_VARIANTS[0]);
    let mut lines = format!(
        "To install `{}` manually:\n  mkdir -p \"{dir}\"\n",
        spec.name
    );
    for file in spec.files {
        let dest = variant_dir.join(file.filename);
        let url = file.urls.first().copied().unwrap_or("");
        lines.push_str(&format!(
            "  curl -L --fail -o \"{}\" \"{url}\"\n",
            dest.display()
        ));
    }
    lines.push_str(
        "Or configure `[segment]` (`model_dir` / `model`) in ~/.config/archon/config.toml \
         (known variants: `sam2.1-hiera-small`, `sam2.1-hiera-tiny`, `sam2.1-hiera-base-plus`, \
         or `*-int8` variants).",
    );
    lines
}

static MODEL_DOWNLOAD_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn download_lock() -> &'static tokio::sync::Mutex<()> {
    MODEL_DOWNLOAD_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Ensure the configured SAM 2.1 encoder + decoder ONNX files (and companion
/// `.onnx_data` weights) exist on disk, auto-downloading known variants on
/// first use when `settings.auto_download` is enabled.
pub async fn ensure_sam_model(settings: &SegmentSettings) -> Result<ResolvedSamModel> {
    let variant_dir = settings.resolved_variant_dir();
    let known = lookup_known_variant(&variant_dir);

    let (encoder_name, decoder_name) = match known {
        Some(spec) => (spec.encoder_file, spec.decoder_file),
        None => ("vision_encoder.onnx", "prompt_encoder_mask_decoder.onnx"),
    };
    let encoder_path = variant_dir.join(encoder_name);
    let decoder_path = variant_dir.join(decoder_name);

    let all_present = match known {
        Some(spec) => spec
            .files
            .iter()
            .all(|f| variant_dir.join(f.filename).is_file()),
        None => encoder_path.is_file() && decoder_path.is_file(),
    };
    if all_present {
        return Ok(ResolvedSamModel {
            variant_dir,
            encoder_path,
            decoder_path,
        });
    }

    let Some(spec) = known else {
        bail!(
            "SAM 2.1 ONNX model files not found in '{}'.\n\
             Automatic download is only available for known variants (`sam2.1-hiera-small`, \
             `sam2.1-hiera-tiny`, `sam2.1-hiera-base-plus`, and `*-int8` variants).\n{}",
            variant_dir.display(),
            manual_install_hint(&variant_dir)
        );
    };

    if !settings.auto_download {
        bail!(
            "SAM 2.1 model '{}' not found in '{}' (`segment.auto_download` is disabled).\n{}",
            spec.name,
            variant_dir.display(),
            manual_install_hint(&variant_dir)
        );
    }

    let _guard = download_lock().lock().await;
    if spec
        .files
        .iter()
        .all(|f| variant_dir.join(f.filename).is_file())
    {
        return Ok(ResolvedSamModel {
            variant_dir,
            encoder_path,
            decoder_path,
        });
    }

    tracing::info!(
        model = spec.name,
        repo = spec.hf_repo,
        approx_mb = spec.approx_mb,
        dest = %variant_dir.display(),
        "Auto-downloading SAM 2.1 ONNX model"
    );

    if let Err(e) = ensure_model_files(&variant_dir, spec.files, MAX_SAM_DOWNLOAD_BYTES).await {
        bail!(
            "SAM 2.1 model '{}' download failed: {e}\n{}",
            spec.name,
            manual_install_hint(&variant_dir)
        );
    }

    Ok(ResolvedSamModel {
        variant_dir,
        encoder_path,
        decoder_path,
    })
}

// ── Public prompt & result types ─────────────────────────────────────────────

/// A single foreground (`positive: true`, label 1) or background (`positive: false`,
/// label 0) prompt point in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptPoint {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

/// A prompt bounding box `[x1, y1, x2, y2]` in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl PromptBox {
    /// Normalize coordinates so `x1 <= x2`, `y1 <= y2`, clamped to `(img_w, img_h)`.
    pub fn normalized(self, img_w: u32, img_h: u32) -> Result<Self> {
        let max_x = img_w as f32;
        let max_y = img_h as f32;
        let x1 = self.x1.min(self.x2).clamp(0.0, max_x);
        let x2 = self.x1.max(self.x2).clamp(0.0, max_x);
        let y1 = self.y1.min(self.y2).clamp(0.0, max_y);
        let y2 = self.y1.max(self.y2).clamp(0.0, max_y);
        if (x2 - x1) < 1.0 || (y2 - y1) < 1.0 {
            bail!(
                "Prompt bounding box [{x1:.1}, {y1:.1}, {x2:.1}, {y2:.1}] is degenerate (< 1px)."
            );
        }
        Ok(Self { x1, y1, x2, y2 })
    }
}

/// Combined geometric prompt passed to SAM 2.1 (at least one of `bbox` or `points`).
#[derive(Debug, Clone, Default)]
pub struct SamPrompt {
    pub bbox: Option<PromptBox>,
    pub points: Vec<PromptPoint>,
}

/// Sub-rectangle of the original image fed into SAM's `1024×1024` encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CropFrame {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Runtime options for a single SAM 2.1 segmentation pass.
#[derive(Debug, Clone, Copy)]
pub struct SamOptions {
    /// Explicit candidate mask index (`0`, `1`, or `2`). `None` selects the
    /// candidate with the highest predicted `iou_scores`.
    pub mask_index: Option<usize>,
    /// Logit threshold for binary masks (default `0.0`). Ignored when `soft_alpha` is true.
    pub threshold: f32,
    /// When `true`, emit soft sigmoid probabilities (`0..=255`) instead of a binary mask.
    pub soft_alpha: bool,
    /// Symmetric padding multiplier around small prompt boxes before encoding
    /// (default `1.75`). Set `<= 0.0` or `full_frame = true` to disable cropping.
    pub crop_pad: f32,
    /// Force full-frame encoding even when the prompt box is small.
    pub full_frame: bool,
}

impl Default for SamOptions {
    fn default() -> Self {
        Self {
            mask_index: None,
            threshold: 0.0,
            soft_alpha: false,
            crop_pad: DEFAULT_CROP_PAD,
            full_frame: false,
        }
    }
}

/// Output of a SAM 2.1 segmentation pass at original image dimensions.
#[derive(Debug, Clone)]
pub struct SamResult {
    /// Full-resolution mask (`orig_w × orig_h`), `255` = foreground, `0` = background.
    pub mask: GrayImage,
    /// Predicted IoU quality scores for SAM's 3 candidate masks.
    pub iou_scores: [f32; 3],
    /// Index (`0..=2`) of the selected mask.
    pub selected_mask_index: usize,
    /// Object presence score logit from SAM 2.1.
    pub object_score_logit: f32,
    /// Crop frame encoded by SAM (equals full image when `used_crop == false`).
    pub crop_frame: CropFrame,
    /// Whether padded-crop zooming was used for higher resolution on a small target.
    pub used_crop: bool,
    /// Whether the image embeddings were served from the in-memory LRU cache.
    pub embedding_cache_hit: bool,
}

// ── Lazy session & embedding caches ──────────────────────────────────────────

struct CachedSamSessions {
    variant_dir: PathBuf,
    encoder_path: PathBuf,
    decoder_path: PathBuf,
    threads: usize,
    encoder: Session,
    decoder: Session,
}

static SAM_SESSION_CACHE: OnceLock<Mutex<Option<CachedSamSessions>>> = OnceLock::new();

fn session_mutex() -> &'static Mutex<Option<CachedSamSessions>> {
    SAM_SESSION_CACHE.get_or_init(|| Mutex::new(None))
}

fn ensure_sessions<'a>(
    slot: &'a mut Option<CachedSamSessions>,
    model: &ResolvedSamModel,
    threads: usize,
) -> Result<&'a mut CachedSamSessions> {
    let needs_reload = match slot {
        Some(existing) => {
            existing.variant_dir != model.variant_dir
                || existing.encoder_path != model.encoder_path
                || existing.decoder_path != model.decoder_path
                || existing.threads != threads
        }
        None => true,
    };

    if needs_reload {
        let encoder = load_cpu_session(&model.encoder_path, threads, "SAM 2.1 vision encoder")?;
        let decoder = load_cpu_session(&model.decoder_path, threads, "SAM 2.1 mask decoder")?;
        *slot = Some(CachedSamSessions {
            variant_dir: model.variant_dir.clone(),
            encoder_path: model.encoder_path.clone(),
            decoder_path: model.decoder_path.clone(),
            threads,
            encoder,
            decoder,
        });
    }

    slot.as_mut()
        .ok_or_else(|| anyhow!("Cached SAM 2.1 sessions unavailable"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EmbeddingKey {
    encoder_path: PathBuf,
    image_fingerprint: String,
    crop_frame: CropFrame,
}

#[derive(Debug, Clone)]
struct EmbeddingTensor {
    dims: Vec<usize>,
    data: Vec<f32>,
}

#[derive(Debug, Clone)]
struct CachedEmbeddings {
    key: EmbeddingKey,
    /// `image_embeddings.0`, `image_embeddings.1`, `image_embeddings.2`
    levels: [EmbeddingTensor; 3],
}

static EMBEDDING_CACHE: OnceLock<Mutex<VecDeque<CachedEmbeddings>>> = OnceLock::new();

fn embedding_cache_mutex() -> &'static Mutex<VecDeque<CachedEmbeddings>> {
    EMBEDDING_CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_CACHED_EMBEDDINGS)))
}

fn lookup_cached_embeddings(key: &EmbeddingKey) -> Option<[EmbeddingTensor; 3]> {
    let mut guard = embedding_cache_mutex().lock().ok()?;
    let pos = guard.iter().position(|entry| &entry.key == key)?;
    let entry = guard.remove(pos)?;
    let levels = entry.levels.clone();
    guard.push_front(entry);
    Some(levels)
}

fn insert_cached_embeddings(key: EmbeddingKey, levels: [EmbeddingTensor; 3]) {
    if let Ok(mut guard) = embedding_cache_mutex().lock() {
        guard.retain(|entry| entry.key != key);
        guard.push_front(CachedEmbeddings { key, levels });
        while guard.len() > MAX_CACHED_EMBEDDINGS {
            guard.pop_back();
        }
    }
}

// ── Preprocessing, crop framing, and postprocessing ──────────────────────────

/// Decide whether to zoom in on a padded crop around a small prompt box.
///
/// Running SAM on a tight padded crop gives small targets (like a necklace or
/// earring) dramatically higher effective resolution inside SAM's `1024×1024`
/// encoder window. Points-only prompts and prompts already covering a large
/// portion of the image use the full frame.
pub(crate) fn compute_crop_frame(
    orig_w: u32,
    orig_h: u32,
    prompt: &SamPrompt,
    opts: SamOptions,
) -> (CropFrame, bool) {
    let full = CropFrame {
        x: 0,
        y: 0,
        width: orig_w,
        height: orig_h,
    };
    if opts.full_frame || opts.crop_pad <= 0.0 {
        return (full, false);
    }
    let Some(bbox) = prompt.bbox else {
        return (full, false);
    };

    // Expand union box to include any prompt points as well.
    let mut ux1 = bbox.x1;
    let mut uy1 = bbox.y1;
    let mut ux2 = bbox.x2;
    let mut uy2 = bbox.y2;
    for pt in &prompt.points {
        ux1 = ux1.min(pt.x);
        uy1 = uy1.min(pt.y);
        ux2 = ux2.max(pt.x);
        uy2 = uy2.max(pt.y);
    }

    let bw = (ux2 - ux1).max(1.0);
    let bh = (uy2 - uy1).max(1.0);
    let img_area = (orig_w as f32 * orig_h as f32).max(1.0);
    let area_ratio = (bw * bh) / img_area;

    // Skip cropping if the prompt already covers a substantial part of the image.
    if area_ratio >= 0.40 || (bw / orig_w as f32 >= 0.75 && bh / orig_h as f32 >= 0.75) {
        return (full, false);
    }

    let pad = opts.crop_pad.clamp(1.0, 6.0);
    let min_side = orig_w.min(orig_h).min(256) as f32;
    let target_w = (bw * pad).max(min_side).min(orig_w as f32);
    let target_h = (bh * pad).max(min_side).min(orig_h as f32);

    let cx = 0.5 * (ux1 + ux2);
    let cy = 0.5 * (uy1 + uy2);

    let mut x1 = (cx - 0.5 * target_w).floor();
    let mut y1 = (cy - 0.5 * target_h).floor();
    let mut x2 = (x1 + target_w.ceil()).min(orig_w as f32);
    let mut y2 = (y1 + target_h.ceil()).min(orig_h as f32);

    if x1 < 0.0 {
        x2 = (x2 - x1).min(orig_w as f32);
        x1 = 0.0;
    }
    if y1 < 0.0 {
        y2 = (y2 - y1).min(orig_h as f32);
        y1 = 0.0;
    }
    if x2 > orig_w as f32 {
        x1 = (x1 - (x2 - orig_w as f32)).max(0.0);
        x2 = orig_w as f32;
    }
    if y2 > orig_h as f32 {
        y1 = (y1 - (y2 - orig_h as f32)).max(0.0);
        y2 = orig_h as f32;
    }

    let fx = x1.max(0.0) as u32;
    let fy = y1.max(0.0) as u32;
    let fw = (x2 - x1).round().max(1.0) as u32;
    let fh = (y2 - y1).round().max(1.0) as u32;
    let fw = fw.min(orig_w.saturating_sub(fx)).max(1);
    let fh = fh.min(orig_h.saturating_sub(fy)).max(1);

    if fx == 0 && fy == 0 && fw == orig_w && fh == orig_h {
        return (full, false);
    }

    (
        CropFrame {
            x: fx,
            y: fy,
            width: fw,
            height: fh,
        },
        true,
    )
}

/// Squash-resize `crop_img` to `1024×1024` (bilinear, matching HF
/// `Sam2ImageProcessorFast`) and apply ImageNet normalization into NCHW f32.
pub(crate) fn preprocess_sam2(crop_img: &DynamicImage) -> Vec<f32> {
    let side = SAM_INPUT_SIZE as usize;
    let resized = crop_img
        .resize_exact(SAM_INPUT_SIZE, SAM_INPUT_SIZE, FilterType::Triangle)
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

    nchw
}

/// Scale prompt coordinates from original image pixel space into SAM's
/// `1024×1024` crop-local coordinate space.
pub(crate) fn scale_prompt_to_sam(
    prompt: &SamPrompt,
    frame: CropFrame,
) -> (Option<[f32; 4]>, Vec<[f32; 2]>, Vec<i64>) {
    let sx = SAM_INPUT_SIZE as f32 / frame.width.max(1) as f32;
    let sy = SAM_INPUT_SIZE as f32 / frame.height.max(1) as f32;
    let fx = frame.x as f32;
    let fy = frame.y as f32;
    let max_coord = SAM_INPUT_SIZE as f32;

    let scaled_box = prompt.bbox.map(|b| {
        [
            ((b.x1 - fx) * sx).clamp(0.0, max_coord),
            ((b.y1 - fy) * sy).clamp(0.0, max_coord),
            ((b.x2 - fx) * sx).clamp(0.0, max_coord),
            ((b.y2 - fy) * sy).clamp(0.0, max_coord),
        ]
    });

    let mut scaled_pts = Vec::with_capacity(prompt.points.len());
    let mut labels = Vec::with_capacity(prompt.points.len());
    for pt in &prompt.points {
        scaled_pts.push([
            ((pt.x - fx) * sx).clamp(0.0, max_coord),
            ((pt.y - fy) * sy).clamp(0.0, max_coord),
        ]);
        labels.push(if pt.positive { 1i64 } else { 0i64 });
    }

    (scaled_box, scaled_pts, labels)
}

/// Bilinearly upscale a `src_w × src_h` float32 logit grid to `dst_w × dst_h`
/// and convert to an 8-bit `GrayImage` (binary threshold or soft sigmoid alpha).
pub(crate) fn upscale_logits_to_mask(
    logits: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: u32,
    dst_h: u32,
    threshold: f32,
    soft_alpha: bool,
) -> GrayImage {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh];
    if src_w == 0 || src_h == 0 || dw == 0 || dh == 0 || logits.len() < src_w * src_h {
        return GrayImage::new(dst_w, dst_h);
    }

    let scale_x = src_w as f32 / dw as f32;
    let scale_y = src_h as f32 / dh as f32;
    let max_sx = (src_w - 1) as f32;
    let max_sy = (src_h - 1) as f32;

    for y in 0..dh {
        // Align pixel centers (`(y + 0.5) * scale - 0.5`), matching PyTorch
        // `F.interpolate(..., mode='bilinear', align_corners=False)`.
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let out_row = y * dw;

        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;

            let v00 = logits[row0 + x0];
            let v10 = logits[row0 + x1];
            let v01 = logits[row1 + x0];
            let v11 = logits[row1 + x1];

            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            let val = top + (bot - top) * fy;

            out[out_row + x] = if soft_alpha {
                (sigmoid_f32(val).clamp(0.0, 1.0) * 255.0).round() as u8
            } else if val > threshold {
                255
            } else {
                0
            };
        }
    }

    GrayImage::from_raw(dst_w, dst_h, out).unwrap_or_else(|| GrayImage::new(dst_w, dst_h))
}

/// Select the winning mask index from SAM 2.1's 3 candidate masks.
pub(crate) fn select_mask_index(iou_scores: [f32; 3], explicit: Option<usize>) -> Result<usize> {
    if let Some(idx) = explicit {
        if idx > 2 {
            bail!("Invalid `mask_index` ({idx}): SAM 2.1 produces 3 candidate masks (0, 1, or 2).");
        }
        return Ok(idx);
    }
    let mut best_idx = 0usize;
    let mut best_score = iou_scores[0];
    for (i, &score) in iou_scores.iter().enumerate().skip(1) {
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    Ok(best_idx)
}

/// Embed a crop-local mask back into a full `(orig_w, orig_h)` canvas.
pub(crate) fn place_crop_mask_on_canvas(
    crop_mask: &GrayImage,
    frame: CropFrame,
    orig_w: u32,
    orig_h: u32,
) -> GrayImage {
    if frame.x == 0 && frame.y == 0 && frame.width == orig_w && frame.height == orig_h {
        return crop_mask.clone();
    }
    let mut canvas = GrayImage::new(orig_w, orig_h);
    let cw = crop_mask.width().min(orig_w.saturating_sub(frame.x));
    let ch = crop_mask.height().min(orig_h.saturating_sub(frame.y));
    let src_raw = crop_mask.as_raw();
    let dst_raw: &mut [u8] = canvas.as_mut();
    let src_stride = crop_mask.width() as usize;
    let dst_stride = orig_w as usize;
    let copy_w = cw as usize;

    for row in 0..ch as usize {
        let src_start = row * src_stride;
        let dst_start = (frame.y as usize + row) * dst_stride + frame.x as usize;
        dst_raw[dst_start..dst_start + copy_w]
            .copy_from_slice(&src_raw[src_start..src_start + copy_w]);
    }
    canvas
}

/// Compute a fast stable fingerprint of an image for embedding-cache keying.
pub fn image_fingerprint(raw_file_bytes: Option<&[u8]>, img: &DynamicImage) -> String {
    if let Some(bytes) = raw_file_bytes {
        return sha256_hex(bytes);
    }
    let rgb = img.to_rgb8();
    sha256_hex(rgb.as_raw())
}

// ── Public inference entry point ─────────────────────────────────────────────

/// Run SAM 2.1 prompted segmentation on `img` using an already-resolved ONNX
/// model pair (`ensure_sam_model` should be awaited before spawning this on a
/// blocking thread).
pub fn segment_image(
    img: &DynamicImage,
    image_fp: &str,
    prompt: &SamPrompt,
    model: &ResolvedSamModel,
    threads: usize,
    opts: SamOptions,
) -> Result<SamResult> {
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        bail!("Cannot segment a zero-sized image ({orig_w}x{orig_h}).");
    }
    if prompt.bbox.is_none() && prompt.points.is_empty() {
        bail!("SAM 2.1 requires at least a bounding `box` or one prompt point.");
    }

    let normalized_prompt = SamPrompt {
        bbox: match prompt.bbox {
            Some(b) => Some(b.normalized(orig_w, orig_h)?),
            None => None,
        },
        points: prompt
            .points
            .iter()
            .map(|p| PromptPoint {
                x: p.x.clamp(0.0, orig_w as f32),
                y: p.y.clamp(0.0, orig_h as f32),
                positive: p.positive,
            })
            .collect(),
    };

    let (frame, used_crop) = compute_crop_frame(orig_w, orig_h, &normalized_prompt, opts);
    let cache_key = EmbeddingKey {
        encoder_path: model.encoder_path.clone(),
        image_fingerprint: image_fp.to_string(),
        crop_frame: frame,
    };

    let (embeddings, embedding_cache_hit) = if let Some(hit) = lookup_cached_embeddings(&cache_key)
    {
        (hit, true)
    } else {
        let crop_img = if used_crop {
            img.crop_imm(frame.x, frame.y, frame.width, frame.height)
        } else {
            img.clone()
        };
        let nchw = preprocess_sam2(&crop_img);
        let pixel_tensor = Tensor::from_array((
            [1usize, 3, SAM_INPUT_SIZE as usize, SAM_INPUT_SIZE as usize],
            nchw,
        ))
        .map_err(|e| anyhow!("Failed to construct SAM 2.1 pixel_values tensor: {e}"))?;

        let levels = {
            let mut guard = session_mutex()
                .lock()
                .map_err(|_| anyhow!("SAM 2.1 session lock poisoned"))?;
            let sessions = ensure_sessions(&mut guard, model, threads)?;
            let enc_input_name = sessions
                .encoder
                .inputs()
                .first()
                .map(|o| o.name().to_string())
                .unwrap_or_else(|| "pixel_values".to_string());

            let enc_out = sessions
                .encoder
                .run(ort::inputs![enc_input_name => pixel_tensor])
                .map_err(|e| anyhow!("SAM 2.1 vision encoder inference failed: {e}"))?;

            extract_encoder_embeddings(&enc_out)?
        };

        insert_cached_embeddings(cache_key, levels.clone());
        (levels, false)
    };

    let (scaled_box, scaled_pts, labels) = scale_prompt_to_sam(&normalized_prompt, frame);

    let emb0 = Tensor::from_array((embeddings[0].dims.clone(), embeddings[0].data.clone()))
        .map_err(|e| anyhow!("Failed to build image_embeddings.0 tensor: {e}"))?;
    let emb1 = Tensor::from_array((embeddings[1].dims.clone(), embeddings[1].data.clone()))
        .map_err(|e| anyhow!("Failed to build image_embeddings.1 tensor: {e}"))?;
    let emb2 = Tensor::from_array((embeddings[2].dims.clone(), embeddings[2].data.clone()))
        .map_err(|e| anyhow!("Failed to build image_embeddings.2 tensor: {e}"))?;

    let (pts_tensor, labels_tensor, boxes_tensor) =
        build_prompt_tensors(scaled_box, &scaled_pts, &labels)?;

    let decoded = {
        let mut guard = session_mutex()
            .lock()
            .map_err(|_| anyhow!("SAM 2.1 session lock poisoned"))?;
        let sessions = ensure_sessions(&mut guard, model, threads)?;

        let dec_out = sessions
            .decoder
            .run(ort::inputs![
                "image_embeddings.0" => emb0,
                "image_embeddings.1" => emb1,
                "image_embeddings.2" => emb2,
                "input_points" => pts_tensor,
                "input_labels" => labels_tensor,
                "input_boxes" => boxes_tensor,
            ])
            .map_err(|e| anyhow!("SAM 2.1 mask decoder inference failed: {e}"))?;

        extract_decoder_outputs(&dec_out)?
    };

    let selected_mask_index = select_mask_index(decoded.iou_scores, opts.mask_index)?;
    let (mask_h, mask_w, mask_slice) = slice_candidate_mask(
        &decoded.pred_masks_dims,
        &decoded.pred_masks_data,
        selected_mask_index,
    )?;

    let crop_mask = upscale_logits_to_mask(
        mask_slice,
        mask_w,
        mask_h,
        frame.width,
        frame.height,
        opts.threshold,
        opts.soft_alpha,
    );
    let mask = place_crop_mask_on_canvas(&crop_mask, frame, orig_w, orig_h);

    Ok(SamResult {
        mask,
        iou_scores: decoded.iou_scores,
        selected_mask_index,
        object_score_logit: decoded.object_score_logit,
        crop_frame: frame,
        used_crop,
        embedding_cache_hit,
    })
}

fn build_prompt_tensors(
    scaled_box: Option<[f32; 4]>,
    scaled_pts: &[[f32; 2]],
    labels: &[i64],
) -> Result<(Tensor<f32>, Tensor<i64>, Tensor<f32>)> {
    let n_pts = scaled_pts.len();
    let pts_flat: Vec<f32> = scaled_pts.iter().flat_map(|p| [p[0], p[1]]).collect();
    let pts_tensor = Tensor::from_array(([1usize, 1, n_pts, 2], pts_flat))
        .map_err(|e| anyhow!("Failed to construct SAM 2.1 input_points tensor: {e}"))?;

    let labels_tensor = Tensor::from_array(([1usize, 1, n_pts], labels.to_vec()))
        .map_err(|e| anyhow!("Failed to construct SAM 2.1 input_labels tensor: {e}"))?;

    let boxes_tensor = match scaled_box {
        Some(b) => Tensor::from_array(([1usize, 1, 4], b.to_vec())),
        None => Tensor::from_array(([1usize, 0, 4], Vec::<f32>::new())),
    }
    .map_err(|e| anyhow!("Failed to construct SAM 2.1 input_boxes tensor: {e}"))?;

    Ok((pts_tensor, labels_tensor, boxes_tensor))
}

fn extract_f32_output(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    fallback_idx: usize,
) -> Result<(Vec<usize>, Vec<f32>)> {
    if let Some(val) = outputs.get(name) {
        let (shape, data) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract f32 tensor '{name}': {e}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        return Ok((dims, data.to_vec()));
    }
    if let Some((_, val)) = outputs.iter().nth(fallback_idx) {
        let (shape, data) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract f32 tensor '{name}': {e}"))?;
        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        return Ok((dims, data.to_vec()));
    }
    bail!("SAM 2.1 model missing output '{name}'")
}

fn extract_encoder_embeddings(
    outputs: &ort::session::SessionOutputs<'_>,
) -> Result<[EmbeddingTensor; 3]> {
    let names = [
        "image_embeddings.0",
        "image_embeddings.1",
        "image_embeddings.2",
    ];
    let mut extracted: Vec<EmbeddingTensor> = Vec::with_capacity(3);
    for (idx, name) in names.iter().enumerate() {
        let (dims, data) = extract_f32_output(outputs, name, idx)?;
        extracted.push(EmbeddingTensor { dims, data });
    }
    extracted
        .try_into()
        .map_err(|_| anyhow!("Expected exactly 3 SAM 2.1 encoder embedding tensors"))
}

struct RawDecoderOutput {
    iou_scores: [f32; 3],
    pred_masks_dims: Vec<usize>,
    pred_masks_data: Vec<f32>,
    object_score_logit: f32,
}

fn extract_decoder_outputs(outputs: &ort::session::SessionOutputs<'_>) -> Result<RawDecoderOutput> {
    let (_, iou_data) = extract_f32_output(outputs, "iou_scores", 0)?;
    if iou_data.len() < 3 {
        bail!(
            "SAM 2.1 'iou_scores' had {} element(s); expected at least 3",
            iou_data.len()
        );
    }
    let iou_scores = [iou_data[0], iou_data[1], iou_data[2]];

    let (pred_masks_dims, pred_masks_data) = extract_f32_output(outputs, "pred_masks", 1)?;

    let object_score_logit = outputs
        .get("object_score_logits")
        .and_then(|v| v.try_extract_tensor::<f32>().ok())
        .and_then(|(_, d)| d.first().copied())
        .unwrap_or(0.0);

    Ok(RawDecoderOutput {
        iou_scores,
        pred_masks_dims,
        pred_masks_data,
        object_score_logit,
    })
}

/// Extract the `(H, W)` logit slice for candidate `mask_idx` (`0..=2`) from
/// `pred_masks` shaped `[1, 1, 3, H, W]` (or `[1, 3, H, W]`).
pub(crate) fn slice_candidate_mask<'a>(
    dims: &[usize],
    data: &'a [f32],
    mask_idx: usize,
) -> Result<(usize, usize, &'a [f32])> {
    let (num_masks, h, w) = match dims {
        [1, 1, m, h, w] | [1, m, h, w] | [m, h, w] => (*m, *h, *w),
        other => bail!("Unexpected SAM 2.1 pred_masks shape {other:?}"),
    };
    if mask_idx >= num_masks {
        bail!("Requested mask_index {mask_idx} out of bounds for {num_masks} masks");
    }
    let plane = h
        .checked_mul(w)
        .context("SAM 2.1 pred_masks dimensions overflow")?;
    let start = mask_idx
        .checked_mul(plane)
        .context("SAM 2.1 pred_masks offset overflow")?;
    let end = start
        .checked_add(plane)
        .context("SAM 2.1 pred_masks slice overflow")?;
    if end > data.len() {
        bail!(
            "SAM 2.1 pred_masks buffer too short ({} elements, need {end})",
            data.len()
        );
    }
    Ok((h, w, &data[start..end]))
}
