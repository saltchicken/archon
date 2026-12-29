//! `face` — local CPU ONNX face detection, smart portrait cropping, redaction,
//! and ArcFace identity matching (`compare`, `rank`, `cluster`).
//!
//! Powered by InsightFace SCRFD + ArcFace ONNX models via `ort` (ONNX Runtime
//! on CPU, keeping zero VRAM contention with ComfyUI / Ollama). Supports:
//! - `detect`: locate faces with bounding boxes, confidence scores, and 5-point
//!   landmarks (optionally saving an annotated preview image for inline TUI view).
//! - `crop`: smart face-centered portrait crop (padding, headroom, aspect ratio,
//!   optional resize, optional eye-level alignment; single or all faces).
//! - `blur`: redact detected faces via Gaussian blur or pixelation.
//! - `compare`: compare reference face(s) against one or more target images via
//!   ArcFace cosine similarity.
//! - `rank`: scan a directory (e.g. LoRA dataset or video frames) and rank images
//!   by identity similarity against one or more reference images (centroid).
//! - `cluster`: group faces across a directory or image list into identity
//!   clusters via average-linkage agglomerative clustering (UPGMA).

pub(crate) mod align;
pub(crate) mod cache;
pub(crate) mod detector;
pub(crate) mod embedder;
pub(crate) mod ops;

use self::{
    cache::{EmbeddingCache, detect_and_embed_file, open_optional_cache},
    detector::{DetectOptions, FaceDetection, detect_faces, ensure_detector_model},
    embedder::{EmbeddedFace, centroid_embedding, ensure_recognizer_model},
    ops::{
        BlurMode, CandidateMatch, ClusterFaceItem, FaceSelector, PortraitCropParams,
        annotate_faces, best_face_match, blur_faces, cluster_face_embeddings, crop_face,
        parse_aspect_ratio,
    },
};
use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::{canonical_if_under_image_dirs, has_image_extension},
    image_gen,
    image_ref::{EmptyFallback, resolve_local_image},
};
use crate::config::expand_tilde;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, GenericImageView, ImageFormat, Rgba, codecs::jpeg::JpegEncoder};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    collections::HashSet,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const DEFAULT_SCAN_LIMIT: usize = 500;
const MAX_SCAN_LIMIT: usize = 5000;

pub struct Tool;

// ── Actions & Args ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum FaceAction {
    /// Detect faces and report bounding boxes, confidence scores, and 5-point
    /// landmarks. Pass `annotate: true` to also render an annotated preview.
    #[default]
    Detect,
    /// Smart portrait crop centered on a detected face (or all faces), with
    /// configurable padding, headroom, aspect ratio, resize, and eye-level alignment.
    Crop,
    /// Redact detected face(s) using Gaussian blur or pixelation.
    Blur,
    /// Compare reference face(s) (`image` / `reference_images`) against
    /// `compare_image` and/or `images` using ArcFace cosine similarity.
    Compare,
    /// Rank all images in `dir` (and/or `images`) by ArcFace identity similarity
    /// against reference `image` / `reference_images` (multi-angle centroid).
    Rank,
    /// Group faces across `dir` (and/or `images`) into identity clusters using
    /// average-linkage agglomerative clustering (UPGMA).
    Cluster,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FaceArgs {
    /// Operation to perform: `detect` (default), `crop`, `blur`, `compare`,
    /// `rank`, or `cluster`.
    #[serde(default)]
    action: FaceAction,
    /// Input image (or primary reference image for `compare`/`rank`): local path
    /// (workspace, configured image output dir, temp dir, or `read_roots`) or
    /// session selector (`i#N`, `attachment`, `attachment:N`, `last_generated`,
    /// `last_edited`, `last_video:last_frame`). Defaults to the latest attachment
    /// when omitted for `detect`/`crop`/`blur` (and for `compare`/`rank` when
    /// `reference_images` is also empty).
    #[serde(default)]
    image: String,
    /// Optional list of reference image paths/selectors for `compare` or `rank`.
    /// When multiple reference images are supplied (e.g. front + 3/4 + profile),
    /// their L2-normalized ArcFace embeddings are averaged into a centroid for
    /// stronger cross-angle matching.
    #[serde(default)]
    reference_images: Vec<String>,
    /// Target image path/selector to compare against for `compare`.
    #[serde(default)]
    compare_image: String,
    /// List of target image paths/selectors for `compare`, `rank`, or `cluster`.
    #[serde(default)]
    images: Vec<String>,
    /// Directory of raster images to scan for `rank` or `cluster` (defaults to
    /// `"."` when `images` is empty). Validated against workspace, `read_roots`,
    /// and the configured image output directory.
    #[serde(default)]
    dir: String,
    /// Recurse into subdirectories when scanning `dir` for `rank` or `cluster`
    /// (default `false`).
    #[serde(default)]
    recursive: bool,
    /// Output file path — set ONLY when the user explicitly requests a specific
    /// file path or directory (`detect`/`crop`/`blur`; relative paths resolve
    /// against the workspace root). When omitted (preferred), writes a new
    /// non-destructive file into the configured image output directory
    /// (`~/.cache/archon/images` by default). When cropping multiple faces
    /// (`face: "all"`), suffixes `_0`, `_1`, ... are appended before the
    /// extension.
    #[serde(default)]
    output: String,
    /// Overwrite the input file in place (supported for `blur` and single-face
    /// `crop`; ignored for other actions).
    #[serde(default)]
    in_place: bool,

    // ── detection & matching tuning ─────────────────────────────────────────
    /// Override minimum face detection confidence in `(0.0, 1.0)` (default from
    /// `[face]` config, `0.5`).
    #[serde(default)]
    min_confidence: Option<f32>,
    /// Override NMS IoU threshold in `(0.0, 1.0)` (default from `[face]` config, `0.4`).
    #[serde(default)]
    nms_iou: Option<f32>,
    /// Override cosine similarity threshold in `(0.0, 1.0)` for `compare`,
    /// `rank`, and `cluster` (default from `[face]` config, `0.40`).
    #[serde(default)]
    similarity_threshold: Option<f32>,
    /// For `rank`: optional display filter — only list images scoring at least
    /// `min_similarity` (summary counts still reflect the full scan).
    #[serde(default)]
    min_similarity: Option<f32>,
    /// Maximum number of images to scan in `dir` for `rank`/`cluster` (default
    /// `500`, max `5000`).
    #[serde(default)]
    limit: Option<usize>,
    /// Override `[face] cache_enabled` for `compare`/`rank`/`cluster` (`false`
    /// bypasses the SQLite embedding cache for this call).
    #[serde(default)]
    use_cache: Option<bool>,
    /// For `detect`: draw bounding boxes, face index tags, and 5-point landmarks
    /// onto a copy of the image and save it for inline TUI preview.
    #[serde(default)]
    annotate: bool,

    // ── face selection (crop / blur / compare / rank / cluster) ─────────────
    /// Target face(s): `"largest"` (default for `crop` and reference images in
    /// `compare`/`rank`), `"all"` (default for `blur` and `cluster`), or 0-based
    /// index(es) like `"0"` or `"0,2"` (sorted largest-first).
    #[serde(default)]
    face: String,

    // ── crop options ────────────────────────────────────────────────────────
    /// Scale multiplier around the raw face box (`crop` default `2.2` for portrait
    /// framing with hair/shoulders; `blur` default `1.0`).
    #[serde(default)]
    padding: Option<f32>,
    /// For `crop`: upward vertical bias in face-height units so hair is not clipped
    /// (default `0.15`; set `0.0` for exact bbox centering).
    #[serde(default)]
    headroom: Option<f32>,
    /// For `crop`: target aspect ratio in `W:H` format (e.g. `"1:1"`, `"3:4"`, `"16:9"`).
    /// Defaults to `width:height` if both are set, otherwise `1:1` square.
    #[serde(default)]
    aspect_ratio: String,
    /// For `crop`: optional final resize width in pixels.
    #[serde(default)]
    width: Option<u32>,
    /// For `crop`: optional final resize height in pixels.
    #[serde(default)]
    height: Option<u32>,
    /// For `crop`: rotate the crop to level the eyes horizontally using the
    /// detected landmarks (default `false`).
    #[serde(default)]
    align: bool,

    // ── blur options ────────────────────────────────────────────────────────
    /// For `blur`: redaction style — `"gaussian"` (default) or `"pixelate"`.
    #[serde(default)]
    blur_mode: String,
    /// For `blur`: Gaussian sigma or pixelate block size in pixels (auto-scaled
    /// to face size when omitted).
    #[serde(default)]
    strength: Option<f32>,

    // ── encoding ────────────────────────────────────────────────────────────
    /// JPEG quality `1..=100` when saving `.jpg`/`.jpeg` (default `90`).
    #[serde(default)]
    quality: Option<u32>,
}

// ── File I/O & registration helpers ──────────────────────────────────────────

fn format_from_extension(s: &str) -> Option<ImageFormat> {
    let ext = s.rsplit('.').next()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "png" => ImageFormat::Png,
        "jpg" | "jpeg" => ImageFormat::Jpeg,
        "webp" => ImageFormat::WebP,
        "bmp" => ImageFormat::Bmp,
        "tif" | "tiff" => ImageFormat::Tiff,
        "gif" => ImageFormat::Gif,
        _ => return None,
    })
}

fn fmt_ext(fmt: ImageFormat) -> &'static str {
    match fmt {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpg",
        ImageFormat::WebP => "webp",
        ImageFormat::Bmp => "bmp",
        ImageFormat::Tiff => "tiff",
        ImageFormat::Gif => "gif",
        _ => "png",
    }
}

fn target_format(output_arg: &str, input: &Path) -> ImageFormat {
    let out = output_arg.trim();
    if !out.is_empty()
        && let Some(f) = format_from_extension(out)
    {
        return f;
    }
    if let Some(ext) = input.extension().and_then(|e| e.to_str())
        && let Some(f) = format_from_extension(ext)
    {
        return f;
    }
    ImageFormat::Png
}

fn append_index_suffix(path: &Path, idx: usize) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("face");
    let ext = path.extension().and_then(|e| e.to_str());
    let name = match ext {
        Some(e) if !e.is_empty() => format!("{stem}_{idx}.{e}"),
        _ => format!("{stem}_{idx}"),
    };
    path.with_file_name(name)
}

fn resolve_output_path(
    output_arg: &str,
    in_place: bool,
    prefix: &str,
    suffix_idx: Option<usize>,
    input: &Path,
    fmt: ImageFormat,
    ctx: &ToolContext,
) -> Result<PathBuf> {
    if in_place {
        if suffix_idx.is_some() {
            bail!("`in_place: true` cannot be used when outputting multiple face crops.");
        }
        let out_dir = image_gen::resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
        let in_media_dir = canonical_if_under_image_dirs(input, &out_dir).is_some();
        let in_write_root = dunce::canonicalize(input)
            .ok()
            .is_some_and(|c| ctx.matching_write_root(&c).is_some());
        if !in_media_dir && !in_write_root {
            bail!(
                "Security violation: cannot edit '{}' in place because it is outside current directory, configured write_roots, and image output directory",
                input.display()
            );
        }
        return Ok(input.to_path_buf());
    }

    let out = output_arg.trim();
    if !out.is_empty() {
        let (base_path, _) = ctx.resolve_writable_path(out, /*overwrite*/ true)?;
        let final_path = match suffix_idx {
            Some(i) => append_index_suffix(&base_path, i),
            None => base_path,
        };
        if let Some(parent) = final_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("Cannot create output directory {}", parent.display()))?;
        }
        return Ok(final_path);
    }

    let out_dir = image_gen::resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("Cannot create image output directory {}", out_dir.display()))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    let name = match suffix_idx {
        Some(i) => format!("{prefix}_{ts}_{i}.{}", fmt_ext(fmt)),
        None => format!("{prefix}_{ts}.{}", fmt_ext(fmt)),
    };
    Ok(out_dir.join(name))
}

fn save_rgba(
    buf: &image::ImageBuffer<Rgba<u8>, Vec<u8>>,
    path: &Path,
    fmt: ImageFormat,
    quality: Option<u32>,
) -> Result<()> {
    match fmt {
        ImageFormat::Jpeg => {
            let q = quality.unwrap_or(90).clamp(1, 100) as u8;
            let file = fs::File::create(path)
                .with_context(|| format!("Cannot create output file: {}", path.display()))?;
            let mut enc = JpegEncoder::new_with_quality(file, q);
            enc.encode_image(buf)
                .with_context(|| "Failed to encode JPEG")?;
        }
        _ => buf
            .save_with_format(path, fmt)
            .with_context(|| format!("Failed to save image as {fmt:?}"))?,
    }
    Ok(())
}

fn register_edited(input: &Path, out_path: &Path, ctx: &ToolContext) -> Option<u64> {
    ctx.attachments.as_deref().and_then(|reg| {
        let parent_id = reg.id_for_path(input);
        reg.register_external_for_session(
            ctx.session_id.as_deref(),
            out_path,
            crate::attachments::ImageKind::Edited,
            parent_id,
        )
        .map(|e| e.id)
    })
}

fn open_image(path: &Path) -> Result<DynamicImage> {
    image::open(path).with_context(|| {
        format!(
            "Cannot open image '{}' — is it a valid raster image (png/jpg/webp/bmp/tiff/gif)?",
            path.display()
        )
    })
}

// ── Action execution ─────────────────────────────────────────────────────────

fn format_detection_report(
    input: &Path,
    img_w: u32,
    img_h: u32,
    faces: &[FaceDetection],
) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "Detected {} face(s) in {} ({img_w}x{img_h}):",
        faces.len(),
        input.display()
    );
    for (idx, f) in faces.iter().enumerate() {
        let x = f.bbox[0].round() as i32;
        let y = f.bbox[1].round() as i32;
        let w = f.width().round() as i32;
        let h = f.height().round() as i32;
        let _ = writeln!(
            s,
            "  [{idx}] score={:.3} bbox=({x}, {y}, {w}x{h}) xyxy=[{:.1}, {:.1}, {:.1}, {:.1}]",
            f.score, f.bbox[0], f.bbox[1], f.bbox[2], f.bbox[3]
        );
        if let Some(lms) = f.landmarks.as_ref() {
            let _ = writeln!(
                s,
                "      landmarks: left_eye=({:.1},{:.1}) right_eye=({:.1},{:.1}) nose=({:.1},{:.1}) mouth_l=({:.1},{:.1}) mouth_r=({:.1},{:.1})",
                lms[0][0],
                lms[0][1],
                lms[1][0],
                lms[1][1],
                lms[2][0],
                lms[2][1],
                lms[3][0],
                lms[3][1],
                lms[4][0],
                lms[4][1],
            );
        }
    }
    s
}

/// Core dispatch separated from ONNX inference so unit tests can exercise all
/// actions deterministically with pre-supplied `FaceDetection`s as well.
fn execute_with_detections(
    args: &FaceArgs,
    input: &Path,
    img: &DynamicImage,
    faces: &[FaceDetection],
    ctx: &ToolContext,
) -> Result<String> {
    let (img_w, img_h) = img.dimensions();

    match args.action {
        FaceAction::Detect => {
            let mut out = format_detection_report(input, img_w, img_h, faces);
            if args.annotate {
                let annotated = annotate_faces(img, faces);
                let fmt = target_format(&args.output, input);
                let out_path =
                    resolve_output_path(&args.output, false, "face_detect", None, input, fmt, ctx)?;
                save_rgba(&annotated, &out_path, fmt, args.quality)?;
                let handle = register_edited(input, &out_path, ctx)
                    .map(|id| format!(" [i#{id}]"))
                    .unwrap_or_default();
                let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
                let _ = writeln!(
                    out,
                    "Annotated preview -> {img_w}x{img_h} ({} KB){handle}",
                    size / 1024
                );
                let _ = writeln!(out, "  image: {}", out_path.display());
            }
            Ok(out)
        }

        FaceAction::Crop => {
            let selector = FaceSelector::parse(&args.face, /*default_all*/ false)?;
            let indices = selector.resolve(faces)?;
            let aspect_ratio = parse_aspect_ratio(&args.aspect_ratio)?;
            let params = PortraitCropParams {
                padding: args.padding.unwrap_or(2.2),
                headroom: args.headroom.unwrap_or(0.15),
                aspect_ratio,
                target_width: args.width,
                target_height: args.height,
                align: args.align,
            };

            let multi = indices.len() > 1;
            let fmt = target_format(&args.output, input);
            let mut s = String::new();

            for &face_idx in &indices {
                let face = &faces[face_idx];
                let (cropped, rect, roll_deg) = crop_face(img, face, &params)?;
                let (ow, oh) = cropped.dimensions();
                let suffix = multi.then_some(face_idx);
                let out_path = resolve_output_path(
                    &args.output,
                    args.in_place,
                    "face_crop",
                    suffix,
                    input,
                    fmt,
                    ctx,
                )?;
                let rgba = cropped.to_rgba8();
                save_rgba(&rgba, &out_path, fmt, args.quality)?;
                let handle = register_edited(input, &out_path, ctx)
                    .map(|id| format!(" [i#{id}]"))
                    .unwrap_or_default();
                let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
                let align_note = roll_deg
                    .map(|deg| format!(", aligned {deg:+.1}°"))
                    .unwrap_or_default();
                let _ = writeln!(
                    s,
                    "Cropped face [{face_idx}] (src {}x{} at ({},{}) {align_note}) -> {ow}x{oh} ({} KB){handle}",
                    rect.width,
                    rect.height,
                    rect.x,
                    rect.y,
                    size / 1024
                );
                let _ = writeln!(s, "  image: {}", out_path.display());
            }
            Ok(s)
        }

        FaceAction::Blur => {
            let selector = FaceSelector::parse(&args.face, /*default_all*/ true)?;
            let indices = selector.resolve(faces)?;
            let mode = BlurMode::parse(&args.blur_mode)?;
            let padding = args.padding.unwrap_or(1.0);

            let mut canvas = img.to_rgba8();
            blur_faces(&mut canvas, faces, &indices, mode, padding, args.strength);

            let fmt = target_format(&args.output, input);
            let out_path = resolve_output_path(
                &args.output,
                args.in_place,
                "face_blur",
                None,
                input,
                fmt,
                ctx,
            )?;
            save_rgba(&canvas, &out_path, fmt, args.quality)?;
            let handle = register_edited(input, &out_path, ctx)
                .map(|id| format!(" [i#{id}]"))
                .unwrap_or_default();
            let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            let mut s = String::new();
            let _ = writeln!(
                s,
                "Redacted {} face(s) ({}) -> {img_w}x{img_h} ({} KB){handle}",
                indices.len(),
                mode.as_str(),
                size / 1024
            );
            let _ = writeln!(s, "  image: {}", out_path.display());
            Ok(s)
        }

        FaceAction::Compare | FaceAction::Rank | FaceAction::Cluster => {
            bail!(
                "Action {:?} requires ArcFace recognition dispatch.",
                args.action
            );
        }
    }
}

// ── Phase 2: Identity comparison, directory ranking, and clustering ──────────

fn effective_threshold(args: &FaceArgs, ctx: &ToolContext) -> f32 {
    args.similarity_threshold
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.05, 0.99))
        .unwrap_or_else(|| ctx.config.face.effective_similarity_threshold())
}

fn recognizer_label(ctx: &ToolContext) -> String {
    ctx.config
        .face
        .resolved_recognizer_path()
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("w600k_r50.onnx")
        .to_string()
}

fn display_path(path: &Path, base: Option<&Path>) -> String {
    if let Some(root) = base
        && let Ok(rel) = path.strip_prefix(root)
        && !rel.as_os_str().is_empty()
    {
        return rel.to_string_lossy().into_owned();
    }
    path.file_name()
        .and_then(|s| s.to_str())
        .map(String::from)
        .unwrap_or_else(|| path.display().to_string())
}

/// Resolve a directory for `rank`/`cluster`: allowed under CWD, `read_roots`,
/// `write_roots`, or the configured ComfyUI image output directory.
fn resolve_scan_directory(raw_dir: &str, ctx: &ToolContext) -> Result<PathBuf> {
    let trimmed = raw_dir.trim();
    let dir_opt = (!trimmed.is_empty()).then_some(trimmed);
    if let Ok(canon) = ctx.resolve_command_dir(dir_opt, /*require_write*/ false) {
        return Ok(canon);
    }

    if !trimmed.is_empty() {
        let expanded = expand_tilde(trimmed);
        let out_dir = image_gen::resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
        if let Ok(canon) = dunce::canonicalize(&expanded)
            && canon.is_dir()
            && let Ok(canon_out) = dunce::canonicalize(&out_dir)
            && canon.starts_with(&canon_out)
        {
            return Ok(canon);
        }
    }

    // Re-run `resolve_command_dir` to surface its exact security/not-found error.
    ctx.resolve_command_dir(dir_opt, false)
}

fn is_hidden_name(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.starts_with('.'))
}

fn collect_images_recursive(
    dir: &Path,
    recursive: bool,
    allow_hidden: bool,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in
        fs::read_dir(dir).with_context(|| format!("Cannot read directory '{}'", dir.display()))?
    {
        let Ok(entry) = entry else {
            continue;
        };
        entries.push(entry.path());
    }
    entries.sort();

    for path in entries {
        if !allow_hidden && is_hidden_name(&path) {
            continue;
        }
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            if recursive {
                collect_images_recursive(&path, true, allow_hidden, out)?;
            }
        } else if meta.is_file() && has_image_extension(&path) {
            out.push(dunce::canonicalize(&path).unwrap_or(path));
        }
    }
    Ok(())
}

/// Collect sorted raster image paths under `dir`, capped at `max_images`.
/// Returns `(paths, total_found_before_cap)`.
fn collect_directory_images(
    dir: &Path,
    recursive: bool,
    allow_hidden: bool,
    max_images: usize,
) -> Result<(Vec<PathBuf>, usize)> {
    let mut all = Vec::new();
    collect_images_recursive(dir, recursive, allow_hidden, &mut all)?;
    all.sort();
    let total = all.len();
    if all.len() > max_images {
        all.truncate(max_images);
    }
    Ok((all, total))
}

fn resolve_reference_paths(args: &FaceArgs, ctx: &ToolContext) -> Result<Vec<PathBuf>> {
    let mut raw_list: Vec<&str> = Vec::new();
    if !args.image.trim().is_empty() {
        raw_list.push(args.image.trim());
    }
    for s in &args.reference_images {
        let t = s.trim();
        if !t.is_empty() {
            raw_list.push(t);
        }
    }
    if raw_list.is_empty() {
        // Fall back to latest attachment if neither `image` nor `reference_images` was passed.
        let resolved = resolve_local_image("", ctx, EmptyFallback::LatestAttachment)?;
        return Ok(vec![resolved.path]);
    }
    let mut paths = Vec::with_capacity(raw_list.len());
    for raw in raw_list {
        let resolved = resolve_local_image(raw, ctx, EmptyFallback::LatestAttachment)?;
        if !paths.contains(&resolved.path) {
            paths.push(resolved.path);
        }
    }
    Ok(paths)
}

#[derive(Default)]
struct CacheStats {
    hits: usize,
    misses: usize,
}

impl CacheStats {
    fn record(&mut self, hit: bool) {
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    fn format_tag(&self, cache_active: bool) -> String {
        if cache_active {
            format!("cache: {} hit / {} miss", self.hits, self.misses)
        } else {
            "cache: off".into()
        }
    }
}

fn build_reference_centroid(
    ref_paths: &[PathBuf],
    face_selector: &FaceSelector,
    ctx: &ToolContext,
    detect_opts: DetectOptions,
    cache: Option<&EmbeddingCache>,
    stats: &mut CacheStats,
) -> Result<(Vec<f32>, Vec<String>)> {
    let mut collected: Vec<Vec<f32>> = Vec::new();
    let mut descriptions: Vec<String> = Vec::new();

    for path in ref_paths {
        let (faces, hit) = detect_and_embed_file(path, &ctx.config.face, detect_opts, cache)?;
        stats.record(hit);
        let detections: Vec<FaceDetection> = faces.iter().map(|f| f.detection.clone()).collect();
        let chosen = face_selector.resolve(&detections).with_context(|| {
            format!(
                "Failed selecting reference face in '{}'",
                display_path(path, Some(&ctx.root))
            )
        })?;
        for idx in chosen {
            let f = &faces[idx];
            collected.push(f.embedding.clone());
            descriptions.push(format!(
                "{} (face[{idx}], det={:.2})",
                display_path(path, Some(&ctx.root)),
                f.detection.score
            ));
        }
    }

    let refs: Vec<&[f32]> = collected.iter().map(Vec::as_slice).collect();
    let centroid = centroid_embedding(&refs)?;
    Ok((centroid, descriptions))
}

fn format_compare_report(
    model_name: &str,
    threshold: f32,
    cache_tag: &str,
    ref_descs: &[String],
    matches: &[CandidateMatch],
) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "Face comparison (model: {model_name}, threshold: {threshold:.3}, {cache_tag}):"
    );
    if ref_descs.len() == 1 {
        let _ = writeln!(s, "Reference: {}", ref_descs[0]);
    } else {
        let _ = writeln!(
            s,
            "Reference centroid ({} faces): {}",
            ref_descs.len(),
            ref_descs.join(", ")
        );
    }

    let mut matched_n = 0usize;
    let mut diff_n = 0usize;
    let mut no_face_n = 0usize;

    for m in matches {
        match m.best_match {
            Some((idx, sim, det)) => {
                let is_match = sim >= threshold;
                if is_match {
                    matched_n += 1;
                } else {
                    diff_n += 1;
                }
                let tag = if is_match {
                    "[MATCH]    "
                } else {
                    "[DIFFERENT]"
                };
                let _ = writeln!(
                    s,
                    "  {tag} {sim:>6.3}  {} (face[{idx}]/{}, det={det:.2})",
                    m.label, m.face_count
                );
            }
            None => {
                no_face_n += 1;
                let _ = writeln!(s, "  [NO FACE]   -----  {}", m.label);
            }
        }
    }

    let _ = writeln!(
        s,
        "Summary: {matched_n} match, {diff_n} different, {no_face_n} no-face (of {} target(s))",
        matches.len()
    );
    s
}

#[allow(clippy::too_many_arguments)]
fn format_rank_report(
    model_name: &str,
    threshold: f32,
    min_similarity: Option<f32>,
    cache_tag: &str,
    ref_descs: &[String],
    ref_labels: &HashSet<String>,
    mut matches: Vec<CandidateMatch>,
    truncated_from: Option<usize>,
) -> String {
    matches.sort_by(|a, b| match (a.best_match, b.best_match) {
        (Some((_, sa, _)), Some((_, sb, _))) => {
            sb.total_cmp(&sa).then_with(|| a.label.cmp(&b.label))
        }
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.label.cmp(&b.label),
    });

    let mut s = String::new();
    let _ = writeln!(
        s,
        "Face identity ranking (model: {model_name}, threshold: {threshold:.3}, {cache_tag}):"
    );
    if ref_descs.len() == 1 {
        let _ = writeln!(s, "Reference: {}", ref_descs[0]);
    } else {
        let _ = writeln!(
            s,
            "Reference centroid ({} faces): {}",
            ref_descs.len(),
            ref_descs.join(", ")
        );
    }
    if let Some(total) = truncated_from {
        let _ = writeln!(
            s,
            "Note: directory contained {total} images; scanned first {} (raise `limit` to scan more).",
            matches.len()
        );
    }

    let mut matched_n = 0usize;
    let mut drift_n = 0usize;
    let mut no_face_labels: Vec<&str> = Vec::new();
    let mut hidden_by_filter = 0usize;

    let mut rank_num = 0usize;
    for m in &matches {
        match m.best_match {
            Some((idx, sim, det)) => {
                let is_ref = ref_labels.contains(&m.label);
                let is_match = sim >= threshold;
                if is_match {
                    matched_n += 1;
                } else {
                    drift_n += 1;
                }
                if let Some(min_s) = min_similarity
                    && sim < min_s
                {
                    hidden_by_filter += 1;
                    continue;
                }
                rank_num += 1;
                let tag = if is_ref {
                    "[REF]  "
                } else if is_match {
                    "[MATCH]"
                } else {
                    "[DRIFT]"
                };
                let _ = writeln!(
                    s,
                    "  {rank_num:>3}. {tag} {sim:>6.3}  {} (face[{idx}]/{}, det={det:.2})",
                    m.label, m.face_count
                );
            }
            None => {
                no_face_labels.push(&m.label);
            }
        }
    }

    if !no_face_labels.is_empty() && min_similarity.is_none() {
        let _ = writeln!(s, "No faces detected ({}):", no_face_labels.len());
        for label in &no_face_labels {
            let _ = writeln!(s, "  - {label}");
        }
    }

    let mut summary = format!(
        "Summary: {matched_n} matched (>={threshold:.3}), {drift_n} below threshold, {} no-face (of {} scanned)",
        no_face_labels.len(),
        matches.len()
    );
    if hidden_by_filter > 0 {
        let _ = write!(
            summary,
            "; {hidden_by_filter} hidden by min_similarity filter"
        );
    }
    let _ = writeln!(s, "{summary}");
    s
}

fn format_cluster_report(
    model_name: &str,
    threshold: f32,
    cache_tag: &str,
    items: &[ClusterFaceItem],
    no_face_labels: &[String],
    total_images: usize,
    truncated_from: Option<usize>,
) -> String {
    let clusters = cluster_face_embeddings(items, threshold);
    let multi_clusters: Vec<_> = clusters.iter().filter(|c| c.members.len() > 1).collect();
    let singletons: Vec<_> = clusters.iter().filter(|c| c.members.len() == 1).collect();

    let mut s = String::new();
    let _ = writeln!(
        s,
        "Face identity clusters (model: {model_name}, threshold: {threshold:.3}, {cache_tag}):"
    );
    if let Some(total) = truncated_from {
        let _ = writeln!(
            s,
            "Note: directory contained {total} images; scanned first {total_images} (raise `limit` to scan more)."
        );
    }
    let _ = writeln!(
        s,
        "Scanned {total_images} image(s) -> {} face(s) in {} multi-face cluster(s), {} singleton(s), {} no-face image(s).",
        items.len(),
        multi_clusters.len(),
        singletons.len(),
        no_face_labels.len()
    );

    for (ci, cl) in multi_clusters.iter().enumerate() {
        let _ = writeln!(
            s,
            "\nCluster {} ({} faces, avg_sim={:.3}):",
            ci + 1,
            cl.members.len(),
            cl.mean_pairwise_similarity
        );
        for m in &cl.members {
            let item = &items[m.item_index];
            let face_tag = if item.face_count_in_image > 1 {
                format!(
                    " (face[{}]/{}, det={:.2})",
                    item.face_index, item.face_count_in_image, item.score
                )
            } else {
                format!(" (det={:.2})", item.score)
            };
            let _ = writeln!(
                s,
                "  sim={:.3}  {}{face_tag}",
                m.similarity_to_centroid, item.label
            );
        }
    }

    if !singletons.is_empty() {
        let _ = writeln!(s, "\nSingletons ({}):", singletons.len());
        for cl in &singletons {
            if let Some(m) = cl.members.first() {
                let item = &items[m.item_index];
                let face_tag = if item.face_count_in_image > 1 {
                    format!(
                        " (face[{}]/{}, det={:.2})",
                        item.face_index, item.face_count_in_image, item.score
                    )
                } else {
                    format!(" (det={:.2})", item.score)
                };
                let _ = writeln!(s, "  - {}{face_tag}", item.label);
            }
        }
    }

    if !no_face_labels.is_empty() {
        let _ = writeln!(s, "\nNo faces detected ({}):", no_face_labels.len());
        for label in no_face_labels {
            let _ = writeln!(s, "  - {label}");
        }
    }

    s
}

fn execute_compare(args: &FaceArgs, ctx: &ToolContext) -> Result<String> {
    let ref_paths = resolve_reference_paths(args, ctx)?;
    let mut target_raw: Vec<&str> = Vec::new();
    if !args.compare_image.trim().is_empty() {
        target_raw.push(args.compare_image.trim());
    }
    for s in &args.images {
        let t = s.trim();
        if !t.is_empty() {
            target_raw.push(t);
        }
    }
    if target_raw.is_empty() {
        bail!(
            "`compare` requires `compare_image` and/or `images` to compare against the reference."
        );
    }

    let mut target_paths = Vec::with_capacity(target_raw.len());
    for raw in target_raw {
        let resolved = resolve_local_image(raw, ctx, EmptyFallback::LatestAttachment)?;
        target_paths.push(resolved.path);
    }

    let detect_opts =
        DetectOptions::from_settings(&ctx.config.face, args.min_confidence, args.nms_iou);
    let threshold = effective_threshold(args, ctx);
    let face_selector = FaceSelector::parse(&args.face, /*default_all*/ false)?;

    let use_cache = args.use_cache.unwrap_or(ctx.config.face.cache_enabled);
    let cache = if use_cache {
        open_optional_cache(&ctx.config.face)
    } else {
        None
    };
    let mut stats = CacheStats::default();

    let (ref_emb, ref_descs) = build_reference_centroid(
        &ref_paths,
        &face_selector,
        ctx,
        detect_opts,
        cache.as_ref(),
        &mut stats,
    )?;

    let mut matches = Vec::with_capacity(target_paths.len());
    for path in &target_paths {
        let (faces, hit) =
            detect_and_embed_file(path, &ctx.config.face, detect_opts, cache.as_ref())?;
        stats.record(hit);
        let label = display_path(path, Some(&ctx.root));
        matches.push(best_face_match(label, &faces, &ref_emb));
    }

    Ok(format_compare_report(
        &recognizer_label(ctx),
        threshold,
        &stats.format_tag(cache.is_some()),
        &ref_descs,
        &matches,
    ))
}

fn collect_scan_targets(
    args: &FaceArgs,
    ctx: &ToolContext,
) -> Result<(Vec<PathBuf>, Option<PathBuf>, Option<usize>)> {
    let max_images = args
        .limit
        .unwrap_or(DEFAULT_SCAN_LIMIT)
        .clamp(1, MAX_SCAN_LIMIT);
    let mut targets: Vec<PathBuf> = Vec::new();
    let mut base_dir: Option<PathBuf> = None;
    let mut truncated_from: Option<usize> = None;

    let has_explicit_images = args.images.iter().any(|s| !s.trim().is_empty());
    let scan_dir = !args.dir.trim().is_empty() || !has_explicit_images;

    if scan_dir {
        let dir = resolve_scan_directory(&args.dir, ctx)?;
        let (dir_imgs, total) = collect_directory_images(
            &dir,
            args.recursive,
            ctx.config.app.allow_hidden,
            max_images,
        )?;
        if total > dir_imgs.len() {
            truncated_from = Some(total);
        }
        base_dir = Some(dir);
        targets.extend(dir_imgs);
    }

    for raw in &args.images {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        let resolved = resolve_local_image(t, ctx, EmptyFallback::LatestAttachment)?;
        if !targets.contains(&resolved.path) {
            targets.push(resolved.path);
        }
    }

    if targets.is_empty() {
        bail!("No raster images found to scan.");
    }
    Ok((targets, base_dir, truncated_from))
}

fn execute_rank(args: &FaceArgs, ctx: &ToolContext) -> Result<String> {
    let ref_paths = resolve_reference_paths(args, ctx)?;
    let (targets, base_dir, truncated_from) = collect_scan_targets(args, ctx)?;
    let label_root = base_dir.as_deref().unwrap_or(ctx.root.as_path());

    let detect_opts =
        DetectOptions::from_settings(&ctx.config.face, args.min_confidence, args.nms_iou);
    let threshold = effective_threshold(args, ctx);
    let face_selector = FaceSelector::parse(&args.face, /*default_all*/ false)?;

    let use_cache = args.use_cache.unwrap_or(ctx.config.face.cache_enabled);
    let cache = if use_cache {
        open_optional_cache(&ctx.config.face)
    } else {
        None
    };
    let mut stats = CacheStats::default();

    let (ref_emb, ref_descs) = build_reference_centroid(
        &ref_paths,
        &face_selector,
        ctx,
        detect_opts,
        cache.as_ref(),
        &mut stats,
    )?;

    let ref_canon: HashSet<PathBuf> = ref_paths
        .iter()
        .map(|p| dunce::canonicalize(p).unwrap_or_else(|_| p.clone()))
        .collect();
    let mut ref_labels: HashSet<String> = HashSet::new();

    let mut matches = Vec::with_capacity(targets.len());
    for path in &targets {
        let label = display_path(path, Some(label_root));
        let canon = dunce::canonicalize(path).unwrap_or_else(|_| path.clone());
        if ref_canon.contains(&canon) {
            ref_labels.insert(label.clone());
        }
        let (faces, hit) =
            detect_and_embed_file(path, &ctx.config.face, detect_opts, cache.as_ref())?;
        stats.record(hit);
        matches.push(best_face_match(label, &faces, &ref_emb));
    }

    let min_sim = args
        .min_similarity
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(-1.0, 1.0));

    Ok(format_rank_report(
        &recognizer_label(ctx),
        threshold,
        min_sim,
        &stats.format_tag(cache.is_some()),
        &ref_descs,
        &ref_labels,
        matches,
        truncated_from,
    ))
}

fn execute_cluster(args: &FaceArgs, ctx: &ToolContext) -> Result<String> {
    let (targets, base_dir, truncated_from) = collect_scan_targets(args, ctx)?;
    let label_root = base_dir.as_deref().unwrap_or(ctx.root.as_path());

    let detect_opts =
        DetectOptions::from_settings(&ctx.config.face, args.min_confidence, args.nms_iou);
    let threshold = effective_threshold(args, ctx);
    let face_selector = FaceSelector::parse(&args.face, /*default_all*/ true)?;

    let use_cache = args.use_cache.unwrap_or(ctx.config.face.cache_enabled);
    let cache = if use_cache {
        open_optional_cache(&ctx.config.face)
    } else {
        None
    };
    let mut stats = CacheStats::default();

    let mut items: Vec<ClusterFaceItem> = Vec::new();
    let mut no_face_labels: Vec<String> = Vec::new();

    for path in &targets {
        let label = display_path(path, Some(label_root));
        let (faces, hit) =
            detect_and_embed_file(path, &ctx.config.face, detect_opts, cache.as_ref())?;
        stats.record(hit);
        if faces.is_empty() {
            no_face_labels.push(label);
            continue;
        }
        let detections: Vec<FaceDetection> = faces.iter().map(|f| f.detection.clone()).collect();
        let chosen = match face_selector.resolve(&detections) {
            Ok(ids) => ids,
            Err(_) => continue,
        };
        let total_in_img = faces.len();
        for idx in chosen {
            let f: &EmbeddedFace = &faces[idx];
            items.push(ClusterFaceItem {
                label: label.clone(),
                face_index: idx,
                face_count_in_image: total_in_img,
                score: f.detection.score,
                embedding: f.embedding.clone(),
            });
        }
    }

    Ok(format_cluster_report(
        &recognizer_label(ctx),
        threshold,
        &stats.format_tag(cache.is_some()),
        &items,
        &no_face_labels,
        targets.len(),
        truncated_from,
    ))
}

// ── Tool trait impls ─────────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "face";
    const DESCRIPTION: &'static str = "Local CPU ONNX face detection (SCRFD), smart portrait cropping, redaction, and ArcFace identity matching (`compare`, `rank`, `cluster`) with SQLite embedding caching. Runs offline on CPU with zero GPU/VRAM usage; cropped, blurred, and annotated outputs render inline in the TUI.";
    const SUBACTIONS: &'static [&'static str] =
        &["detect", "crop", "blur", "compare", "rank", "cluster"];
    const DEFAULT_ACTION: Option<&'static str> = Some("detect");
    const PARAM_HINT: &'static str =
        "<detect|crop|blur|compare|rank|cluster> [image] [key=value ...]";
    const SHORT_SUMMARY: &'static str = "Detect faces (bboxes + 5 landmarks), smart-crop, blur/pixelate, or match/rank/cluster identities via local ONNX.";
    type Args = FaceArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["action", "image"]
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let needs_recognizer = matches!(
            args.action,
            FaceAction::Compare | FaceAction::Rank | FaceAction::Cluster
        );

        // Validate input early before triggering first-run model downloads.
        let single_input = if !needs_recognizer {
            Some(resolve_local_image(&args.image, ctx, EmptyFallback::LatestAttachment)?.path)
        } else {
            None
        };

        ensure_detector_model(&ctx.config.face).await?;
        if needs_recognizer {
            ensure_recognizer_model(&ctx.config.face).await?;
        }

        let ctx_owned = ctx.clone();
        tokio::task::spawn_blocking(move || match args.action {
            FaceAction::Detect | FaceAction::Crop | FaceAction::Blur => {
                let input_path = single_input
                    .ok_or_else(|| anyhow::anyhow!("Missing resolved input image path"))?;
                let img = open_image(&input_path)?;
                let opts = DetectOptions::from_settings(
                    &ctx_owned.config.face,
                    args.min_confidence,
                    args.nms_iou,
                );
                let faces = detect_faces(&img, &ctx_owned.config.face, opts)?;
                execute_with_detections(&args, &input_path, &img, &faces, &ctx_owned)
            }
            FaceAction::Compare => execute_compare(&args, &ctx_owned),
            FaceAction::Rank => execute_rank(&args, &ctx_owned),
            FaceAction::Cluster => execute_cluster(&args, &ctx_owned),
        })
        .await
        .map_err(|e| anyhow::anyhow!("Face tool worker task panicked: {e}"))?
    }
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::config::{Config, FaceSettings};
    use crate::tools::{SessionToolState, ToolContext};
    use align::{ARCFACE_REF_112, align_arcface_112, estimate_similarity_2d, eye_roll_radians};
    use detector::{RawOutputTensor, bbox_iou, decode_scrfd_outputs, nms, preprocess_scrfd};
    use image::{ImageBuffer, Rgba};

    fn make_png(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let p = dir.join(name);
        ImageBuffer::from_fn(w, h, |x, y| {
            Rgba([(x % 256) as u8, (y % 256) as u8, 120, 255])
        })
        .save(&p)
        .unwrap();
        p
    }

    fn ctx_for(dir: &Path) -> ToolContext {
        ToolContext {
            root: dunce::canonicalize(dir).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: Config::default(),
            attachments: None,
            bg_tasks: None,
        }
    }

    fn sample_face() -> FaceDetection {
        FaceDetection {
            bbox: [100.0, 80.0, 200.0, 200.0],
            score: 0.94,
            landmarks: Some([
                [130.0, 120.0],
                [170.0, 120.0],
                [150.0, 145.0],
                [134.0, 172.0],
                [166.0, 172.0],
            ]),
        }
    }

    fn default_args(action: FaceAction) -> FaceArgs {
        FaceArgs {
            action,
            image: String::new(),
            reference_images: Vec::new(),
            compare_image: String::new(),
            images: Vec::new(),
            dir: String::new(),
            recursive: false,
            output: String::new(),
            in_place: false,
            min_confidence: None,
            nms_iou: None,
            similarity_threshold: None,
            min_similarity: None,
            limit: None,
            use_cache: None,
            annotate: false,
            face: String::new(),
            padding: None,
            headroom: None,
            aspect_ratio: String::new(),
            width: None,
            height: None,
            align: false,
            blur_mode: String::new(),
            strength: None,
            quality: None,
        }
    }

    #[test]
    fn preprocess_scrfd_top_left_pads_and_normalizes_rgb() {
        // 200x100 landscape -> resized to 640x320 at top-left; bottom half zero-padded.
        let img =
            DynamicImage::ImageRgb8(ImageBuffer::from_pixel(200, 100, image::Rgb([255, 127, 0])));
        let prep = preprocess_scrfd(&img, 640);
        assert_eq!(prep.input_size, 640);
        assert!((prep.scale_x - 3.2).abs() < 1e-4);
        assert!((prep.scale_y - 3.2).abs() < 1e-4);
        assert_eq!(prep.nchw.len(), 3 * 640 * 640);

        let plane = 640 * 640;
        // Top-left pixel (0, 0): R=255, G=127, B=0
        assert!((prep.nchw[0] - (255.0 - 127.5) / 128.0).abs() < 1e-4);
        assert!((prep.nchw[plane] - (127.0 - 127.5) / 128.0).abs() < 1e-4);
        assert!((prep.nchw[2 * plane] - (0.0 - 127.5) / 128.0).abs() < 1e-4);
        // Bottom padded pixel (0, 500): R=G=B=0 -> -127.5 / 128.0
        let pad_idx = 500 * 640;
        assert!((prep.nchw[pad_idx] - (-127.5 / 128.0)).abs() < 1e-5);
    }

    #[test]
    fn scrfd_decode_and_nms_recovers_exact_bbox_and_landmarks() {
        // Synthetic stride-32 output on input_size=640 (grid 20x20, 2 anchors -> 800 rows)
        // for a 1280x1280 original image (scale_x = scale_y = 0.5).
        let rows = 20 * 20 * 2;
        let mut scores = vec![0.0_f32; rows];
        let mut bboxes = vec![0.0_f32; rows * 4];
        let mut kps = vec![0.0_f32; rows * 10];

        // Cell (cx_idx=5, cy_idx=4) -> anchor center (160, 128) in 640-space.
        // Anchor 0 -> index = (4 * 20 + 5) * 2 = 170.
        let idx0 = (4 * 20 + 5) * 2;
        scores[idx0] = 0.92;
        // Distances in stride units (stride=32): left=1, top=1, right=2, bottom=2
        // -> det box [128, 96, 224, 192] -> orig box [256, 192, 448, 384]
        bboxes[idx0 * 4..idx0 * 4 + 4].copy_from_slice(&[1.0, 1.0, 2.0, 2.0]);
        kps[idx0 * 10..idx0 * 10 + 10]
            .copy_from_slice(&[-0.5, -0.25, 0.5, -0.25, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]);

        // Duplicate lower-score overlapping anchor at same cell (anchor 1) -> must be suppressed by NMS.
        let idx1 = idx0 + 1;
        scores[idx1] = 0.70;
        bboxes[idx1 * 4..idx1 * 4 + 4].copy_from_slice(&[1.0, 1.0, 2.0, 2.0]);

        let tensors = vec![
            RawOutputTensor {
                dims: vec![rows, 1],
                data: scores,
            },
            RawOutputTensor {
                dims: vec![rows, 4],
                data: bboxes,
            },
            RawOutputTensor {
                dims: vec![rows, 10],
                data: kps,
            },
        ];

        let dets = decode_scrfd_outputs(&tensors, 640, 0.5, 0.5, 1280, 1280, 0.5, 0.4).unwrap();
        assert_eq!(dets.len(), 1);
        let f = &dets[0];
        assert!((f.score - 0.92).abs() < 1e-5);
        assert!((f.bbox[0] - 256.0).abs() < 1e-3);
        assert!((f.bbox[1] - 192.0).abs() < 1e-3);
        assert!((f.bbox[2] - 448.0).abs() < 1e-3);
        assert!((f.bbox[3] - 384.0).abs() < 1e-3);
        let lms = f.landmarks.unwrap();
        // nose at offset (0, 0) -> anchor center (160, 128) / 0.5 = (320, 256)
        assert!((lms[2][0] - 320.0).abs() < 1e-3);
        assert!((lms[2][1] - 256.0).abs() < 1e-3);
    }

    #[test]
    fn nms_keeps_disjoint_and_suppresses_overlapping() {
        let a = FaceDetection {
            bbox: [0.0, 0.0, 100.0, 100.0],
            score: 0.9,
            landmarks: None,
        };
        let b = FaceDetection {
            bbox: [5.0, 5.0, 105.0, 105.0],
            score: 0.8,
            landmarks: None,
        };
        let c = FaceDetection {
            bbox: [200.0, 200.0, 300.0, 300.0],
            score: 0.7,
            landmarks: None,
        };
        assert!(bbox_iou(a.bbox, b.bbox) > 0.7);
        assert_eq!(bbox_iou(a.bbox, c.bbox), 0.0);

        let kept = nms(vec![b, c, a], 0.4);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.9).abs() < 1e-5);
        assert!((kept[1].score - 0.7).abs() < 1e-5);
    }

    #[test]
    fn umeyama_similarity_recovers_exact_scale_rotation_translation() {
        // Transform ARCFACE_REF_112 by scale=2.0, rotation=30 deg, translation=(50, 30).
        let theta = 30.0_f32.to_radians();
        let scale = 2.0_f32;
        let cos = theta.cos() * scale;
        let sin = theta.sin() * scale;
        let mut src = [[0.0_f32; 2]; 5];
        for (i, p) in ARCFACE_REF_112.iter().enumerate() {
            src[i] = [
                cos * p[0] - sin * p[1] + 50.0,
                sin * p[0] + cos * p[1] + 30.0,
            ];
        }

        let sim = estimate_similarity_2d(&src, &ARCFACE_REF_112).unwrap();
        for (s, expected) in src.iter().zip(ARCFACE_REF_112.iter()) {
            let mapped = sim.apply(s[0], s[1]);
            assert!((mapped[0] - expected[0]).abs() < 1e-3);
            assert!((mapped[1] - expected[1]).abs() < 1e-3);
        }

        // Verify align_arcface_112 produces exact 112x112 output.
        let canvas = ImageBuffer::from_pixel(400, 400, Rgba([100, 150, 200, 255]));
        let aligned = align_arcface_112(&canvas, &src).unwrap();
        assert_eq!(aligned.dimensions(), (112, 112));
        assert_eq!(aligned.get_pixel(56, 56), &Rgba([100, 150, 200, 255]));
    }

    #[test]
    fn eye_roll_radians_measures_tilt() {
        let mut lms = sample_face().landmarks.unwrap();
        assert!(eye_roll_radians(&lms).abs() < 1e-5);
        // Right eye lower by 40px over 40px horizontal -> +45 deg.
        lms[1][1] = lms[0][1] + (lms[1][0] - lms[0][0]);
        assert!((eye_roll_radians(&lms).to_degrees() - 45.0).abs() < 1e-3);
    }

    #[test]
    fn detect_crop_blur_and_annotate_actions_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "portrait.png", 400, 400);
        let img = open_image(&src).unwrap();

        let reg = std::sync::Arc::new(crate::attachments::SessionImageRegistry::new().unwrap());
        reg.import_file(&src).unwrap(); // #1

        let mut ctx = ctx_for(dir.path());
        ctx.config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        ctx.attachments = Some(std::sync::Arc::clone(&reg));

        let faces = vec![sample_face()];

        // 1. Detect + annotate
        let mut detect_args = default_args(FaceAction::Detect);
        detect_args.annotate = true;
        let out_detect = execute_with_detections(&detect_args, &src, &img, &faces, &ctx).unwrap();
        assert!(out_detect.contains("Detected 1 face(s)"), "{out_detect}");
        assert!(out_detect.contains("score=0.940"), "{out_detect}");
        assert!(out_detect.contains("image:"), "{out_detect}");
        assert!(out_detect.contains("[i#2]"), "{out_detect}");

        // 2. Smart crop with aspect_ratio + resize + align
        let mut crop_args = default_args(FaceAction::Crop);
        crop_args.aspect_ratio = "3:4".into();
        crop_args.width = Some(150);
        crop_args.height = Some(200);
        crop_args.align = true;
        crop_args.output = "cropped.png".into();
        let out_crop = execute_with_detections(&crop_args, &src, &img, &faces, &ctx).unwrap();
        assert!(out_crop.contains("-> 150x200"), "{out_crop}");
        assert!(out_crop.contains("aligned"), "{out_crop}");
        assert_eq!(
            image::image_dimensions(dir.path().join("cropped.png")).unwrap(),
            (150, 200)
        );

        // 3. Blur (pixelate)
        let mut blur_args = default_args(FaceAction::Blur);
        blur_args.blur_mode = "pixelate".into();
        blur_args.strength = Some(10.0);
        blur_args.output = "redacted.png".into();
        let out_blur = execute_with_detections(&blur_args, &src, &img, &faces, &ctx).unwrap();
        assert!(
            out_blur.contains("Redacted 1 face(s) (pixelate)"),
            "{out_blur}"
        );
        assert_eq!(
            image::image_dimensions(dir.path().join("redacted.png")).unwrap(),
            (400, 400)
        );
    }

    #[test]
    fn missing_model_returns_actionable_error() {
        let img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(64, 64, image::Rgb([0, 0, 0])));
        let settings = FaceSettings {
            model_dir: "/nonexistent/archon-face-test-dir".into(),
            detector_model: "det_10g.onnx".into(),
            ..FaceSettings::default()
        };
        let opts = DetectOptions::from_settings(&settings, None, None);
        let err = detect_faces(&img, &settings, opts).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("det_10g.onnx"), "{msg}");
        assert!(msg.contains("curl -L --fail"), "{msg}");
        assert!(msg.contains("huggingface.co"), "{msg}");
        assert!(msg.contains("[face]"), "{msg}");
    }

    #[tokio::test]
    async fn ensure_detector_model_respects_auto_download_false_and_unknown_models() {
        let dir = tempfile::tempdir().unwrap();

        let disabled = FaceSettings {
            model_dir: dir.path().to_string_lossy().into_owned(),
            detector_model: "det_10g.onnx".into(),
            auto_download: false,
            ..FaceSettings::default()
        };
        let err = ensure_detector_model(&disabled).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("auto_download"), "{msg}");
        assert!(msg.contains("curl -L --fail"), "{msg}");
        assert!(msg.contains("det_10g.onnx"), "{msg}");

        let unknown = FaceSettings {
            model_dir: dir.path().to_string_lossy().into_owned(),
            detector_model: "my_custom_scrfd.onnx".into(),
            auto_download: true,
            ..FaceSettings::default()
        };
        let err2 = ensure_detector_model(&unknown).await.unwrap_err();
        let msg2 = format!("{err2:#}");
        assert!(msg2.contains("my_custom_scrfd.onnx"), "{msg2}");
        assert!(msg2.contains("curl -L --fail"), "{msg2}");
    }

    #[tokio::test]
    async fn download_and_verify_model_handles_fallback_and_sha256_check() {
        use axum::{Router, http::StatusCode, routing::get};
        use tokio::net::TcpListener;

        let payload = b"synthetic-onnx-model-bytes-for-test".to_vec();
        let valid_sha = crate::tools::knowledge::sha256_hex(&payload);
        let payload_clone = payload.clone();

        let app = Router::new()
            .route("/fail", get(|| async { StatusCode::INTERNAL_SERVER_ERROR }))
            .route("/ok", get(move || async move { payload_clone.clone() }));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("nested").join("det_10g.onnx");
        let fail_url = format!("http://{addr}/fail");
        let ok_url = format!("http://{addr}/ok");

        // 1. Primary fails (500), fallback succeeds and matches SHA-256.
        detector::download_and_verify_model(
            &[fail_url.as_str(), ok_url.as_str()],
            &valid_sha,
            &dest,
            detector::MAX_MODEL_DOWNLOAD_BYTES,
        )
        .await
        .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), payload);

        // 2. Wrong SHA-256 is rejected and does not create the destination file.
        let bad_dest = dir.path().join("bad.onnx");
        let err = detector::download_and_verify_model(
            &[ok_url.as_str()],
            "0000000000000000000000000000000000000000000000000000000000000000",
            &bad_dest,
            detector::MAX_MODEL_DOWNLOAD_BYTES,
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("SHA-256 mismatch"), "{err:#}");
        assert!(!bad_dest.exists());

        server.abort();
    }

    #[test]
    fn face_selector_parses_variants() {
        assert_eq!(
            FaceSelector::parse("", false).unwrap(),
            FaceSelector::Largest
        );
        assert_eq!(FaceSelector::parse("", true).unwrap(), FaceSelector::All);
        assert_eq!(
            FaceSelector::parse("all", false).unwrap(),
            FaceSelector::All
        );
        assert_eq!(
            FaceSelector::parse("0, 2, 0", false).unwrap(),
            FaceSelector::Indices(vec![0, 2])
        );
        assert!(FaceSelector::parse("bogus", false).is_err());
    }

    #[test]
    fn multi_face_crop_all_writes_indexed_outputs_and_rejects_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "group.png", 500, 300);
        let img = open_image(&src).unwrap();
        let ctx = ctx_for(dir.path());

        let face0 = sample_face();
        let face1 = FaceDetection {
            bbox: [300.0, 90.0, 380.0, 180.0],
            score: 0.88,
            landmarks: None,
        };
        let faces = vec![face0, face1];

        let mut args = default_args(FaceAction::Crop);
        args.face = "all".into();
        args.output = "crops/person.png".into();
        let out = execute_with_detections(&args, &src, &img, &faces, &ctx).unwrap();
        assert!(out.contains("Cropped face [0]"), "{out}");
        assert!(out.contains("Cropped face [1]"), "{out}");
        assert!(dir.path().join("crops/person_0.png").is_file());
        assert!(dir.path().join("crops/person_1.png").is_file());

        // in_place with multiple outputs must fail cleanly.
        let mut bad = default_args(FaceAction::Crop);
        bad.face = "all".into();
        bad.in_place = true;
        assert!(execute_with_detections(&bad, &src, &img, &faces, &ctx).is_err());

        // Out-of-range index must fail cleanly.
        let mut oob = default_args(FaceAction::Crop);
        oob.face = "5".into();
        assert!(execute_with_detections(&oob, &src, &img, &faces, &ctx).is_err());
    }

    #[test]
    fn gaussian_blur_modifies_face_region_and_preserves_outside() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("checker.png");
        // High-contrast checkerboard so Gaussian blur noticeably alters pixels inside bbox.
        ImageBuffer::from_fn(200, 200, |x, y| {
            let v = if ((x / 4) + (y / 4)).is_multiple_of(2) {
                240u8
            } else {
                20u8
            };
            Rgba([v, v, v, 255])
        })
        .save(&p)
        .unwrap();

        let img = open_image(&p).unwrap();
        let ctx = ctx_for(dir.path());
        let faces = vec![FaceDetection {
            bbox: [60.0, 60.0, 140.0, 140.0],
            score: 0.99,
            landmarks: None,
        }];

        let mut args = default_args(FaceAction::Blur);
        args.blur_mode = "gaussian".into();
        args.strength = Some(8.0);
        args.output = "blurred.png".into();
        let out = execute_with_detections(&args, &p, &img, &faces, &ctx).unwrap();
        assert!(out.contains("Redacted 1 face(s) (gaussian)"), "{out}");

        let before = img.to_rgba8();
        let after = image::open(dir.path().join("blurred.png"))
            .unwrap()
            .to_rgba8();
        // Outside corner pixel untouched.
        assert_eq!(before.get_pixel(5, 5), after.get_pixel(5, 5));
        // Center of face region smoothed toward mid-gray (~130).
        let center_v = after.get_pixel(100, 100)[0];
        assert!(
            (80..=180).contains(&center_v),
            "expected blurred center pixel near mid-gray, got {center_v}"
        );
    }

    #[test]
    fn face_settings_defaults_and_clamping() {
        let defaults = FaceSettings::default();
        assert!(defaults.resolved_detector_path().ends_with("det_10g.onnx"));
        assert!(
            defaults
                .resolved_recognizer_path()
                .ends_with("w600k_r50.onnx")
        );
        assert!(defaults.resolved_cache_db_path().ends_with("embeddings.db"));
        assert_eq!(defaults.effective_input_size(), 640);
        assert!((defaults.effective_similarity_threshold() - 0.40).abs() < 1e-6);
        assert!(defaults.cache_enabled);
        assert_eq!(defaults.effective_threads(), 4);

        let custom: FaceSettings = toml::from_str(
            r#"
            model_dir = "/tmp/my-models"
            detector_model = "det_2.5g.onnx"
            recognizer_model = "w600k_mbf.onnx"
            min_confidence = 0.65
            nms_iou = 0.35
            similarity_threshold = 0.48
            cache_enabled = false
            cache_db_path = "/tmp/custom_cache.db"
            input_size = 500
            threads = 2
            "#,
        )
        .unwrap();
        assert_eq!(
            custom.resolved_detector_path(),
            PathBuf::from("/tmp/my-models/det_2.5g.onnx")
        );
        assert_eq!(
            custom.resolved_recognizer_path(),
            PathBuf::from("/tmp/my-models/w600k_mbf.onnx")
        );
        assert_eq!(
            custom.resolved_cache_db_path(),
            PathBuf::from("/tmp/custom_cache.db")
        );
        assert!((custom.effective_min_confidence() - 0.65).abs() < 1e-6);
        assert!((custom.effective_nms_iou() - 0.35).abs() < 1e-6);
        assert!((custom.effective_similarity_threshold() - 0.48).abs() < 1e-6);
        assert!(!custom.cache_enabled);
        // 500 snaps to nearest multiple of 32 -> 512.
        assert_eq!(custom.effective_input_size(), 512);
        assert_eq!(custom.effective_threads(), 2);
    }

    #[test]
    fn face_tool_registered_with_valid_schema() {
        assert!(crate::tools::ALL_TOOL_NAMES.contains(&Tool::NAME));
        assert_eq!(
            crate::tools::tool_subactions(Tool::NAME),
            &["detect", "crop", "blur", "compare", "rank", "cluster"]
        );
        let schema = crate::tools::tool_schema_by_name(Tool::NAME).unwrap();
        assert_eq!(schema["function"]["name"], "face");
        assert!(crate::tools::is_tool_enabled(
            Tool::NAME,
            &Config::default()
        ));
        assert!(!crate::tools::is_core_tool(Tool::NAME, &Config::default()));
    }

    #[test]
    fn arcface_preprocess_and_vector_math() {
        let img = ImageBuffer::from_pixel(112, 112, Rgba([255, 127, 0, 255]));
        let nchw = embedder::preprocess_arcface(&img);
        let plane = 112 * 112;
        assert_eq!(nchw.len(), 3 * plane);
        assert!((nchw[0] - 1.0).abs() < 1e-5);
        assert!((nchw[plane] - (127.0 - 127.5) / 127.5).abs() < 1e-5);
        assert!((nchw[2 * plane] - (-1.0)).abs() < 1e-5);

        let mut v = vec![3.0_f32, 4.0];
        embedder::l2_normalize(&mut v).unwrap();
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);
        assert!((embedder::cosine_similarity(&v, &v) - 1.0).abs() < 1e-5);
        assert!(embedder::cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-5);

        let c = embedder::centroid_embedding(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap();
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        assert!((c[0] - inv_sqrt2).abs() < 1e-5);
        assert!((c[1] - inv_sqrt2).abs() < 1e-5);

        assert!(embedder::l2_normalize(&mut [0.0, 0.0]).is_err());
        assert!(embedder::centroid_embedding(&[]).is_err());
        assert!(embedder::centroid_embedding(&[&[1.0, 0.0], &[1.0]]).is_err());
    }

    #[test]
    fn sqlite_embedding_cache_roundtrips_and_invalidates_on_key_change() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("embeddings.db");
        let cache = EmbeddingCache::open(&db_path).unwrap();

        let key1 = cache::CacheKey {
            file_sha256: "deadbeef".into(),
            detector_key: "det_10g.onnx:16923827".into(),
            recognizer_key: "w600k_r50.onnx:174383860".into(),
            input_size: 640,
            min_conf_bps: 5000,
            nms_iou_bps: 4000,
        };
        assert!(cache.lookup(&key1).unwrap().is_none());

        let stored = vec![EmbeddedFace {
            detection: sample_face(),
            embedding: vec![0.6, 0.8, 0.0, -0.125],
        }];
        cache.store(&key1, &stored).unwrap();
        let loaded = cache.lookup(&key1).unwrap().unwrap();
        assert_eq!(loaded, stored);

        // Zero-face entry caches cleanly as `Some(vec![])`.
        let mut key_empty = key1.clone();
        key_empty.file_sha256 = "0000empty".into();
        cache.store(&key_empty, &[]).unwrap();
        assert_eq!(cache.lookup(&key_empty).unwrap(), Some(Vec::new()));

        // Changing recognizer model key or detection threshold misses cleanly.
        let mut key_other_model = key1.clone();
        key_other_model.recognizer_key = "w600k_mbf.onnx:13616099".into();
        assert!(cache.lookup(&key_other_model).unwrap().is_none());

        let mut key_other_conf = key1.clone();
        key_other_conf.min_conf_bps = 7000;
        assert!(cache.lookup(&key_other_conf).unwrap().is_none());
    }

    #[tokio::test]
    async fn ensure_recognizer_model_respects_auto_download_false_and_unknown_models() {
        let dir = tempfile::tempdir().unwrap();

        let disabled = FaceSettings {
            model_dir: dir.path().to_string_lossy().into_owned(),
            recognizer_model: "w600k_r50.onnx".into(),
            auto_download: false,
            ..FaceSettings::default()
        };
        let err = ensure_recognizer_model(&disabled).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("auto_download"), "{msg}");
        assert!(msg.contains("curl -L --fail"), "{msg}");
        assert!(msg.contains("w600k_r50.onnx"), "{msg}");

        let unknown = FaceSettings {
            model_dir: dir.path().to_string_lossy().into_owned(),
            recognizer_model: "custom_arcface.onnx".into(),
            auto_download: true,
            ..FaceSettings::default()
        };
        let err2 = ensure_recognizer_model(&unknown).await.unwrap_err();
        let msg2 = format!("{err2:#}");
        assert!(msg2.contains("custom_arcface.onnx"), "{msg2}");
        assert!(msg2.contains("curl -L --fail"), "{msg2}");
    }

    #[test]
    fn compare_and_rank_reports_sort_filter_and_pick_best_face() {
        let ref_emb = vec![1.0_f32, 0.0, 0.0];
        let mut group_faces = vec![
            EmbeddedFace {
                detection: sample_face(),
                embedding: vec![0.0, 1.0, 0.0], // unrelated face[0]
            },
            EmbeddedFace {
                detection: sample_face(),
                embedding: vec![0.9, 0.43589, 0.0], // matching face[1]
            },
        ];
        embedder::l2_normalize(&mut group_faces[1].embedding).unwrap();

        let m_group = best_face_match("group.png".into(), &group_faces, &ref_emb);
        assert_eq!(m_group.best_match.unwrap().0, 1);
        assert!(m_group.best_match.unwrap().1 > 0.89);

        let m_other = best_face_match(
            "other.png".into(),
            &[EmbeddedFace {
                detection: sample_face(),
                embedding: vec![0.0, 1.0, 0.0],
            }],
            &ref_emb,
        );
        let m_none = best_face_match("empty.png".into(), &[], &ref_emb);

        let cmp = format_compare_report(
            "w600k_r50.onnx",
            0.40,
            "cache: 3 hit / 0 miss",
            &["ref.png (face[0], det=0.95)".into()],
            &[m_group.clone(), m_other.clone(), m_none.clone()],
        );
        assert!(cmp.contains("[MATCH]"), "{cmp}");
        assert!(cmp.contains("group.png (face[1]/2"), "{cmp}");
        assert!(cmp.contains("[DIFFERENT]"), "{cmp}");
        assert!(cmp.contains("[NO FACE]"), "{cmp}");
        assert!(cmp.contains("1 match, 1 different, 1 no-face"), "{cmp}");

        let mut ref_labels = HashSet::new();
        ref_labels.insert("group.png".into());
        let ranked = format_rank_report(
            "w600k_r50.onnx",
            0.40,
            Some(0.30),
            "cache: 3 hit / 0 miss",
            &["ref.png (face[0], det=0.95)".into()],
            &ref_labels,
            vec![m_other, m_none, m_group],
            None,
        );
        assert!(ranked.contains("[REF]"), "{ranked}");
        assert!(
            ranked.contains("1 hidden by min_similarity filter"),
            "{ranked}"
        );
    }

    #[test]
    fn upgma_clustering_groups_identities_and_avoids_single_link_chaining() {
        let make_item = |name: &str, mut v: Vec<f32>| {
            embedder::l2_normalize(&mut v).unwrap();
            ClusterFaceItem {
                label: name.into(),
                face_index: 0,
                face_count_in_image: 1,
                score: 0.95,
                embedding: v,
            }
        };

        // 3 faces of Alice (near [1, 0, 0]), 2 faces of Bob (near [0, 1, 0]), 1 singleton Charlie ([0, 0, 1]).
        let items = vec![
            make_item("alice_1.png", vec![1.0, 0.05, 0.0]),
            make_item("bob_1.png", vec![0.0, 1.0, 0.05]),
            make_item("alice_2.png", vec![0.98, 0.12, 0.0]),
            make_item("charlie.png", vec![0.0, 0.0, 1.0]),
            make_item("bob_2.png", vec![0.08, 0.99, 0.0]),
            make_item("alice_3.png", vec![0.99, -0.05, 0.0]),
        ];

        let clusters = cluster_face_embeddings(&items, 0.50);
        assert_eq!(clusters.len(), 3);
        assert_eq!(clusters[0].members.len(), 3); // Alice (largest)
        assert_eq!(clusters[1].members.len(), 2); // Bob
        assert_eq!(clusters[2].members.len(), 1); // Charlie singleton

        let report = format_cluster_report(
            "w600k_r50.onnx",
            0.50,
            "cache: 6 hit / 0 miss",
            &items,
            &["landscape.png".into()],
            7,
            None,
        );
        assert!(
            report.contains("2 multi-face cluster(s), 1 singleton(s), 1 no-face image(s)"),
            "{report}"
        );
        assert!(report.contains("Cluster 1 (3 faces"), "{report}");
        assert!(report.contains("Singletons (1):"), "{report}");
        assert!(report.contains("charlie.png"), "{report}");
        assert!(report.contains("landscape.png"), "{report}");

        // Anti-chaining check: A=[1,0], bridge B=[cos45,sin45] (~0.707 to both), C=[0,1] (0.0 to A).
        // With threshold=0.65: A+B merge first (sim 0.707 >= 0.65), then avg_sim({A,B}, C) = (0.0 + 0.707)/2 = 0.354 < 0.65 -> C stays separate!
        let chain_items = vec![
            make_item("a.png", vec![1.0, 0.0]),
            make_item("b.png", vec![1.0, 1.0]),
            make_item("c.png", vec![0.0, 1.0]),
        ];
        let chain_clusters = cluster_face_embeddings(&chain_items, 0.65);
        assert_eq!(chain_clusters.len(), 2);
    }

    #[test]
    fn collect_directory_images_handles_recursion_hidden_and_limit() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        let hidden_dir = dir.path().join(".hidden");
        fs::create_dir_all(&sub).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();

        make_png(dir.path(), "a.png", 8, 8);
        make_png(dir.path(), "b.png", 8, 8);
        make_png(dir.path(), ".secret.png", 8, 8);
        fs::write(dir.path().join("notes.txt"), "not an image").unwrap();
        make_png(&sub, "c.png", 8, 8);
        make_png(&hidden_dir, "d.png", 8, 8);

        let (flat, flat_total) = collect_directory_images(dir.path(), false, false, 100).unwrap();
        assert_eq!(flat_total, 2);
        assert_eq!(flat.len(), 2);

        let (rec, rec_total) = collect_directory_images(dir.path(), true, false, 100).unwrap();
        assert_eq!(rec_total, 3);
        assert_eq!(rec.len(), 3);

        let (capped, cap_total) = collect_directory_images(dir.path(), true, false, 2).unwrap();
        assert_eq!(cap_total, 3);
        assert_eq!(capped.len(), 2);
    }
}
