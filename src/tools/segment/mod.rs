//! `segment` — local CPU ONNX prompted image segmentation (SAM 2.1 Hiera)
//! with optional VLM visual grounding (`target="..."`).
//!
//! Supports four actions:
//! - `mask` — full-resolution grayscale mask PNG (optional dilate/erode,
//!   feather, invert) ready for `image_ops` or ComfyUI inpainting
//! - `cutout` — apply the mask as alpha (optional tight crop, padding, solid
//!   background fill)
//! - `blur` — Gaussian blur or pixelation restricted to the masked pixels
//! - `preview` — translucent cyan tint + contour + prompt box/points overlay
//!   rendered inline in the TUI for visual verification and point refinement
//!
//! Prompts may be supplied geometrically (`box`, `points`, `negative_points` in
//! pixel or `norm1000` coordinates — zero API calls, ~20 ms on cached
//! embeddings) and/or via natural-language `target="..."` (one-shot structured
//! grounding via the configured vision model, followed by padded-crop SAM 2.1
//! masking).

pub(crate) mod ground;
pub(crate) mod ops;
pub(crate) mod sam;

use super::{
    AsyncTool, ToolContext, ToolMeta,
    comfyui::canonical_if_under_image_dirs,
    image_gen,
    image_ref::{EmptyFallback, resolve_local_image},
};
use anyhow::{Context, Result, bail};
use ground::{GroundingResult, ground_target};
use image::{
    DynamicImage, GenericImageView, GrayImage, ImageFormat, Rgba, codecs::jpeg::JpegEncoder,
};
use ops::{
    SegmentBlurMode, apply_cutout, apply_masked_blur, compute_mask_stats, parse_background_color,
    refine_mask, render_preview,
};
use sam::{
    DEFAULT_CROP_PAD, PromptBox, PromptPoint, SamOptions, SamPrompt, SamResult, ensure_sam_model,
    image_fingerprint, segment_image,
};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub struct Tool;

// ── Actions & Args ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum SegmentAction {
    /// Output a full-resolution grayscale mask PNG (`255` = object, `0` = background).
    Mask,
    /// Cut out the segmented object as RGBA (optional `tight_crop`, `padding`, `background`).
    Cutout,
    /// Blur or pixelate only the pixels inside the mask.
    Blur,
    /// Render a translucent mask tint, contour, and prompt box/points overlay for verification.
    Preview,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordSpace {
    Pixel,
    Norm1000,
}

impl CoordSpace {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "pixel" | "pixels" | "px" => Ok(Self::Pixel),
            "norm1000" | "normalized" | "norm" | "1000" => Ok(Self::Norm1000),
            other => bail!("Invalid `coords` '{other}'; expected `pixel` or `norm1000`."),
        }
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SegmentArgs {
    /// Operation to perform: `mask` (default), `cutout`, `blur`, or `preview`.
    #[serde(default = "default_action")]
    action: SegmentAction,
    /// Input image: a local path (workspace, image output dir, `read_roots`, or
    /// temp dir) or image selector (`"attachment"`, `"attachment:N"`,
    /// `"last_generated"`, `"i#N"`). Defaults to the most recent attachment or
    /// generated image when omitted.
    #[serde(default)]
    image: String,

    // ── Prompts ─────────────────────────────────────────────────────────────
    /// Natural-language description of what to segment (e.g. `"the necklace"`,
    /// `"white ribbed top"`, `"her left earring"`). Uses the configured vision
    /// model (`app.vision_model`) for one-shot grounding to produce a box +
    /// points, then runs SAM 2.1 locally on CPU. May be combined with explicit
    /// `box`, `points`, or `negative_points` for refinement.
    #[serde(default)]
    target: Option<String>,
    /// Optional vision model override when `target` is set (overrides
    /// `app.vision_model` and active session model).
    #[serde(default)]
    model: Option<String>,
    /// Explicit prompt bounding box `[x1, y1, x2, y2]` in `coords` space
    /// (`pixel` by default, or `0..1000` when `coords="norm1000"`).
    #[serde(default, rename = "box", alias = "bbox")]
    bbox: Option<[f32; 4]>,
    /// Positive foreground prompt points `[[x, y], ...]` on the object to
    /// include, in `coords` space.
    #[serde(default)]
    points: Vec<[f32; 2]>,
    /// Negative background prompt points `[[x, y], ...]` on adjacent regions to
    /// exclude (e.g. skin next to a necklace), in `coords` space.
    #[serde(default)]
    negative_points: Vec<[f32; 2]>,
    /// Coordinate system for explicit `box`, `points`, and `negative_points`:
    /// `"pixel"` (default) or `"norm1000"` (`0..1000` grid).
    #[serde(default)]
    coords: String,

    // ── SAM 2.1 controls ────────────────────────────────────────────────────
    /// Choose a specific SAM 2.1 candidate mask (`0`, `1`, or `2`, typically
    /// ranging from tight sub-part to whole object). Defaults to highest
    /// predicted IoU score.
    #[serde(default)]
    mask_index: Option<usize>,
    /// Logit threshold for binary masks (default `0.0`). Ignored when
    /// `soft_alpha: true`.
    #[serde(default)]
    threshold: Option<f32>,
    /// Emit soft sigmoid alpha (`0..255`) instead of a hard binary mask.
    #[serde(default)]
    soft_alpha: bool,
    /// Padding multiplier around small prompt boxes before SAM encoding so
    /// fine targets (e.g. jewelry) get full 1024×1024 resolution (default
    /// `1.75`; set `0` or `full_frame: true` to disable).
    #[serde(default)]
    crop_pad: Option<f32>,
    /// Force full-frame encoding instead of automatic padded-crop zooming.
    #[serde(default)]
    full_frame: bool,

    // ── Mask refinement ─────────────────────────────────────────────────────
    /// Morphological mask expansion (`> 0` dilates in pixels, handy for
    /// inpainting margins) or contraction (`< 0` erodes in pixels).
    #[serde(default)]
    dilate: Option<i32>,
    /// Gaussian feathering sigma in pixels applied to the mask edges.
    #[serde(default)]
    feather: Option<f32>,
    /// Invert the resulting mask (`255 - m`).
    #[serde(default)]
    invert: bool,

    // ── Action-specific controls ────────────────────────────────────────────
    /// Background fill for `cutout`: `"transparent"` (default) or a hex color
    /// like `"#ffffff"`.
    #[serde(default)]
    background: String,
    /// For `cutout`: tightly crop the output image to the mask's bounding box.
    #[serde(default)]
    tight_crop: bool,
    /// Extra pixel margin around the tight crop box when `tight_crop: true`
    /// (default `0`).
    #[serde(default)]
    padding: Option<u32>,
    /// For `blur`: `"gaussian"` (default) or `"pixelate"`.
    #[serde(default)]
    blur_mode: String,
    /// For `blur`: Gaussian sigma (default auto) or pixelation block size in px.
    #[serde(default)]
    strength: Option<f32>,

    // ── Output controls ─────────────────────────────────────────────────────
    /// Output file path — omit unless the user explicitly asks for a specific
    /// path. When omitted (preferred), writes into `~/.cache/archon/images`.
    #[serde(default)]
    output: String,
    /// Overwrite the input image in place (not allowed for `preview`).
    #[serde(default)]
    in_place: bool,
    /// JPEG quality `1..=100` when saving as `.jpg` (default `90`).
    #[serde(default)]
    quality: Option<u32>,
}

fn default_action() -> SegmentAction {
    SegmentAction::Mask
}

// ── Path & encoding helpers ──────────────────────────────────────────────────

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

fn target_format(
    action: SegmentAction,
    output_arg: &str,
    input: &Path,
    has_transparent_cutout: bool,
) -> ImageFormat {
    let out = output_arg.trim();
    if !out.is_empty()
        && let Some(f) = format_from_extension(out)
    {
        return f;
    }
    match action {
        SegmentAction::Mask | SegmentAction::Preview => ImageFormat::Png,
        SegmentAction::Cutout if has_transparent_cutout => ImageFormat::Png,
        SegmentAction::Cutout | SegmentAction::Blur => input
            .extension()
            .and_then(|e| e.to_str())
            .and_then(format_from_extension)
            .unwrap_or(ImageFormat::Png),
    }
}

fn resolve_output_path(
    output_arg: &str,
    in_place: bool,
    prefix: &str,
    input: &Path,
    fmt: ImageFormat,
    ctx: &ToolContext,
) -> Result<PathBuf> {
    if in_place {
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
        let (path, _) = ctx.resolve_writable_path(out, /*overwrite*/ true)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("Cannot create output directory {}", parent.display()))?;
        }
        return Ok(path);
    }

    let out_dir = image_gen::resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("Cannot create image output directory {}", out_dir.display()))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    Ok(out_dir.join(format!("{prefix}_{ts}.{}", fmt_ext(fmt))))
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

fn save_gray(buf: &GrayImage, path: &Path, fmt: ImageFormat, quality: Option<u32>) -> Result<()> {
    match fmt {
        ImageFormat::Jpeg => {
            let q = quality.unwrap_or(90).clamp(1, 100) as u8;
            let file = fs::File::create(path)
                .with_context(|| format!("Cannot create output file: {}", path.display()))?;
            let mut enc = JpegEncoder::new_with_quality(file, q);
            enc.encode_image(buf)
                .with_context(|| "Failed to encode grayscale JPEG")?;
        }
        _ => buf
            .save_with_format(path, fmt)
            .with_context(|| format!("Failed to save mask image as {fmt:?}"))?,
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

fn open_image_with_bytes(path: &Path) -> Result<(Vec<u8>, DynamicImage)> {
    let raw =
        fs::read(path).with_context(|| format!("Cannot read image file '{}'", path.display()))?;
    let img = image::load_from_memory(&raw).with_context(|| {
        format!(
            "Cannot decode image '{}' — is it a valid raster image (png/jpg/webp/bmp/tiff/gif)?",
            path.display()
        )
    })?;
    Ok((raw, img))
}

// ── Prompt conversion & merging ──────────────────────────────────────────────

fn explicit_prompt_from_args(args: &SegmentArgs, img_w: u32, img_h: u32) -> Result<SamPrompt> {
    let space = CoordSpace::parse(&args.coords)?;
    let scale_x = |v: f32| -> Result<f32> {
        if !v.is_finite() {
            bail!("Prompt coordinate is not finite.");
        }
        Ok(match space {
            CoordSpace::Pixel => v,
            CoordSpace::Norm1000 => (v.clamp(0.0, 1000.0) / 1000.0) * img_w as f32,
        })
    };
    let scale_y = |v: f32| -> Result<f32> {
        if !v.is_finite() {
            bail!("Prompt coordinate is not finite.");
        }
        Ok(match space {
            CoordSpace::Pixel => v,
            CoordSpace::Norm1000 => (v.clamp(0.0, 1000.0) / 1000.0) * img_h as f32,
        })
    };

    let bbox = match args.bbox {
        Some([x1, y1, x2, y2]) => {
            let b = PromptBox {
                x1: scale_x(x1)?,
                y1: scale_y(y1)?,
                x2: scale_x(x2)?,
                y2: scale_y(y2)?,
            };
            Some(b.normalized(img_w, img_h)?)
        }
        None => None,
    };

    let mut points = Vec::with_capacity(args.points.len() + args.negative_points.len());
    for [x, y] in &args.points {
        points.push(PromptPoint {
            x: scale_x(*x)?.clamp(0.0, img_w as f32),
            y: scale_y(*y)?.clamp(0.0, img_h as f32),
            positive: true,
        });
    }
    for [x, y] in &args.negative_points {
        points.push(PromptPoint {
            x: scale_x(*x)?.clamp(0.0, img_w as f32),
            y: scale_y(*y)?.clamp(0.0, img_h as f32),
            positive: false,
        });
    }

    Ok(SamPrompt { bbox, points })
}

fn merge_prompts(grounded: Option<&SamPrompt>, explicit: SamPrompt) -> SamPrompt {
    match grounded {
        None => explicit,
        Some(g) => {
            let bbox = explicit.bbox.or(g.bbox);
            let mut points = g.points.clone();
            points.extend(explicit.points);
            SamPrompt { bbox, points }
        }
    }
}

fn has_any_prompt_input(args: &SegmentArgs) -> bool {
    args.target.as_deref().is_some_and(|s| !s.trim().is_empty())
        || args.bbox.is_some()
        || !args.points.is_empty()
        || !args.negative_points.is_empty()
}

// ── Action dispatch (separated from ONNX for unit testing) ───────────────────

#[allow(clippy::too_many_arguments)]
fn execute_with_sam_result(
    args: &SegmentArgs,
    input: &Path,
    img: &DynamicImage,
    prompt: &SamPrompt,
    grounding: Option<&GroundingResult>,
    sam_res: &SamResult,
    model_name: &str,
    ctx: &ToolContext,
) -> Result<String> {
    let (img_w, img_h) = img.dimensions();
    let dilate = args.dilate.unwrap_or(0);
    let feather = args.feather.unwrap_or(0.0);
    let final_mask = refine_mask(&sam_res.mask, dilate, feather, args.invert);
    let stats = compute_mask_stats(&final_mask);

    let (out_path, out_dims, action_detail) = match args.action {
        SegmentAction::Mask => {
            let fmt = target_format(args.action, &args.output, input, false);
            let path =
                resolve_output_path(&args.output, args.in_place, "segment_mask", input, fmt, ctx)?;
            save_gray(&final_mask, &path, fmt, args.quality)?;
            (
                path,
                (final_mask.width(), final_mask.height()),
                "grayscale mask".to_string(),
            )
        }
        SegmentAction::Cutout => {
            let bg = parse_background_color(&args.background)?;
            let padding = args.padding.unwrap_or(0);
            let (cutout, crop_rect) = apply_cutout(img, &final_mask, bg, args.tight_crop, padding)?;
            let fmt = target_format(args.action, &args.output, input, bg.is_none());
            let path = resolve_output_path(
                &args.output,
                args.in_place,
                "segment_cutout",
                input,
                fmt,
                ctx,
            )?;
            save_rgba(&cutout, &path, fmt, args.quality)?;
            let detail = match crop_rect {
                Some([x1, y1, x2, y2]) => format!(
                    "cutout (tight_crop [{x1}, {y1}, {x2}, {y2}], bg={})",
                    if bg.is_some() {
                        args.background.trim()
                    } else {
                        "transparent"
                    }
                ),
                None => format!(
                    "cutout (bg={})",
                    if bg.is_some() {
                        args.background.trim()
                    } else {
                        "transparent"
                    }
                ),
            };
            (path, (cutout.width(), cutout.height()), detail)
        }
        SegmentAction::Blur => {
            let mode = SegmentBlurMode::parse(&args.blur_mode)?;
            let blurred = apply_masked_blur(img, &final_mask, mode, args.strength)?;
            let fmt = target_format(args.action, &args.output, input, false);
            let path =
                resolve_output_path(&args.output, args.in_place, "segment_blur", input, fmt, ctx)?;
            save_rgba(&blurred, &path, fmt, args.quality)?;
            (
                path,
                (blurred.width(), blurred.height()),
                format!("masked {} blur", mode.as_str()),
            )
        }
        SegmentAction::Preview => {
            if args.in_place {
                bail!(
                    "`in_place: true` is not allowed for `segment preview` (would overwrite the source image with an overlay)."
                );
            }
            let preview = render_preview(img, &final_mask, prompt.bbox, &prompt.points)?;
            let fmt = target_format(args.action, &args.output, input, false);
            let path =
                resolve_output_path(&args.output, false, "segment_preview", input, fmt, ctx)?;
            save_rgba(&preview, &path, fmt, args.quality)?;
            (
                path,
                (preview.width(), preview.height()),
                "verification overlay preview".to_string(),
            )
        }
    };

    let reg_id = register_edited(input, &out_path, ctx);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Segmented {} ({img_w}x{img_h}) -> {action_detail} ({}x{})",
        input
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image"),
        out_dims.0,
        out_dims.1
    );

    if let Some(g) = grounding {
        let lbl = g
            .label
            .as_deref()
            .map(|l| format!(", label=\"{l}\""))
            .unwrap_or_default();
        let _ = writeln!(out, "Grounding: {} ({}){lbl}", g.model, g.provider_label);
    }

    // Echo resolved pixel-space prompt geometry so follow-up refinement calls can
    // tweak coordinates directly without re-running VLM grounding.
    let mut prompt_parts: Vec<String> = Vec::new();
    if let Some(b) = prompt.bbox {
        prompt_parts.push(format!(
            "box=[{:.0}, {:.0}, {:.0}, {:.0}]",
            b.x1, b.y1, b.x2, b.y2
        ));
    }
    let pos_pts: Vec<String> = prompt
        .points
        .iter()
        .filter(|p| p.positive)
        .map(|p| format!("[{:.0}, {:.0}]", p.x, p.y))
        .collect();
    if !pos_pts.is_empty() {
        prompt_parts.push(format!("points=[{}]", pos_pts.join(", ")));
    }
    let neg_pts: Vec<String> = prompt
        .points
        .iter()
        .filter(|p| !p.positive)
        .map(|p| format!("[{:.0}, {:.0}]", p.x, p.y))
        .collect();
    if !neg_pts.is_empty() {
        prompt_parts.push(format!("negative_points=[{}]", neg_pts.join(", ")));
    }
    let _ = writeln!(out, "Prompt (px): {}", prompt_parts.join(" "));

    let crop_note = if sam_res.used_crop {
        format!(
            "padded crop ({}, {}, {}x{})",
            sam_res.crop_frame.x,
            sam_res.crop_frame.y,
            sam_res.crop_frame.width,
            sam_res.crop_frame.height
        )
    } else {
        "full frame".to_string()
    };
    let cache_note = if sam_res.embedding_cache_hit {
        "embedding cache hit"
    } else {
        "encoded fresh"
    };
    let _ = writeln!(
        out,
        "SAM 2.1 ({model_name}): mask_index={} (iou=[{:.3}, {:.3}, {:.3}], obj_logit={:.2}, {crop_note}, {cache_note})",
        sam_res.selected_mask_index,
        sam_res.iou_scores[0],
        sam_res.iou_scores[1],
        sam_res.iou_scores[2],
        sam_res.object_score_logit,
    );

    let bbox_str = match stats.tight_bbox {
        Some([x1, y1, x2, y2]) => format!("[{x1}, {y1}, {x2}, {y2}] ({}x{})", x2 - x1, y2 - y1),
        None => "empty".to_string(),
    };
    let _ = writeln!(
        out,
        "Mask: {:.2}% coverage ({}/{} px), tight_bbox={bbox_str}",
        stats.coverage_pct, stats.foreground_pixels, stats.total_pixels
    );

    if let Some(id) = reg_id {
        let _ = writeln!(out, "Handle: i#{id}");
    }
    let _ = write!(out, "image: {}", out_path.display());
    Ok(out)
}

// ── Tool trait impls ─────────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "segment";
    const DESCRIPTION: &'static str = "Prompted image segmentation powered by local CPU ONNX SAM 2.1 Hiera with optional VLM grounding (`target=\"...\"`). Produces full-resolution masks (`mask`), RGBA cutouts (`cutout`), masked blur/pixelation (`blur`), or translucent verification overlays (`preview`). Accepts natural-language `target`, geometric `box`/`points`/`negative_points` (pixel or `norm1000`), or both, with automatic padded-crop zooming for fine targets (e.g. jewelry) and cached image embeddings for fast point refinement.";
    const SUBACTIONS: &'static [&'static str] = &["mask", "cutout", "blur", "preview"];
    const DEFAULT_ACTION: Option<&'static str> = Some("mask");
    const PARAM_HINT: &'static str =
        "<mask|cutout|blur|preview> [image] [target=...|box=[...]|points=[...]]";
    const SHORT_SUMMARY: &'static str = "Prompted segmentation (mask, cutout, masked blur, preview) via local SAM 2.1 ONNX + optional VLM target grounding.";
    type Args = SegmentArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["action", "image"]
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        if !has_any_prompt_input(&args) {
            bail!(
                "Provide at least one prompt: `target=\"...\"` (text description), `box=[x1, y1, x2, y2]`, `points=[[x, y], ...]`, or `negative_points=[[x, y], ...]`."
            );
        }
        if args.action == SegmentAction::Preview && args.in_place {
            bail!("`in_place: true` is not allowed for `segment preview`.");
        }
        if let Some(idx) = args.mask_index
            && idx > 2
        {
            bail!("Invalid `mask_index` ({idx}): expected 0, 1, or 2.");
        }
        // Validate action-specific parameters up front before downloading models or calling VLMs.
        if args.action == SegmentAction::Cutout {
            parse_background_color(&args.background)?;
        }
        if args.action == SegmentAction::Blur {
            SegmentBlurMode::parse(&args.blur_mode)?;
        }
        CoordSpace::parse(&args.coords)?;

        let input_path =
            resolve_local_image(&args.image, ctx, EmptyFallback::LatestAttachmentOrGenerated)?.path;

        // Read and decode input image on blocking pool.
        let path_for_load = input_path.clone();
        let (raw_bytes, img) =
            tokio::task::spawn_blocking(move || open_image_with_bytes(&path_for_load))
                .await
                .map_err(|e| anyhow::anyhow!("Image load task panicked: {e}"))??;
        let (orig_w, orig_h) = img.dimensions();

        // Parse explicit geometric prompts (if any) right away to catch invalid boxes early.
        let explicit_prompt = explicit_prompt_from_args(&args, orig_w, orig_h)?;

        // Optional VLM grounding when `target` is supplied.
        let grounding = if let Some(target) = args
            .target
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(
                ground_target(
                    &raw_bytes,
                    orig_w,
                    orig_h,
                    target,
                    args.model.as_deref(),
                    ctx,
                )
                .await?,
            )
        } else {
            None
        };

        let merged_prompt = merge_prompts(grounding.as_ref().map(|g| &g.prompt), explicit_prompt);

        // Ensure SAM 2.1 ONNX model files exist (auto-downloading if enabled).
        let resolved_model = ensure_sam_model(&ctx.config.segment).await?;
        let threads = ctx.config.segment.effective_threads();
        let model_name = ctx.config.segment.effective_model_name().to_string();

        let sam_opts = SamOptions {
            mask_index: args.mask_index,
            threshold: args.threshold.unwrap_or(0.0),
            soft_alpha: args.soft_alpha,
            crop_pad: args.crop_pad.unwrap_or(DEFAULT_CROP_PAD),
            full_frame: args.full_frame,
        };

        let ctx_owned = ctx.clone();
        tokio::task::spawn_blocking(move || {
            let fp = image_fingerprint(Some(&raw_bytes), &img);
            let sam_res = segment_image(
                &img,
                &fp,
                &merged_prompt,
                &resolved_model,
                threads,
                sam_opts,
            )?;
            execute_with_sam_result(
                &args,
                &input_path,
                &img,
                &merged_prompt,
                grounding.as_ref(),
                &sam_res,
                &model_name,
                &ctx_owned,
            )
        })
        .await
        .map_err(|e| anyhow::anyhow!("Segment worker task panicked: {e}"))?
    }
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::config::{Config, SegmentSettings};
    use image::{ImageBuffer, Luma, Rgba};

    fn make_test_png(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let mut img = ImageBuffer::from_pixel(w, h, Rgba([40u8, 80, 160, 255]));
        // Put a contrasting bright square in the center.
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                img.put_pixel(x, y, Rgba([240, 200, 60, 255]));
            }
        }
        let path = dir.join(name);
        img.save(&path).unwrap();
        path
    }

    fn ctx_for(dir: &Path) -> ToolContext {
        let mut cfg = Config::default();
        cfg.comfyui.output_dir = dir.join("out").display().to_string();
        cfg.segment.model_dir = dir.join("models").display().to_string();
        ToolContext {
            root: dunce::canonicalize(dir).unwrap(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    fn default_args(action: SegmentAction) -> SegmentArgs {
        SegmentArgs {
            action,
            image: String::new(),
            target: None,
            model: None,
            bbox: None,
            points: Vec::new(),
            negative_points: Vec::new(),
            coords: String::new(),
            mask_index: None,
            threshold: None,
            soft_alpha: false,
            crop_pad: None,
            full_frame: false,
            dilate: None,
            feather: None,
            invert: false,
            background: String::new(),
            tight_crop: false,
            padding: None,
            blur_mode: String::new(),
            strength: None,
            output: String::new(),
            in_place: false,
            quality: None,
        }
    }

    fn synthetic_sam_result(w: u32, h: u32) -> SamResult {
        let mut mask = GrayImage::new(w, h);
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        SamResult {
            mask,
            iou_scores: [0.71, 0.94, 0.82],
            selected_mask_index: 1,
            object_score_logit: 4.5,
            crop_frame: sam::CropFrame {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            used_crop: false,
            embedding_cache_hit: false,
        }
    }

    #[test]
    fn sam_preprocess_normalizes_imagenet_rgb_nchw() {
        let img =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(4, 4, image::Rgb([255, 0, 128])));
        let nchw = sam::preprocess_sam2(&img);
        let plane = (sam::SAM_INPUT_SIZE as usize) * (sam::SAM_INPUT_SIZE as usize);
        assert_eq!(nchw.len(), 3 * plane);
        let expected_r = (1.0 - 0.485) / 0.229;
        let expected_g = (0.0 - 0.456) / 0.224;
        let expected_b = (128.0 / 255.0 - 0.406) / 0.225;
        assert!((nchw[0] - expected_r).abs() < 1e-3);
        assert!((nchw[plane] - expected_g).abs() < 1e-3);
        assert!((nchw[2 * plane] - expected_b).abs() < 1e-3);
    }

    #[test]
    fn crop_frame_zooms_for_small_box_and_skips_for_large_box() {
        let small_prompt = SamPrompt {
            bbox: Some(PromptBox {
                x1: 450.0,
                y1: 350.0,
                x2: 550.0,
                y2: 430.0,
            }),
            points: vec![PromptPoint {
                x: 500.0,
                y: 390.0,
                positive: true,
            }],
        };
        let (frame, used_crop) =
            sam::compute_crop_frame(1200, 1600, &small_prompt, SamOptions::default());
        assert!(used_crop);
        assert!(frame.x <= 450 && frame.x + frame.width >= 550);
        assert!(frame.y <= 350 && frame.y + frame.height >= 430);
        assert!(frame.width < 1200 && frame.height < 1600);

        // Large box covering >50% of image should not crop.
        let large_prompt = SamPrompt {
            bbox: Some(PromptBox {
                x1: 100.0,
                y1: 100.0,
                x2: 1100.0,
                y2: 1500.0,
            }),
            points: Vec::new(),
        };
        let (full, used_crop_large) =
            sam::compute_crop_frame(1200, 1600, &large_prompt, SamOptions::default());
        assert!(!used_crop_large);
        assert_eq!(full.width, 1200);
        assert_eq!(full.height, 1600);

        // `full_frame: true` disables cropping even for small boxes.
        let (_, used_crop_forced) = sam::compute_crop_frame(
            1200,
            1600,
            &small_prompt,
            SamOptions {
                full_frame: true,
                ..SamOptions::default()
            },
        );
        assert!(!used_crop_forced);
    }

    #[test]
    fn scale_prompt_and_place_crop_mask_roundtrip() {
        let frame = sam::CropFrame {
            x: 100,
            y: 200,
            width: 512,
            height: 256,
        };
        let prompt = SamPrompt {
            bbox: Some(PromptBox {
                x1: 228.0,
                y1: 264.0,
                x2: 484.0,
                y2: 392.0,
            }),
            points: vec![
                PromptPoint {
                    x: 356.0,
                    y: 328.0,
                    positive: true,
                },
                PromptPoint {
                    x: 100.0,
                    y: 200.0,
                    positive: false,
                },
            ],
        };
        let (sbox, spts, labels) = sam::scale_prompt_to_sam(&prompt, frame);
        assert_eq!(sbox, Some([256.0, 256.0, 768.0, 768.0]));
        assert_eq!(spts, vec![[512.0, 512.0], [0.0, 0.0]]);
        assert_eq!(labels, vec![1, 0]);

        let crop_mask = GrayImage::from_pixel(512, 256, Luma([255]));
        let full = sam::place_crop_mask_on_canvas(&crop_mask, frame, 1000, 800);
        assert_eq!(full.get_pixel(99, 200)[0], 0);
        assert_eq!(full.get_pixel(100, 200)[0], 255);
        assert_eq!(full.get_pixel(611, 455)[0], 255);
        assert_eq!(full.get_pixel(612, 455)[0], 0);
    }

    #[test]
    fn upscale_logits_and_candidate_selection() {
        assert_eq!(sam::select_mask_index([0.4, 0.91, 0.72], None).unwrap(), 1);
        assert_eq!(
            sam::select_mask_index([0.4, 0.91, 0.72], Some(2)).unwrap(),
            2
        );
        assert!(sam::select_mask_index([0.4, 0.91, 0.72], Some(3)).is_err());

        // 2x2 logits: left half positive, right half negative.
        let logits = vec![4.0f32, -4.0, 4.0, -4.0];
        let hard = sam::upscale_logits_to_mask(&logits, 2, 2, 8, 8, 0.0, false);
        assert_eq!(hard.get_pixel(0, 4)[0], 255);
        assert_eq!(hard.get_pixel(7, 4)[0], 0);

        let soft = sam::upscale_logits_to_mask(&logits, 2, 2, 8, 8, 0.0, true);
        assert!(soft.get_pixel(0, 4)[0] > 240);
        assert!(soft.get_pixel(7, 4)[0] < 15);

        // Candidate slicing from [1, 1, 3, 2, 2].
        let mut multi = vec![0.0f32; 12];
        multi[4..8].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        let (h, w, slice) = sam::slice_candidate_mask(&[1, 1, 3, 2, 2], &multi, 1).unwrap();
        assert_eq!((h, w), (2, 2));
        assert_eq!(slice, &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn grounding_parser_handles_fenced_json_arrays_and_not_found() {
        let fenced = r#"
Here is the localization:
```json
{
  "found": true,
  "label": "silver pendant necklace",
  "box_2d": [300, 400, 500, 600],
  "positive_points": [[420, 500]],
  "negative_points": [[350, 450]]
}
```
"#;
        let (prompt, label) =
            ground::parse_grounding_response(fenced, 1000, 2000, "the necklace").unwrap();
        assert_eq!(label.as_deref(), Some("silver pendant necklace"));
        let b = prompt.bbox.unwrap();
        assert!((b.x1 - 400.0).abs() < 1e-3);
        assert!((b.y1 - 600.0).abs() < 1e-3);
        assert!((b.x2 - 600.0).abs() < 1e-3);
        assert!((b.y2 - 1000.0).abs() < 1e-3);
        assert_eq!(prompt.points.len(), 2);
        assert!(prompt.points[0].positive);
        assert!((prompt.points[0].x - 500.0).abs() < 1e-3);
        assert!((prompt.points[0].y - 840.0).abs() < 1e-3);
        assert!(!prompt.points[1].positive);

        // Array-wrapped Gemini style.
        let arr = r#"[{"box_2d": [100, 200, 300, 400], "label": "mug"}]"#;
        let (p2, l2) = ground::parse_grounding_response(arr, 500, 500, "mug").unwrap();
        assert_eq!(l2.as_deref(), Some("mug"));
        assert!(p2.bbox.is_some());

        // Not-found response returns clear error.
        let not_found = r#"{"found": false, "reason": "no necklace visible"}"#;
        let err = ground::parse_grounding_response(not_found, 500, 500, "necklace").unwrap_err();
        assert!(format!("{err:#}").contains("no necklace visible"));
    }

    #[test]
    fn refine_mask_dilate_erode_feather_and_invert() {
        let mut mask = GrayImage::new(20, 20);
        for y in 8..12 {
            for x in 8..12 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let dilated = ops::refine_mask(&mask, 2, 0.0, false);
        assert_eq!(dilated.get_pixel(6, 10)[0], 255);
        assert_eq!(dilated.get_pixel(13, 10)[0], 255);
        assert_eq!(dilated.get_pixel(5, 10)[0], 0);

        let eroded = ops::refine_mask(&mask, -1, 0.0, false);
        assert_eq!(eroded.get_pixel(8, 10)[0], 0);
        assert_eq!(eroded.get_pixel(9, 10)[0], 255);

        let inverted = ops::refine_mask(&mask, 0, 0.0, true);
        assert_eq!(inverted.get_pixel(10, 10)[0], 0);
        assert_eq!(inverted.get_pixel(0, 0)[0], 255);

        let feathered = ops::refine_mask(&mask, 0, 1.5, false);
        assert!(feathered.get_pixel(7, 10)[0] > 0 && feathered.get_pixel(7, 10)[0] < 255);
    }

    #[test]
    fn all_four_actions_work_end_to_end_with_synthetic_mask() {
        let dir = tempfile::tempdir().unwrap();
        let input = make_test_png(dir.path(), "sample.png", 80, 60);
        let (_, img) = open_image_with_bytes(&input).unwrap();
        let ctx = ctx_for(dir.path());
        let sam_res = synthetic_sam_result(80, 60);
        let prompt = SamPrompt {
            bbox: Some(PromptBox {
                x1: 20.0,
                y1: 15.0,
                x2: 60.0,
                y2: 45.0,
            }),
            points: vec![PromptPoint {
                x: 40.0,
                y: 30.0,
                positive: true,
            }],
        };

        // 1. Mask
        let mut mask_args = default_args(SegmentAction::Mask);
        mask_args.dilate = Some(1);
        let mask_out = execute_with_sam_result(
            &mask_args,
            &input,
            &img,
            &prompt,
            None,
            &sam_res,
            "sam2.1-hiera-small",
            &ctx,
        )
        .unwrap();
        assert!(mask_out.contains("image: "), "{mask_out}");
        assert!(mask_out.contains("mask_index=1"), "{mask_out}");

        // 2. Cutout with tight_crop + padding
        let mut cutout_args = default_args(SegmentAction::Cutout);
        cutout_args.tight_crop = true;
        cutout_args.padding = Some(4);
        let cutout_out = execute_with_sam_result(
            &cutout_args,
            &input,
            &img,
            &prompt,
            None,
            &sam_res,
            "sam2.1-hiera-small",
            &ctx,
        )
        .unwrap();
        assert!(cutout_out.contains("tight_crop"), "{cutout_out}");
        let cutout_path = cutout_out.split("image: ").nth(1).unwrap().trim();
        let cutout_img = image::open(cutout_path).unwrap().to_rgba8();
        assert_eq!(cutout_img.dimensions(), (48, 38));
        // Padding pixels outside mask are transparent.
        assert_eq!(cutout_img.get_pixel(0, 0)[3], 0);
        assert_eq!(cutout_img.get_pixel(24, 19)[3], 255);

        // 3. Blur (pixelate) preserves outside pixels
        let mut blur_args = default_args(SegmentAction::Blur);
        blur_args.blur_mode = "pixelate".into();
        blur_args.strength = Some(8.0);
        let blur_out = execute_with_sam_result(
            &blur_args,
            &input,
            &img,
            &prompt,
            None,
            &sam_res,
            "sam2.1-hiera-small",
            &ctx,
        )
        .unwrap();
        let blur_path = blur_out.split("image: ").nth(1).unwrap().trim();
        let blur_img = image::open(blur_path).unwrap().to_rgba8();
        assert_eq!(*blur_img.get_pixel(2, 2), Rgba([40, 80, 160, 255]));

        // 4. Preview renders overlay and rejects in_place
        let prev_args = default_args(SegmentAction::Preview);
        let prev_out = execute_with_sam_result(
            &prev_args,
            &input,
            &img,
            &prompt,
            None,
            &sam_res,
            "sam2.1-hiera-small",
            &ctx,
        )
        .unwrap();
        assert!(
            prev_out.contains("verification overlay preview"),
            "{prev_out}"
        );

        let mut bad_prev = default_args(SegmentAction::Preview);
        bad_prev.in_place = true;
        assert!(
            execute_with_sam_result(
                &bad_prev,
                &input,
                &img,
                &prompt,
                None,
                &sam_res,
                "sam2.1-hiera-small",
                &ctx,
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn ensure_sam_model_respects_auto_download_false_and_unknown_variants() {
        let dir = tempfile::tempdir().unwrap();
        let settings = SegmentSettings {
            model_dir: dir.path().display().to_string(),
            model: "sam2.1-hiera-small".into(),
            auto_download: false,
            threads: Some(2),
        };
        let err = ensure_sam_model(&settings).await.unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("segment.auto_download"), "{msg}");
        assert!(msg.contains("curl -L --fail"), "{msg}");

        let custom = SegmentSettings {
            model_dir: dir.path().display().to_string(),
            model: "my-custom-sam".into(),
            auto_download: true,
            threads: None,
        };
        let err2 = ensure_sam_model(&custom).await.unwrap_err();
        let msg2 = format!("{err2:#}");
        assert!(msg2.contains("my-custom-sam"), "{msg2}");
    }

    #[test]
    fn segment_settings_defaults_and_clamping() {
        let s = SegmentSettings::default();
        assert_eq!(s.effective_model_name(), "sam2.1-hiera-small");
        assert!(s.auto_download);
        assert_eq!(s.effective_threads(), 4);
        assert!(
            s.resolved_variant_dir()
                .ends_with("models/sam/sam2.1-hiera-small")
        );

        let clamped = SegmentSettings {
            threads: Some(999),
            ..SegmentSettings::default()
        };
        assert_eq!(clamped.effective_threads(), 64);
    }

    #[test]
    fn segment_tool_registered_with_valid_schema() {
        assert!(crate::tools::ALL_TOOL_NAMES.contains(&Tool::NAME));
        assert_eq!(
            crate::tools::tool_subactions(Tool::NAME),
            &["mask", "cutout", "blur", "preview"]
        );
        let schema = crate::tools::tool_schema_by_name(Tool::NAME).unwrap();
        assert_eq!(schema["function"]["name"], "segment");
        assert!(crate::tools::is_tool_enabled(
            Tool::NAME,
            &Config::default()
        ));
        assert!(!crate::tools::is_core_tool(Tool::NAME, &Config::default()));
        let props = &schema["function"]["parameters"]["properties"];
        assert!(props.get("action").is_some());
        assert!(props.get("target").is_some());
        assert!(props.get("box").is_some());
        assert!(props.get("points").is_some());
        assert!(props.get("negative_points").is_some());
    }

    /// End-to-end SAM 2.1 ONNX inference test, gated on local weights being
    /// present in `~/.local/share/archon/models/sam/sam2.1-hiera-small` so
    /// offline / CI machines pass cleanly without downloading ~184 MB.
    #[tokio::test]
    async fn sam21_end_to_end_when_model_present() {
        let settings = SegmentSettings {
            auto_download: false,
            ..SegmentSettings::default()
        };
        let Ok(model) = ensure_sam_model(&settings).await else {
            return;
        };

        let dir = tempfile::tempdir().unwrap();
        let input = make_test_png(dir.path(), "e2e.png", 256, 256);
        let (raw, img) = open_image_with_bytes(&input).unwrap();
        let prompt = SamPrompt {
            bbox: Some(PromptBox {
                x1: 60.0,
                y1: 60.0,
                x2: 196.0,
                y2: 196.0,
            }),
            points: vec![PromptPoint {
                x: 128.0,
                y: 128.0,
                positive: true,
            }],
        };

        let res1 = tokio::task::spawn_blocking({
            let img = img.clone();
            let raw = raw.clone();
            let prompt = prompt.clone();
            let model = model.clone();
            move || {
                let fp = image_fingerprint(Some(&raw), &img);
                segment_image(&img, &fp, &prompt, &model, 4, SamOptions::default())
            }
        })
        .await
        .unwrap()
        .unwrap();

        assert_eq!(res1.mask.dimensions(), (256, 256));
        assert!(!res1.embedding_cache_hit);
        assert_eq!(res1.mask.get_pixel(128, 128)[0], 255);
        assert_eq!(res1.mask.get_pixel(4, 4)[0], 0);

        // Second call on the same image/crop should hit the embedding cache.
        let res2 = tokio::task::spawn_blocking(move || {
            let fp = image_fingerprint(Some(&raw), &img);
            segment_image(&img, &fp, &prompt, &model, 4, SamOptions::default())
        })
        .await
        .unwrap()
        .unwrap();
        assert!(res2.embedding_cache_hit);
    }
}
