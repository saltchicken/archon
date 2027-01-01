//! `image_ops` — deterministic, offline image manipulation.
//!
//! This tool performs exact pixel operations on a local raster image:
//! `info`, `resize`, `crop`, `rotate`, `flip`, `convert` (format), and
//! `overlay` (composite one image onto another). It is the deterministic
//! counterpart to [`super::image_gen`] (which re-generates images via ComfyUI):
//! no GPU, no server, no non-determinism — just fast local transforms built on
//! the `image` crate.
//!
//! The output is written to a **new** file by default (non-destructive) in the
//! configured image output directory (shared with `image_gen`), or to an
//! explicit `output` path / `in_place`. The result string prints the output
//! path as a clean `image: <path>` token so the TUI auto-detects it and renders
//! it inline in the conversation window (see [`crate::ui::images`] /
//! [`crate::ui::markdown::extract_image_refs`]).

use super::{
    BlockingTool, ToolContext, ToolMeta,
    comfyui::{canonical_if_under_image_dirs, unique_derived_output_path},
    image_gen,
    image_ref::{EmptyFallback, resolve_local_image},
};
use anyhow::{Context, Result, bail};
use image::{
    DynamicImage, GenericImageView, ImageFormat, Rgba,
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
};
use schemars::JsonSchema;
use serde::Deserialize;
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

pub struct Tool;

// ── Actions ──────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ImageAction {
    /// Report dimensions, format, and file size (no output file).
    Info,
    /// Resize to a target width/height (aspect-preserving by default).
    Resize,
    /// Crop a rectangular region.
    Crop,
    /// Rotate by an angle (90/180/270 exact; other angles fill with `background`).
    Rotate,
    /// Flip horizontally or vertically.
    Flip,
    /// Convert to another raster format.
    Convert,
    /// Composite one image on top of another at an offset.
    Overlay,
    /// Remove (or replace) the background via BiRefNet foreground segmentation.
    Background,
    /// Scale an image to fit within `width`×`height` (preserving aspect ratio)
    /// and center it on a solid or transparent canvas.
    Pad,
    /// Concatenate `image` with one or more `stitch_images` horizontally
    /// (`right`/`left`) or vertically (`down`/`up`), optionally matching their
    /// cross-axis size and inserting pixel `spacing`.
    Stitch,
}

impl ImageAction {
    const fn op_tag(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Resize => "resize",
            Self::Crop => "crop",
            Self::Rotate => "rotate",
            Self::Flip => "flip",
            Self::Convert => "convert",
            Self::Overlay => "overlay",
            Self::Background => "nobg",
            Self::Pad => "pad",
            Self::Stitch => "stitch",
        }
    }
}

// ── Args ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageArgs {
    /// The image operation to perform.
    action: ImageAction,
    /// Input image: a local path (workspace, configured image output directory,
    /// system temp dir, or configured `read_roots`), or an attachment selector
    /// (`"attachment"` for the latest, `"attachment:N"` 1-based oldest-first).
    /// Defaults to the most recent TUI attachment when omitted. Ignored for
    /// `overlay`'s base? No — this is always the base/canvas image.
    #[serde(default)]
    image: String,
    /// Output file path — omit for normal outputs so files go to the
    /// configured image output directory (`~/.cache/archon/images` by default).
    /// For multi-file scratch batches (e.g. per-frame edits before
    /// `encode_frames`), pass an **absolute** path under `/tmp/<subdir>/`
    /// (allowed via `app.write_roots`). Relative paths resolve against the
    /// workspace root — never use them for temp/scratch files; `..` traversal
    /// and paths outside workspace/`write_roots` are rejected. Ignored for `info`.
    #[serde(default)]
    output: String,
    /// Overwrite the input file in place instead of writing a new one.
    #[serde(default)]
    in_place: bool,

    // ── resize / crop / pad ─────────────────────────────────────────────────
    /// Target width in pixels for `resize`/`pad`, or the crop region width for `crop`.
    #[serde(default)]
    width: Option<u32>,
    /// Target height in pixels for `resize`/`pad`, or the crop region height for `crop`.
    #[serde(default)]
    height: Option<u32>,
    /// Preserve aspect ratio when resizing (fit within `width`×`height`).
    /// Defaults to `true`. Set `false` to stretch to the exact dimensions.
    #[serde(default)]
    keep_aspect: Option<bool>,
    /// Resize filter: `nearest`, `bilinear`, `bicubic`, `gaussian`, or
    /// `lanczos3` (default `lanczos3`).
    #[serde(default)]
    filter: String,
    /// Crop region top-left X for `crop` (default 0).
    #[serde(default)]
    x: Option<u32>,
    /// Crop region top-left Y for `crop` (default 0).
    #[serde(default)]
    y: Option<u32>,

    // ── rotate ──────────────────────────────────────────────────────────────
    /// Rotation angle in degrees for `rotate`. `90`/`180`/`270` are exact and
    /// lossless; any other angle rotates about the center and fills the exposed
    /// corners with `background`.
    #[serde(default)]
    degrees: Option<u32>,
    /// Background fill color: `"transparent"` (default), named color
    /// (`"white"`, `"black"`, `"gray"`/`"grey"`), or hex (`"#ffffff"`,
    /// `"#808080"`). Used by non-90° `rotate`, `background` (fill behind the
    /// foreground cutout), `pad` (canvas letterbox color), and `stitch`
    /// (spacing / cross-axis fill).
    #[serde(default)]
    background: String,

    // ── flip / stitch ───────────────────────────────────────────────────────
    /// Direction: for `flip`, `horizontal` or `vertical`; for `stitch`,
    /// `right` (default — append to right of `image`), `left` (prepend to
    /// left of `image`), `down` (append below `image`), or `up` (prepend above
    /// `image`).
    #[serde(default)]
    direction: String,

    // ── convert ─────────────────────────────────────────────────────────────
    /// Target format for `convert`: `png`, `jpeg`, `webp`, `bmp`, `tiff`, or `gif`.
    #[serde(default)]
    format: String,
    /// Quality 1-100 for lossy output (applies to `jpeg`; `webp` is always
    /// lossless in this build). Defaults to 90 for JPEG.
    #[serde(default)]
    quality: Option<u32>,

    // ── overlay ─────────────────────────────────────────────────────────────
    /// Image to composite on top for `overlay`: a local path or attachment
    /// selector (same forms as `image`).
    #[serde(default)]
    overlay_image: String,
    /// Overlay top-left X offset (default 0). Negative values are allowed and
    /// clipped to the base canvas.
    #[serde(default)]
    overlay_x: Option<i32>,
    /// Overlay top-left Y offset (default 0). Negative values are allowed and
    /// clipped to the base canvas.
    #[serde(default)]
    overlay_y: Option<i32>,
    /// Overlay opacity in [0.0, 1.0] (default 1.0), applied over the source
    /// pixel alpha.
    #[serde(default)]
    opacity: Option<f64>,

    // ── background ────────────────────────────────────────────────────────────
    /// Matte binarization threshold in [0.0, 1.0] for `background`. When set,
    /// the soft BiRefNet matte is hard-cut at this value; when omitted (default)
    /// the model's soft alpha values are kept.
    #[serde(default)]
    threshold: Option<f64>,

    // ── stitch ──────────────────────────────────────────────────────────────
    /// Additional image(s) to concatenate with `image` for `stitch` (local
    /// paths, `i#N` handles, or attachment selectors). Accepts a single string
    /// or an array of strings.
    #[serde(default)]
    stitch_images: Vec<String>,
    /// For `stitch`: when `true` (default), proportionally resize each entry in
    /// `stitch_images` so its cross-axis dimension matches `image` (height for
    /// `right`/`left`, width for `down`/`up`). Set `false` to preserve native
    /// pixel sizes and center smaller images on the cross axis.
    #[serde(default)]
    match_size: Option<bool>,
    /// Gap in pixels inserted between stitched images (default `0`), filled
    /// with `background`.
    #[serde(default)]
    spacing: Option<u32>,
}

// ── Input resolution ─────────────────────────────────────────────────────────

/// Resolve the input image to a readable local path via the unified session
/// image resolver (`i#N`, `img:N`, `attachment`, `attachment:N`,
/// `last_generated`, `last_edited`, `last_screenshot`, or local path).
pub(super) fn resolve_input_image(raw: &str, ctx: &ToolContext) -> Result<PathBuf> {
    resolve_local_image(raw, ctx, EmptyFallback::LatestAttachment).map(|r| r.path)
}

// ── Output resolution & saving ───────────────────────────────────────────────

/// Map a filename/extension string to an `ImageFormat` (or `None`).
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

fn parse_format(s: &str) -> Result<ImageFormat> {
    match s.trim().to_ascii_lowercase().as_str() {
        "png" => Ok(ImageFormat::Png),
        "jpg" | "jpeg" => Ok(ImageFormat::Jpeg),
        "webp" => Ok(ImageFormat::WebP),
        "bmp" => Ok(ImageFormat::Bmp),
        "tif" | "tiff" => Ok(ImageFormat::Tiff),
        "gif" => Ok(ImageFormat::Gif),
        other => bail!("Unknown format '{other}'. Use: png, jpeg, webp, bmp, tiff, gif."),
    }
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

/// Determine the output format: explicit `format` for `convert`, else an
/// explicit `output` extension if it names a supported format, else the input's
/// own format (falling back to PNG).
fn target_format(args: &ImageArgs, input: &Path) -> Result<ImageFormat> {
    if args.action == ImageAction::Convert {
        return parse_format(&args.format);
    }
    let out = args.output.trim();
    if !out.is_empty()
        && let Some(f) = format_from_extension(out)
    {
        return Ok(f);
    }
    if let Some(ext) = input.extension().and_then(|e| e.to_str())
        && let Some(f) = format_from_extension(ext)
    {
        return Ok(f);
    }
    Ok(ImageFormat::Png)
}

/// Resolve the output path: `in_place` → input; explicit `output` → that
/// workspace-relative path (validated for containment and exclusions); otherwise
/// a fresh file in the configured image output directory (shared with
/// `image_gen`). Absolute paths and `..` traversal are rejected so the tool
/// cannot write outside the active workspace.
fn resolve_output(
    args: &ImageArgs,
    input: &Path,
    fmt: ImageFormat,
    ctx: &ToolContext,
) -> Result<PathBuf> {
    if args.in_place {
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

    let out = args.output.trim();
    if !out.is_empty() {
        // Route through the shared writable-path resolver so absolute paths and
        // `..` traversal are rejected and workspace containment + exclusion rules
        // apply (consistent with create_file / edit_file / fs).
        let (p, _) = ctx.resolve_writable_path(out, /*overwrite*/ true)?;
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("Cannot create output directory {}", parent.display()))?;
        }
        return Ok(p);
    }

    let out_dir = image_gen::resolve_image_output_dir(&ctx.config.comfyui, &ctx.root);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("Cannot create image output directory {}", out_dir.display()))?;
    Ok(unique_derived_output_path(
        &out_dir,
        input,
        args.action.op_tag(),
        None,
        fmt_ext(fmt),
    ))
}

/// Encode an RGBA buffer to `path` in `fmt`, applying `quality` for JPEG.
fn save_buffer(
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

// ── Transform helpers ────────────────────────────────────────────────────────

fn open_image(path: &Path) -> Result<DynamicImage> {
    image::open(path).with_context(|| {
        format!(
            "Cannot open image '{}' — is it a valid raster image (png/jpg/webp/bmp/tiff/gif)?",
            path.display()
        )
    })
}

fn parse_filter(s: &str) -> Result<FilterType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "lanczos3" | "lanczos" => Ok(FilterType::Lanczos3),
        "nearest" => Ok(FilterType::Nearest),
        "bilinear" | "triangle" => Ok(FilterType::Triangle),
        "bicubic" | "catmullrom" => Ok(FilterType::CatmullRom),
        "gaussian" => Ok(FilterType::Gaussian),
        other => bail!(
            "Unknown resize filter '{other}'. Use: nearest, bilinear, bicubic, gaussian, lanczos3."
        ),
    }
}

/// Resolve the target (w, h) for `resize`, filling a missing dimension from the
/// source aspect ratio.
fn resolve_resize_target(img: &DynamicImage, args: &ImageArgs) -> Result<(u32, u32)> {
    let (ow, oh) = img.dimensions();
    match (args.width, args.height) {
        (Some(w), Some(h)) => Ok((w.max(1), h.max(1))),
        (Some(w), None) => {
            let h = ((oh as f64) * (f64::from(w.max(1)) / f64::from(ow)))
                .round()
                .max(1.0) as u32;
            Ok((w.max(1), h))
        }
        (None, Some(h)) => {
            let w = ((ow as f64) * (f64::from(h.max(1)) / f64::from(oh)))
                .round()
                .max(1.0) as u32;
            Ok((w, h.max(1)))
        }
        (None, None) => bail!("`resize` requires at least one of `width` or `height`."),
    }
}

/// Validate and return the crop region `(x, y, w, h)` within the source bounds.
fn resolve_crop(img: &DynamicImage, args: &ImageArgs) -> Result<(u32, u32, u32, u32)> {
    let (iw, ih) = img.dimensions();
    let x = args.x.unwrap_or(0);
    let y = args.y.unwrap_or(0);
    let w = args
        .width
        .ok_or_else(|| anyhow::anyhow!("`crop` requires `width`."))?;
    let h = args
        .height
        .ok_or_else(|| anyhow::anyhow!("`crop` requires `height`."))?;
    if x.saturating_add(w) > iw {
        bail!("Crop region exceeds image width: x={x} + width={w} > {iw}.");
    }
    if y.saturating_add(h) > ih {
        bail!("Crop region exceeds image height: y={y} + height={h} > {ih}.");
    }
    Ok((x, y, w.max(1), h.max(1)))
}

fn parse_background(s: &str) -> Result<Rgba<u8>> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("transparent") || t.eq_ignore_ascii_case("none") {
        return Ok(Rgba([0, 0, 0, 0]));
    }
    if t.eq_ignore_ascii_case("white") {
        return Ok(Rgba([255, 255, 255, 255]));
    }
    if t.eq_ignore_ascii_case("black") {
        return Ok(Rgba([0, 0, 0, 255]));
    }
    if t.eq_ignore_ascii_case("gray") || t.eq_ignore_ascii_case("grey") {
        return Ok(Rgba([128, 128, 128, 255]));
    }
    let hex = t.strip_prefix('#').unwrap_or(t);
    let value = u64::from_str_radix(hex, 16).with_context(|| {
        format!("Invalid color '{t}'. Use 'transparent', 'white', 'black', 'gray', or '#rrggbb'.")
    })?;
    match hex.len() {
        6 => Ok(Rgba([
            ((value >> 16) & 0xff) as u8,
            ((value >> 8) & 0xff) as u8,
            (value & 0xff) as u8,
            255,
        ])),
        3 => Ok(Rgba([
            (((value >> 8) & 0xf) * 17) as u8,
            (((value >> 4) & 0xf) * 17) as u8,
            ((value & 0xf) * 17) as u8,
            255,
        ])),
        _ => {
            bail!("Invalid color '{t}'. Use 'transparent', 'white', 'black', 'gray', or '#rrggbb'.")
        }
    }
}

/// Scale `img` preserving aspect ratio to fit within `(tw, th)` and center it
/// on a `tw`×`th` canvas filled with `bg`.
fn pad_image(
    img: &DynamicImage,
    tw: u32,
    th: u32,
    bg: Rgba<u8>,
    filter: FilterType,
) -> DynamicImage {
    let (ow, oh) = img.dimensions();
    let scale = (f64::from(tw) / f64::from(ow)).min(f64::from(th) / f64::from(oh));
    let rw = (f64::from(ow) * scale).round().clamp(1.0, f64::from(tw)) as u32;
    let rh = (f64::from(oh) * scale).round().clamp(1.0, f64::from(th)) as u32;
    let fitted = if (rw, rh) == (ow, oh) {
        img.clone()
    } else {
        DynamicImage::ImageRgba8(imageops::resize(img, rw, rh, filter))
    };
    let mut canvas = image::ImageBuffer::from_pixel(tw, th, bg);
    let ox = ((tw - rw) / 2) as i32;
    let oy = ((th - rh) / 2) as i32;
    apply_overlay(&mut canvas, &fitted, ox, oy, 1.0);
    DynamicImage::ImageRgba8(canvas)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StitchDir {
    Right,
    Left,
    Down,
    Up,
}

impl StitchDir {
    fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "right" | "horizontal" | "h" => Ok(Self::Right),
            "left" => Ok(Self::Left),
            "down" | "vertical" | "v" => Ok(Self::Down),
            "up" => Ok(Self::Up),
            other => {
                bail!("Unknown stitch direction '{other}'. Use `right`, `left`, `down`, or `up`.")
            }
        }
    }

    fn is_horizontal(self) -> bool {
        matches!(self, Self::Right | Self::Left)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Right => "right",
            Self::Left => "left",
            Self::Down => "down",
            Self::Up => "up",
        }
    }
}

/// Concatenate `base` and `others` along `dir`, optionally matching cross-axis
/// dimensions to `base` and inserting `spacing` pixels filled with `bg`.
fn stitch_images(
    base: DynamicImage,
    others: Vec<DynamicImage>,
    dir: StitchDir,
    match_size: bool,
    spacing: u32,
    bg: Rgba<u8>,
    filter: FilterType,
) -> Result<DynamicImage> {
    if others.is_empty() {
        bail!("`stitch` requires at least one entry in `stitch_images`.");
    }
    let (bw, bh) = base.dimensions();
    let horizontal = dir.is_horizontal();

    let resized_others: Vec<DynamicImage> = others
        .into_iter()
        .map(|img| {
            if !match_size {
                return img;
            }
            let (ow, oh) = img.dimensions();
            if horizontal {
                if oh == bh {
                    return img;
                }
                let nw = ((f64::from(ow)) * (f64::from(bh) / f64::from(oh)))
                    .round()
                    .max(1.0) as u32;
                DynamicImage::ImageRgba8(imageops::resize(&img, nw, bh, filter))
            } else {
                if ow == bw {
                    return img;
                }
                let nh = ((f64::from(oh)) * (f64::from(bw) / f64::from(ow)))
                    .round()
                    .max(1.0) as u32;
                DynamicImage::ImageRgba8(imageops::resize(&img, bw, nh, filter))
            }
        })
        .collect();

    let mut ordered = Vec::with_capacity(1 + resized_others.len());
    match dir {
        StitchDir::Right | StitchDir::Down => {
            ordered.push(base);
            ordered.extend(resized_others);
        }
        StitchDir::Left | StitchDir::Up => {
            ordered.extend(resized_others);
            ordered.push(base);
        }
    }

    let gaps = spacing
        .checked_mul((ordered.len() - 1) as u32)
        .ok_or_else(|| anyhow::anyhow!("Stitch spacing overflows image dimensions."))?;

    let (total_w, total_h) = if horizontal {
        let mut sum_w: u32 = gaps;
        let mut max_h: u32 = 0;
        for img in &ordered {
            let (w, h) = img.dimensions();
            sum_w = sum_w
                .checked_add(w)
                .ok_or_else(|| anyhow::anyhow!("Stitched width overflows u32."))?;
            max_h = max_h.max(h);
        }
        (sum_w, max_h)
    } else {
        let mut max_w: u32 = 0;
        let mut sum_h: u32 = gaps;
        for img in &ordered {
            let (w, h) = img.dimensions();
            max_w = max_w.max(w);
            sum_h = sum_h
                .checked_add(h)
                .ok_or_else(|| anyhow::anyhow!("Stitched height overflows u32."))?;
        }
        (max_w, sum_h)
    };

    let mut canvas = image::ImageBuffer::from_pixel(total_w, total_h, bg);
    let mut cursor: u32 = 0;
    for img in &ordered {
        let (w, h) = img.dimensions();
        let (ox, oy) = if horizontal {
            let y = ((total_h - h) / 2) as i32;
            (cursor as i32, y)
        } else {
            let x = ((total_w - w) / 2) as i32;
            (x, cursor as i32)
        };
        apply_overlay(&mut canvas, img, ox, oy, 1.0);
        cursor = cursor
            .saturating_add(if horizontal { w } else { h })
            .saturating_add(spacing);
    }

    Ok(DynamicImage::ImageRgba8(canvas))
}

/// Rotate `src` by `degrees`. 90/180/270 use the exact lossless ops; other
/// angles use inverse-mapping with bilinear sampling and a `bg` fill.
fn rotate_image(src: &DynamicImage, degrees: u32, background: &str) -> Result<DynamicImage> {
    let buf = src.to_rgba8();
    match degrees % 360 {
        0 => Ok(DynamicImage::ImageRgba8(buf)),
        90 => Ok(DynamicImage::ImageRgba8(imageops::rotate90(&buf))),
        180 => Ok(DynamicImage::ImageRgba8(imageops::rotate180(&buf))),
        270 => Ok(DynamicImage::ImageRgba8(imageops::rotate270(&buf))),
        _ => {
            let bg = parse_background(background)?;
            Ok(DynamicImage::ImageRgba8(rotate_arbitrary(
                &buf,
                f64::from(degrees),
                bg,
            )))
        }
    }
}

/// Arbitrary-angle rotation about the center via inverse mapping + bilinear
/// sampling. The output canvas is grown to fully contain the rotated image;
/// exposed corners take `bg`.
fn rotate_arbitrary(
    src: &image::ImageBuffer<Rgba<u8>, Vec<u8>>,
    degrees: f64,
    bg: Rgba<u8>,
) -> image::ImageBuffer<Rgba<u8>, Vec<u8>> {
    let w = f64::from(src.width());
    let h = f64::from(src.height());
    let cx = w / 2.0;
    let cy = h / 2.0;
    let rad = degrees.to_radians();
    let cos = rad.cos();
    let sin = rad.sin();

    // New bounding box from the rotated corners.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (px, py) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
        let dx = px - cx;
        let dy = py - cy;
        let rx = cos * dx - sin * dy + cx;
        let ry = sin * dx + cos * dy + cy;
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
    }

    let nw = (max_x - min_x).ceil().max(1.0) as u32;
    let nh = (max_y - min_y).ceil().max(1.0) as u32;
    let mut out = image::ImageBuffer::from_pixel(nw, nh, bg);
    let ncx = f64::from(nw) / 2.0;
    let ncy = f64::from(nh) / 2.0;

    for oy in 0..nh {
        for ox in 0..nw {
            // Map output pixel (relative to new center) back into source space.
            let dx = (f64::from(ox) + 0.5) - ncx;
            let dy = (f64::from(oy) + 0.5) - ncy;
            let sx = cos * dx + sin * dy + cx;
            let sy = -sin * dx + cos * dy + cy;
            if sx < 0.0 || sy < 0.0 || sx >= w - 1.0 || sy >= h - 1.0 {
                continue; // leave the background fill
            }
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let fx = sx - f64::from(x0);
            let fy = sy - f64::from(y0);
            let x1 = (x0 + 1).min(src.width() - 1);
            let y1 = (y0 + 1).min(src.height() - 1);
            let p00 = src.get_pixel(x0, y0);
            let p10 = src.get_pixel(x1, y0);
            let p01 = src.get_pixel(x0, y1);
            let p11 = src.get_pixel(x1, y1);
            for c in 0..4 {
                let top = f64::from(p00[c]) * (1.0 - fx) + f64::from(p10[c]) * fx;
                let bot = f64::from(p01[c]) * (1.0 - fx) + f64::from(p11[c]) * fx;
                let v = top * (1.0 - fy) + bot * fy;
                out.get_pixel_mut(ox, oy)[c] = v.round() as u8;
            }
        }
    }

    out
}

/// Alpha-composite `top` over `base` at offset `(ox, oy)` with `opacity`,
/// clipping to the base canvas (negative offsets drop the off-canvas part).
fn apply_overlay(
    base: &mut image::ImageBuffer<Rgba<u8>, Vec<u8>>,
    top: &DynamicImage,
    ox: i32,
    oy: i32,
    opacity: f64,
) {
    let top = top.to_rgba8();
    let (bw, bh) = base.dimensions();
    let (tw, th) = top.dimensions();

    let x0 = ox.max(0);
    let y0 = oy.max(0);
    let base_w = i32::try_from(bw).unwrap_or(i32::MAX);
    let base_h = i32::try_from(bh).unwrap_or(i32::MAX);
    let top_w = i32::try_from(tw).unwrap_or(i32::MAX);
    let top_h = i32::try_from(th).unwrap_or(i32::MAX);
    // `saturating_add` keeps the far edge overflow-safe for extreme (attacker-
    // controlled) offsets; the `x1 <= x0` guard below then drops fully off-canvas
    // overlays before any per-pixel math runs.
    let x1 = base_w.min(ox.saturating_add(top_w));
    let y1 = base_h.min(oy.saturating_add(top_h));
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    for by in y0..y1 {
        for bx in x0..x1 {
            let t = top.get_pixel((bx - ox) as u32, (by - oy) as u32);
            let a = (f64::from(t[3]) / 255.0) * opacity;
            if a <= 0.0 {
                continue;
            }
            let b = *base.get_pixel(bx as u32, by as u32);
            let inv = 1.0 - a;
            for c in 0..3 {
                let v = f64::from(t[c]) * a + f64::from(b[c]) * inv;
                base.get_pixel_mut(bx as u32, by as u32)[c] = v.round() as u8;
            }
            let ba = f64::from(b[3]) / 255.0;
            let ra = a + ba * inv;
            base.get_pixel_mut(bx as u32, by as u32)[3] = (ra * 255.0).round() as u8;
        }
    }
}

// ── Action dispatch ──────────────────────────────────────────────────────────

/// Save a transformed image and format the result (including the `image: <path>`
/// token the TUI uses to render it inline).
fn finish(
    args: &ImageArgs,
    input: &Path,
    out: DynamicImage,
    verb: &str,
    detail: String,
    ctx: &ToolContext,
) -> Result<String> {
    let fmt = target_format(args, input)?;
    let out_path = resolve_output(args, input, fmt, ctx)?;
    let buf = out.to_rgba8();
    save_buffer(&buf, &out_path, fmt, args.quality)?;

    let registered = ctx.attachments.as_deref().and_then(|reg| {
        let parent_id = reg.id_for_path(input);
        reg.register_external_for_session(
            ctx.session_id.as_deref(),
            &out_path,
            crate::attachments::ImageKind::Edited,
            parent_id,
        )
    });

    let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    let (w, h) = out.dimensions();
    let handle_tag = registered
        .as_ref()
        .map(|e| format!(" [i#{}]", e.id))
        .unwrap_or_default();
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{verb} image ({detail}) -> {w}x{h} ({} KB){handle_tag}",
        size / 1024
    );
    let _ = writeln!(s, "  image: {}", out_path.display());
    Ok(s)
}

fn do_info(input: &Path) -> Result<String> {
    let (w, h) = image::image_dimensions(input)
        .with_context(|| format!("Cannot read dimensions of {}", input.display()))?;
    let fmt = image::ImageReader::open(input)
        .ok()
        .and_then(|r| r.with_guessed_format().ok())
        .and_then(|r| r.format());
    let size = fs::metadata(input).map(|m| m.len()).unwrap_or(0);

    let mut s = String::new();
    let _ = writeln!(s, "Image: {}", input.display());
    let _ = writeln!(s, "  dimensions: {w}x{h}");
    if let Some(f) = fmt {
        let _ = writeln!(s, "  format: {f:?}");
    }
    let _ = writeln!(s, "  size: {} KB", size / 1024);
    Ok(s)
}

/// Run the requested operation synchronously (called on the blocking pool).
fn perform(
    args: &ImageArgs,
    input: &Path,
    overlay: Option<&Path>,
    stitch: &[PathBuf],
    ctx: &ToolContext,
) -> Result<String> {
    match args.action {
        ImageAction::Info => do_info(input),

        ImageAction::Resize => {
            let img = open_image(input)?;
            let (tw, th) = resolve_resize_target(&img, args)?;
            let filter = parse_filter(&args.filter)?;
            let keep_aspect = args.keep_aspect.unwrap_or(true);
            let (ow, oh) = img.dimensions();
            let final_dims = if keep_aspect {
                let scale = (f64::from(tw) / f64::from(ow)).min(f64::from(th) / f64::from(oh));
                (
                    (f64::from(ow) * scale).round().max(1.0) as u32,
                    (f64::from(oh) * scale).round().max(1.0) as u32,
                )
            } else {
                (tw, th)
            };
            let out = imageops::resize(&img, final_dims.0, final_dims.1, filter);
            finish(
                args,
                input,
                DynamicImage::ImageRgba8(out),
                "Resized",
                format!("{}x{}", final_dims.0, final_dims.1),
                ctx,
            )
        }

        ImageAction::Crop => {
            let mut img = open_image(input)?;
            let (cx, cy, cw, ch) = resolve_crop(&img, args)?;
            let out = img.crop(cx, cy, cw, ch);
            finish(
                args,
                input,
                out,
                "Cropped",
                format!("{cw}x{ch} at ({cx},{cy})"),
                ctx,
            )
        }

        ImageAction::Rotate => {
            let img = open_image(input)?;
            let deg = args
                .degrees
                .ok_or_else(|| anyhow::anyhow!("`rotate` requires `degrees`."))?;
            let out = rotate_image(&img, deg, &args.background)?;
            finish(args, input, out, "Rotated", format!("{deg}°"), ctx)
        }

        ImageAction::Flip => {
            let img = open_image(input)?;
            let dir = args.direction.trim().to_ascii_lowercase();
            let buf = img.to_rgba8();
            let out = match dir.as_str() {
                "horizontal" | "h" => imageops::flip_horizontal(&buf),
                "vertical" | "v" => imageops::flip_vertical(&buf),
                other => bail!("Unknown flip direction '{other}'. Use `horizontal` or `vertical`."),
            };
            finish(
                args,
                input,
                DynamicImage::ImageRgba8(out),
                "Flipped",
                dir,
                ctx,
            )
        }

        ImageAction::Convert => {
            let img = open_image(input)?;
            let fmt = parse_format(&args.format)?;
            let out = img.to_rgba8();
            finish(
                args,
                input,
                DynamicImage::ImageRgba8(out),
                "Converted",
                format!("{fmt:?}"),
                ctx,
            )
        }

        ImageAction::Overlay => {
            let Some(top_path) = overlay else {
                bail!("`overlay` requires `overlay_image`.");
            };
            let base = open_image(input)?.to_rgba8();
            let top = open_image(top_path)?;
            let ox = args.overlay_x.unwrap_or(0);
            let oy = args.overlay_y.unwrap_or(0);
            let opacity = args.opacity.unwrap_or(1.0).clamp(0.0, 1.0);
            let mut out = base;
            apply_overlay(&mut out, &top, ox, oy, opacity);
            finish(
                args,
                input,
                DynamicImage::ImageRgba8(out),
                "Overlaid",
                format!("{} at ({ox},{oy})", top_path.display()),
                ctx,
            )
        }

        ImageAction::Background => {
            let img = open_image(input)?;
            let mask = super::birefnet::compute_alpha_mask(
                &img,
                &ctx.config.birefnet,
                super::birefnet::MaskOptions {
                    threshold: args.threshold,
                },
            )?;
            let fill = parse_background(&args.background)?;
            let base = img.to_rgba8();
            let out = apply_alpha_matte(&base, &mask, fill);
            let detail = match args.threshold {
                Some(t) => format!("threshold {t}"),
                None => "soft matte".to_string(),
            };
            finish(
                args,
                input,
                DynamicImage::ImageRgba8(out),
                "Background removed",
                detail,
                ctx,
            )
        }

        ImageAction::Pad => {
            let tw = args
                .width
                .ok_or_else(|| anyhow::anyhow!("`pad` requires `width`."))?;
            let th = args
                .height
                .ok_or_else(|| anyhow::anyhow!("`pad` requires `height`."))?;
            if tw == 0 || th == 0 {
                bail!("`pad` requires positive `width` and `height`.");
            }
            let img = open_image(input)?;
            let filter = parse_filter(&args.filter)?;
            let bg = parse_background(&args.background)?;
            let out = pad_image(&img, tw, th, bg, filter);
            finish(args, input, out, "Padded", format!("{tw}x{th}"), ctx)
        }

        ImageAction::Stitch => {
            if stitch.is_empty() {
                bail!("`stitch` requires at least one entry in `stitch_images`.");
            }
            let base = open_image(input)?;
            let mut others = Vec::with_capacity(stitch.len());
            for path in stitch {
                others.push(open_image(path)?);
            }
            let dir = StitchDir::parse(&args.direction)?;
            let match_size = args.match_size.unwrap_or(true);
            let spacing = args.spacing.unwrap_or(0);
            let filter = parse_filter(&args.filter)?;
            let bg = parse_background(&args.background)?;
            let count = 1 + others.len();
            let out = stitch_images(base, others, dir, match_size, spacing, bg, filter)?;
            finish(
                args,
                input,
                out,
                "Stitched",
                format!("{count} images {}", dir.as_str()),
                ctx,
            )
        }
    }
}

/// Apply a BiRefNet alpha matte to `base` and optionally composite the result
/// over an opaque fill color. When `fill` is fully transparent, the matte
/// becomes the output alpha channel (background removal); otherwise the
/// masked foreground is alpha-composited over `fill`.
fn apply_alpha_matte(
    base: &image::ImageBuffer<image::Rgba<u8>, Vec<u8>>,
    mask: &image::GrayImage,
    fill: Rgba<u8>,
) -> image::ImageBuffer<image::Rgba<u8>, Vec<u8>> {
    let (w, h) = base.dimensions();
    let mut out = image::ImageBuffer::new(w, h);
    if fill[3] == 0 {
        for y in 0..h {
            for x in 0..w {
                let bp = base.get_pixel(x, y);
                let mp = mask.get_pixel(x, y);
                if mp[0] == 0 {
                    out.put_pixel(x, y, image::Rgba([0, 0, 0, 0]));
                } else {
                    out.put_pixel(x, y, image::Rgba([bp[0], bp[1], bp[2], mp[0]]));
                }
            }
        }
    } else {
        let fa = f32::from(fill[3]) / 255.0;
        for y in 0..h {
            for x in 0..w {
                let bp = base.get_pixel(x, y);
                let mp = mask.get_pixel(x, y);
                // Foreground alpha = source alpha × matte.
                let sa = f32::from(bp[3]) / 255.0;
                let ma = f32::from(mp[0]) / 255.0;
                let fg_a = sa * ma;
                // Composite foreground over the fill color (premultiplied math).
                let out_a = fg_a + fa * (1.0 - fg_a);
                if out_a <= 0.0 {
                    out.put_pixel(x, y, image::Rgba([0, 0, 0, 0]));
                    continue;
                }
                let mix = |f: u8, b: u8| -> u8 {
                    let v = (f32::from(f) * fg_a + f32::from(b) * fa * (1.0 - fg_a)) / out_a;
                    v.round().clamp(0.0, 255.0) as u8
                };
                out.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        mix(bp[0], fill[0]),
                        mix(bp[1], fill[1]),
                        mix(bp[2], fill[2]),
                        (out_a * 255.0).round() as u8,
                    ]),
                );
            }
        }
    }
    out
}

// ── Tool impls ───────────────────────────────────────────────────────────────

impl ToolMeta for Tool {
    const NAME: &'static str = "image_ops";
    const DESCRIPTION: &'static str = "Deterministic local image manipulation: resize, crop, rotate, flip, convert format, overlay/composite one image onto another, pad/letterbox onto a canvas, stitch/concatenate multiple images horizontally or vertically, or remove/replace an image background via BiRefNet ONNX segmentation. Works offline with no GPU; the result is written to a new file (or in place) and rendered inline in the TUI.";
    const SUBACTIONS: &'static [&'static str] = &[
        "info",
        "resize",
        "crop",
        "rotate",
        "flip",
        "convert",
        "overlay",
        "background",
        "pad",
        "stitch",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("info");
    const PARAM_HINT: &'static str = "<info|resize|crop|rotate|flip|convert|overlay|background|pad|stitch> [image] [key=value ...]";
    const SHORT_SUMMARY: &'static str = "Resize, crop, rotate, flip, convert, overlay, pad, stitch, or background-remove local images (deterministic, offline).";
    type Args = ImageArgs;

    fn positional_keys(
        _token: &str,
        _map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        &["action", "image"]
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let input = resolve_input_image(&args.image, ctx)?;
        let overlay = (args.action == ImageAction::Overlay)
            .then(|| resolve_input_image(&args.overlay_image, ctx))
            .transpose()?;
        let stitch = if args.action == ImageAction::Stitch {
            let mut paths = Vec::with_capacity(args.stitch_images.len());
            for raw in &args.stitch_images {
                if raw.trim().is_empty() {
                    continue;
                }
                paths.push(resolve_input_image(raw, ctx)?);
            }
            paths
        } else {
            Vec::new()
        };
        perform(&args, &input, overlay.as_deref(), &stitch, ctx)
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::{SessionToolState, ToolContext};
    use image::{ImageBuffer, Rgba};

    fn make_png(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let p = dir.join(name);
        ImageBuffer::from_fn(w, h, |x, y| Rgba([x as u8, y as u8, 128, 255]))
            .save(&p)
            .unwrap();
        p
    }

    fn args(action: ImageAction) -> ImageArgs {
        ImageArgs {
            action,
            image: String::new(),
            output: String::new(),
            in_place: false,
            width: None,
            height: None,
            keep_aspect: None,
            filter: String::new(),
            x: None,
            y: None,
            degrees: None,
            background: String::new(),
            direction: String::new(),
            format: String::new(),
            quality: None,
            overlay_image: String::new(),
            overlay_x: None,
            overlay_y: None,
            opacity: None,
            threshold: None,
            stitch_images: Vec::new(),
            match_size: None,
            spacing: None,
        }
    }

    fn output_path_from(out: &str) -> PathBuf {
        let line = out
            .lines()
            .find(|l| l.trim_start().starts_with("image:"))
            .unwrap();
        PathBuf::from(line.trim().trim_start_matches("image:").trim())
    }

    /// Build a `ToolContext` rooted at `dir` so write-path resolution (workspace
    /// containment + exclusions) is exercised against a real, canonical root.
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

    #[test]
    fn resize_preserves_aspect_and_saves() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 200, 100);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Resize);
        a.width = Some(100); // height auto -> 50 (aspect)
        a.output = "out.png".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        let p = output_path_from(&out);
        assert_eq!(image::image_dimensions(&p).unwrap(), (100, 50));
    }

    #[test]
    fn resize_exact_when_keep_aspect_false() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 200, 100);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Resize);
        a.width = Some(50);
        a.height = Some(50);
        a.keep_aspect = Some(false);
        a.output = "out.png".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        assert_eq!(
            image::image_dimensions(output_path_from(&out)).unwrap(),
            (50, 50)
        );
    }

    #[test]
    fn crop_exact_region() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 100, 100);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Crop);
        a.x = Some(10);
        a.y = Some(20);
        a.width = Some(30);
        a.height = Some(40);
        a.output = "out.png".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        assert_eq!(
            image::image_dimensions(output_path_from(&out)).unwrap(),
            (30, 40)
        );
    }

    #[test]
    fn crop_out_of_bounds_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 100, 100);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Crop);
        a.x = Some(90);
        a.width = Some(30); // 90 + 30 > 100
        assert!(perform(&a, &src, None, &[], &ctx).is_err());
    }

    #[test]
    fn rotate90_swaps_dimensions() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 60, 40);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Rotate);
        a.degrees = Some(90);
        a.output = "out.png".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        assert_eq!(
            image::image_dimensions(output_path_from(&out)).unwrap(),
            (40, 60)
        );
    }

    #[test]
    fn rotate_arbitrary_grows_canvas_and_fills() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 40, 40);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Rotate);
        a.degrees = Some(45);
        a.background = "#ff0000".into();
        a.output = "out.png".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        let (w, h) = image::image_dimensions(output_path_from(&out)).unwrap();
        // A 45° rotation of a square is strictly larger than the original.
        assert!(w > 40 && h > 40);
    }

    #[test]
    fn flip_horizontal_mirrors_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 8, 1);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Flip);
        a.direction = "horizontal".into();
        a.output = "out.png".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        let img = image::open(output_path_from(&out)).unwrap().to_rgba8();
        // Source row is [0,1,2,...,7]; flipped it must be reversed.
        assert_eq!(img.get_pixel(0, 0)[0], 7);
        assert_eq!(img.get_pixel(7, 0)[0], 0);
    }

    #[test]
    fn convert_to_jpeg_writes_valid_file() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 32, 32);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Convert);
        a.format = "jpeg".into();
        a.quality = Some(85);
        a.output = "out.jpg".into();
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        let p = output_path_from(&out);
        assert_eq!(p.extension().and_then(|e| e.to_str()), Some("jpg"));
        let _ = image::open(&p).unwrap(); // decodes cleanly
    }

    #[test]
    fn overlay_preserves_base_size_and_blends() {
        let dir = tempfile::tempdir().unwrap();
        let base = make_png(dir.path(), "base.png", 50, 50);
        let top = make_png(dir.path(), "top.png", 20, 20);
        let ctx = ctx_for(dir.path());
        let mut a = args(ImageAction::Overlay);
        a.overlay_x = Some(10);
        a.overlay_y = Some(10);
        a.output = "out.png".into();
        let out = perform(&a, &base, Some(&top), &[], &ctx).unwrap();
        assert_eq!(
            image::image_dimensions(output_path_from(&out)).unwrap(),
            (50, 50)
        );
    }

    #[test]
    fn info_reports_dimensions() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "in.png", 64, 32);
        let ctx = ctx_for(dir.path());
        let a = args(ImageAction::Info);
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        assert!(out.contains("dimensions: 64x32"), "got: {out}");
    }

    #[test]
    fn resolve_local_image_accepts_output_dir_and_temp_dir() {
        let ws = tempfile::tempdir().unwrap();
        let custom_out = tempfile::tempdir().unwrap();
        let out_png = make_png(custom_out.path(), "from_gen.png", 8, 8);
        let tmp_png = make_png(
            &std::env::temp_dir(),
            &format!("archon_image_ops_test_{}.png", std::process::id()),
            8,
            8,
        );

        let mut ctx = ctx_for(ws.path());
        ctx.config.comfyui.output_dir = custom_out.path().to_string_lossy().into_owned();

        // Absolute path under custom output_dir resolves.
        assert_eq!(
            resolve_input_image(&out_png.to_string_lossy(), &ctx).unwrap(),
            dunce::canonicalize(&out_png).unwrap()
        );

        // Absolute path under system temp dir remains accepted for backward compat.
        assert_eq!(
            resolve_input_image(&tmp_png.to_string_lossy(), &ctx).unwrap(),
            dunce::canonicalize(&tmp_png).unwrap()
        );

        // Relative path under a workspace-relative output_dir resolves.
        let rel_dir = ws.path().join(".generated");
        fs::create_dir_all(&rel_dir).unwrap();
        let rel_png = make_png(&rel_dir, "rel.png", 8, 8);
        let mut rel_ctx = ctx_for(ws.path());
        rel_ctx.config.comfyui.output_dir = ".generated".into();
        assert_eq!(
            resolve_input_image(".generated/rel.png", &rel_ctx).unwrap(),
            dunce::canonicalize(&rel_png).unwrap()
        );

        // Relative traversal outside workspace is rejected (does not fall back to temp dir).
        assert!(resolve_input_image("../outside.png", &rel_ctx).is_err());

        let _ = fs::remove_file(&tmp_png);
    }

    #[test]
    fn default_output_uses_and_creates_configured_output_dir() {
        let ws = tempfile::tempdir().unwrap();
        let out_parent = tempfile::tempdir().unwrap();
        let missing_out_dir = out_parent.path().join("nested").join("images");
        assert!(!missing_out_dir.exists());

        let src = make_png(ws.path(), "in.png", 16, 16);
        let mut ctx = ctx_for(ws.path());
        ctx.config.comfyui.output_dir = missing_out_dir.to_string_lossy().into_owned();

        let mut a = args(ImageAction::Resize);
        a.width = Some(8);
        let out = perform(&a, &src, None, &[], &ctx).unwrap();
        let saved = output_path_from(&out);

        assert!(missing_out_dir.is_dir());
        assert_eq!(saved.parent(), Some(missing_out_dir.as_path()));
        assert_eq!(
            saved.file_name().and_then(|n| n.to_str()),
            Some("in_resize.png")
        );
        assert_eq!(image::image_dimensions(&saved).unwrap(), (8, 8));

        // Repeating the same op does not overwrite; it appends `_2`.
        let out2 = perform(&a, &src, None, &[], &ctx).unwrap();
        let saved2 = output_path_from(&out2);
        assert_eq!(
            saved2.file_name().and_then(|n| n.to_str()),
            Some("in_resize_2.png")
        );
    }

    #[test]
    fn image_ops_registers_edited_output_with_lineage_and_resolves_handles() {
        let ws = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let src = make_png(ws.path(), "src.png", 32, 16);

        let reg = std::sync::Arc::new(crate::attachments::SessionImageRegistry::new().unwrap());
        reg.import_file(&src).unwrap(); // #1

        let mut ctx = ctx_for(ws.path());
        ctx.config.comfyui.output_dir = out_dir.path().to_string_lossy().into_owned();
        ctx.attachments = Some(std::sync::Arc::clone(&reg));

        // Resize `#1` -> registers `#2` (Edited, parent_id = Some(1)).
        let resize_args: ImageArgs = serde_json::from_value(serde_json::json!({
            "action": "resize",
            "image": "i#1",
            "width": 16,
            "height": 8
        }))
        .unwrap();
        let out1 = Tool::execute(resize_args, &ctx).unwrap();
        assert!(out1.contains("[i#2]"), "{out1}");
        let e2 = reg.get_by_id(2).unwrap();
        assert_eq!(e2.kind, crate::attachments::ImageKind::Edited);
        assert_eq!(e2.parent_id, Some(1));
        assert_eq!(e2.dimensions, (16, 8));

        // Flip `last_edited` -> registers `#3` (Edited, parent_id = Some(2)).
        let flip_args: ImageArgs = serde_json::from_value(serde_json::json!({
            "action": "flip",
            "image": "last_edited",
            "direction": "horizontal"
        }))
        .unwrap();
        let out2 = Tool::execute(flip_args, &ctx).unwrap();
        assert!(out2.contains("[i#3]"), "{out2}");
        let e3 = reg.get_by_id(3).unwrap();
        assert_eq!(e3.kind, crate::attachments::ImageKind::Edited);
        assert_eq!(e3.parent_id, Some(2));
    }

    #[test]
    fn alpha_matte_transparent_fill_replaces_alpha_channel() {
        let base = image::ImageBuffer::from_fn(2, 1, |x, _| {
            Rgba([if x == 0 { 255 } else { 10 }, 20, 30, 255])
        });
        let mask = image::GrayImage::from_raw(2, 1, vec![255, 0]).unwrap();
        let out = apply_alpha_matte(&base, &mask, Rgba([0, 0, 0, 0]));
        // Kept pixel: RGB preserved, alpha = 255. Removed pixel: RGB zeroed and alpha = 0.
        assert_eq!(out.get_pixel(0, 0), &Rgba([255, 20, 30, 255]));
        assert_eq!(out.get_pixel(1, 0), &Rgba([0, 0, 0, 0]));
    }

    #[test]
    fn alpha_matte_opaque_fill_composites_foreground_over_color() {
        let base = image::ImageBuffer::from_fn(2, 1, |x, _| {
            Rgba([if x == 0 { 255 } else { 0 }, 0, 0, 255])
        });
        let mask = image::GrayImage::from_raw(2, 1, vec![255, 0]).unwrap();
        // Fully-kept pixel over white fill stays pure foreground; fully-removed
        // pixel becomes the opaque fill color.
        let out = apply_alpha_matte(&base, &mask, Rgba([255, 255, 255, 255]));
        assert_eq!(out.get_pixel(0, 0), &Rgba([255, 0, 0, 255]));
        assert_eq!(out.get_pixel(1, 0), &Rgba([255, 255, 255, 255]));
    }

    #[test]
    fn alpha_matte_soft_values_blend_proportionally() {
        let base = image::ImageBuffer::from_pixel(1, 1, Rgba([0, 0, 0, 255]));
        let mask = image::GrayImage::from_raw(1, 1, vec![128]).unwrap();
        // 50% matte over white: result should be a mid-gray, not pure white.
        let out = apply_alpha_matte(&base, &mask, Rgba([255, 255, 255, 255]));
        let p = out.get_pixel(0, 0);
        assert!(
            (120..=135).contains(&p[0]),
            "expected mid-gray, got {:?}",
            p
        );
        assert_eq!(p[3], 255);
    }

    #[test]
    fn pad_fits_and_centers_on_colored_canvas() {
        let dir = tempfile::tempdir().unwrap();
        // 20x40 portrait image padded onto 100x40 landscape grey canvas:
        // stays 20x40, centered at x=40..60, grey margins at x=0..40 and 60..100.
        let src = dir.path().join("portrait.png");
        ImageBuffer::from_pixel(20, 40, Rgba([200u8, 10, 20, 255]))
            .save(&src)
            .unwrap();
        let mut a = args(ImageAction::Pad);
        a.image = src.to_string_lossy().into();
        a.width = Some(100);
        a.height = Some(40);
        a.background = "#808080".into();
        let out = Tool::execute(a, &ctx_for(dir.path())).unwrap();
        let img = image::open(output_path_from(&out)).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (100, 40));
        assert_eq!(img.get_pixel(0, 20), &Rgba([128, 128, 128, 255]));
        assert_eq!(img.get_pixel(50, 20), &Rgba([200, 10, 20, 255]));
        assert_eq!(img.get_pixel(99, 20), &Rgba([128, 128, 128, 255]));
    }

    #[test]
    fn pad_requires_width_and_height() {
        let dir = tempfile::tempdir().unwrap();
        let src = make_png(dir.path(), "a.png", 16, 16);
        let mut a = args(ImageAction::Pad);
        a.image = src.to_string_lossy().into();
        a.width = Some(64);
        assert!(Tool::execute(a, &ctx_for(dir.path())).is_err());
    }

    #[test]
    fn stitch_left_matches_height_and_inserts_white_spacing() {
        let dir = tempfile::tempdir().unwrap();
        // Sheet 80x40 (red), photo 10x20 (blue) stitched on the left with
        // match_size=true and spacing=8 white -> photo scales to 20x40, total
        // width = 20 + 8 + 80 = 108, height = 40.
        let sheet = dir.path().join("sheet.png");
        let photo = dir.path().join("photo.png");
        ImageBuffer::from_pixel(80, 40, Rgba([220u8, 0, 0, 255]))
            .save(&sheet)
            .unwrap();
        ImageBuffer::from_pixel(10, 20, Rgba([0u8, 0, 220, 255]))
            .save(&photo)
            .unwrap();

        let mut a = args(ImageAction::Stitch);
        a.image = sheet.to_string_lossy().into();
        a.stitch_images = vec![photo.to_string_lossy().into()];
        a.direction = "left".into();
        a.match_size = Some(true);
        a.spacing = Some(8);
        a.background = "white".into();

        let out = Tool::execute(a, &ctx_for(dir.path())).unwrap();
        let img = image::open(output_path_from(&out)).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (108, 40));
        assert_eq!(img.get_pixel(5, 20), &Rgba([0, 0, 220, 255]));
        assert_eq!(img.get_pixel(24, 20), &Rgba([255, 255, 255, 255]));
        assert_eq!(img.get_pixel(60, 20), &Rgba([220, 0, 0, 255]));
    }

    #[test]
    fn stitch_down_matches_width_for_closeups_under_sheet() {
        let dir = tempfile::tempdir().unwrap();
        // Sheet 100x50 (green), closeups 200x50 (yellow) stitched below with
        // match_size=true -> closeups scale to 100x25, total = 100x75.
        let sheet = dir.path().join("sheet.png");
        let closeups = dir.path().join("closeups.png");
        ImageBuffer::from_pixel(100, 50, Rgba([0u8, 200, 0, 255]))
            .save(&sheet)
            .unwrap();
        ImageBuffer::from_pixel(200, 50, Rgba([220u8, 220, 0, 255]))
            .save(&closeups)
            .unwrap();

        let mut a = args(ImageAction::Stitch);
        a.image = sheet.to_string_lossy().into();
        a.stitch_images = vec![closeups.to_string_lossy().into()];
        a.direction = "down".into();
        a.match_size = Some(true);

        let out = Tool::execute(a, &ctx_for(dir.path())).unwrap();
        let img = image::open(output_path_from(&out)).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (100, 75));
        assert_eq!(img.get_pixel(50, 25), &Rgba([0, 200, 0, 255]));
        assert_eq!(img.get_pixel(50, 62), &Rgba([220, 220, 0, 255]));
    }

    #[test]
    fn stitch_right_merges_four_tiles_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let colors: [Rgba<u8>; 4] = [
            Rgba([255, 0, 0, 255]),
            Rgba([0, 255, 0, 255]),
            Rgba([0, 0, 255, 255]),
            Rgba([255, 255, 0, 255]),
        ];
        let mut paths = Vec::new();
        for (i, c) in colors.iter().enumerate() {
            let p = dir.path().join(format!("tile_{i}.png"));
            ImageBuffer::from_pixel(16, 32, *c).save(&p).unwrap();
            paths.push(p);
        }

        let mut a = args(ImageAction::Stitch);
        a.image = paths[0].to_string_lossy().into();
        a.stitch_images = paths[1..]
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        a.direction = "right".into();
        a.match_size = Some(false);

        let out = Tool::execute(a, &ctx_for(dir.path())).unwrap();
        let img = image::open(output_path_from(&out)).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (64, 32));
        for (i, c) in colors.iter().enumerate() {
            assert_eq!(img.get_pixel((i as u32) * 16 + 8, 16), c);
        }
    }
}
