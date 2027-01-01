//! Post-processing and pixel operations for SAM 2.1 segmentation masks:
//! morphological dilate/erode, Gaussian feathering, inversion, RGBA cutouts
//! (with optional tight crop / solid background), masked Gaussian/pixelate
//! blur, and TUI verification overlay previews.

use super::sam::{PromptBox, PromptPoint};
use anyhow::{Result, bail};
use image::{
    DynamicImage, GrayImage, Luma, Rgba, RgbaImage,
    imageops::{self, FilterType},
};

/// Mask summary statistics in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskStats {
    pub foreground_pixels: u64,
    pub total_pixels: u64,
    pub coverage_pct: f32,
    /// Tight `[x1, y1, x2, y2]` bounding box (x2/y2 exclusive) of pixels with
    /// mask value `> 0`, or `None` if the mask is completely empty.
    pub tight_bbox: Option<[u32; 4]>,
}

/// Compute pixel count, coverage percentage, and tight bounding box of a mask.
pub fn compute_mask_stats(mask: &GrayImage) -> MaskStats {
    let w = mask.width();
    let h = mask.height();
    let total = u64::from(w) * u64::from(h);
    let mut fg = 0u64;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    for (x, y, Luma([v])) in mask.enumerate_pixels() {
        if *v > 0 {
            fg += 1;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }

    let coverage_pct = if total == 0 {
        0.0
    } else {
        (fg as f64 / total as f64 * 100.0) as f32
    };
    let tight_bbox = if fg > 0 {
        Some([min_x, min_y, max_x + 1, max_y + 1])
    } else {
        None
    };

    MaskStats {
        foreground_pixels: fg,
        total_pixels: total,
        coverage_pct,
        tight_bbox,
    }
}

/// Apply optional morphological dilate (`> 0`) / erode (`< 0`), Gaussian
/// feathering (`sigma > 0`), and inversion to a grayscale mask.
pub fn refine_mask(
    mask: &GrayImage,
    dilate_px: i32,
    feather_sigma: f32,
    invert: bool,
) -> GrayImage {
    let mut out = if dilate_px > 0 {
        morph_filter(mask, dilate_px.min(128) as usize, true)
    } else if dilate_px < 0 {
        morph_filter(mask, (-dilate_px).min(128) as usize, false)
    } else {
        mask.clone()
    };

    if feather_sigma > 0.0 && feather_sigma.is_finite() {
        let sigma = feather_sigma.clamp(0.1, 64.0);
        out = imageops::blur(&out, sigma);
    }

    if invert {
        for px in out.as_flat_samples_mut().samples {
            *px = 255u8.saturating_sub(*px);
        }
    }

    out
}

/// Fast separable morphological max (dilation) or min (erosion) filter with
/// radius `r` pixels.
fn morph_filter(src: &GrayImage, radius: usize, dilate: bool) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    if w == 0 || h == 0 || radius == 0 {
        return src.clone();
    }

    let raw = src.as_raw();
    let mut horiz = vec![0u8; w * h];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut acc = raw[row + x0];
            if dilate {
                for xi in (x0 + 1)..=x1 {
                    acc = acc.max(raw[row + xi]);
                }
            } else {
                for xi in (x0 + 1)..=x1 {
                    acc = acc.min(raw[row + xi]);
                }
            }
            horiz[row + x] = acc;
        }
    }

    let mut out = vec![0u8; w * h];
    for x in 0..w {
        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(h - 1);
            let mut acc = horiz[y0 * w + x];
            if dilate {
                for yi in (y0 + 1)..=y1 {
                    acc = acc.max(horiz[yi * w + x]);
                }
            } else {
                for yi in (y0 + 1)..=y1 {
                    acc = acc.min(horiz[yi * w + x]);
                }
            }
            out[y * w + x] = acc;
        }
    }

    GrayImage::from_raw(src.width(), src.height(), out)
        .unwrap_or_else(|| GrayImage::new(src.width(), src.height()))
}

/// Parse `"transparent"` (returns `Ok(None)`) or a hex color (`#rgb`, `#rrggbb`, `#rrggbbaa`).
pub fn parse_background_color(raw: &str) -> Result<Option<Rgba<u8>>> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("transparent") || s.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    let hex = s.strip_prefix('#').unwrap_or(s);
    let parse_byte = |slice: &str| -> Result<u8> {
        u8::from_str_radix(slice, 16)
            .map_err(|_| anyhow::anyhow!("Invalid hex color '{raw}'; expected `#rgb`, `#rrggbb`, `#rrggbbaa`, or `transparent`."))
    };
    let rgba = match hex.len() {
        3 => {
            let r = parse_byte(&hex[0..1])? * 17;
            let g = parse_byte(&hex[1..2])? * 17;
            let b = parse_byte(&hex[2..3])? * 17;
            Rgba([r, g, b, 255])
        }
        6 => {
            let r = parse_byte(&hex[0..2])?;
            let g = parse_byte(&hex[2..4])?;
            let b = parse_byte(&hex[4..6])?;
            Rgba([r, g, b, 255])
        }
        8 => {
            let r = parse_byte(&hex[0..2])?;
            let g = parse_byte(&hex[2..4])?;
            let b = parse_byte(&hex[4..6])?;
            let a = parse_byte(&hex[6..8])?;
            Rgba([r, g, b, a])
        }
        _ => bail!(
            "Invalid background color '{raw}'; expected `transparent`, `#rgb`, `#rrggbb`, or `#rrggbbaa`."
        ),
    };
    Ok(Some(rgba))
}

/// Apply `mask` as an alpha matte onto `img`, optionally compositing over a
/// solid `background` color and/or tightly cropping to the mask's bounding box
/// with `padding` pixels of margin.
pub fn apply_cutout(
    img: &DynamicImage,
    mask: &GrayImage,
    background: Option<Rgba<u8>>,
    tight_crop: bool,
    padding: u32,
) -> Result<(RgbaImage, Option<[u32; 4]>)> {
    let mut rgba = img.to_rgba8();
    let w = rgba.width();
    let h = rgba.height();
    if mask.width() != w || mask.height() != h {
        bail!(
            "Mask dimensions ({}x{}) do not match image dimensions ({w}x{h}).",
            mask.width(),
            mask.height()
        );
    }

    for (px, Luma([m])) in rgba.pixels_mut().zip(mask.pixels()) {
        let fg_a = ((u16::from(px[3]) * u16::from(*m) + 127) / 255) as u8;
        match background {
            Some(bg) => {
                let a = f32::from(fg_a) / 255.0;
                let inv = 1.0 - a;
                px[0] = (f32::from(px[0]) * a + f32::from(bg[0]) * inv)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                px[1] = (f32::from(px[1]) * a + f32::from(bg[1]) * inv)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                px[2] = (f32::from(px[2]) * a + f32::from(bg[2]) * inv)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                px[3] = bg[3].max(fg_a);
            }
            None => {
                if fg_a == 0 {
                    px[0] = 0;
                    px[1] = 0;
                    px[2] = 0;
                }
                px[3] = fg_a;
            }
        }
    }

    if !tight_crop {
        return Ok((rgba, None));
    }

    let stats = compute_mask_stats(mask);
    let Some([x1, y1, x2, y2]) = stats.tight_bbox else {
        bail!("Cannot tightly crop cutout because the resulting mask is completely empty.");
    };
    let cx1 = x1.saturating_sub(padding);
    let cy1 = y1.saturating_sub(padding);
    let cx2 = x2.saturating_add(padding).min(w);
    let cy2 = y2.saturating_add(padding).min(h);
    let cw = cx2.saturating_sub(cx1).max(1);
    let ch = cy2.saturating_sub(cy1).max(1);
    let cropped = imageops::crop_imm(&rgba, cx1, cy1, cw, ch).to_image();
    Ok((cropped, Some([cx1, cy1, cx1 + cw, cy1 + ch])))
}

/// Blur / redaction mode for `segment blur`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentBlurMode {
    Gaussian,
    Pixelate,
}

impl SegmentBlurMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "gaussian" | "blur" => Ok(Self::Gaussian),
            "pixelate" | "pixel" | "mosaic" => Ok(Self::Pixelate),
            other => bail!("Invalid blur mode '{other}'; expected `gaussian` or `pixelate`."),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Pixelate => "pixelate",
        }
    }
}

/// Blur or pixelate only the pixels selected by `mask` (smoothly blended by
/// mask alpha so feathered edges transition cleanly and unmasked pixels stay
/// untouched).
pub fn apply_masked_blur(
    img: &DynamicImage,
    mask: &GrayImage,
    mode: SegmentBlurMode,
    strength: Option<f32>,
) -> Result<RgbaImage> {
    let mut canvas = img.to_rgba8();
    let w = canvas.width();
    let h = canvas.height();
    if mask.width() != w || mask.height() != h {
        bail!(
            "Mask dimensions ({}x{}) do not match image dimensions ({w}x{h}).",
            mask.width(),
            mask.height()
        );
    }

    let stats = compute_mask_stats(mask);
    let Some([x1, y1, x2, y2]) = stats.tight_bbox else {
        return Ok(canvas);
    };

    let region_min_dim = (x2 - x1).min(y2 - y1).max(1) as f32;

    let (rx1, ry1, rw, rh, blurred_patch) = match mode {
        SegmentBlurMode::Gaussian => {
            let sigma = strength
                .unwrap_or_else(|| (region_min_dim / 10.0).clamp(4.0, 24.0))
                .clamp(0.5, 64.0);
            let margin = (sigma * 3.0).ceil() as u32;
            let rx1 = x1.saturating_sub(margin);
            let ry1 = y1.saturating_sub(margin);
            let rx2 = x2.saturating_add(margin).min(w);
            let ry2 = y2.saturating_add(margin).min(h);
            let rw = rx2.saturating_sub(rx1).max(1);
            let rh = ry2.saturating_sub(ry1).max(1);
            let patch = imageops::crop_imm(&canvas, rx1, ry1, rw, rh).to_image();
            let blurred = imageops::blur(&patch, sigma);
            (rx1, ry1, rw, rh, blurred)
        }
        SegmentBlurMode::Pixelate => {
            let block = strength
                .unwrap_or_else(|| (region_min_dim / 12.0).clamp(6.0, 32.0))
                .round()
                .clamp(2.0, 128.0) as u32;
            let rw = (x2 - x1).max(1);
            let rh = (y2 - y1).max(1);
            let patch = imageops::crop_imm(&canvas, x1, y1, rw, rh).to_image();
            let small_w = (rw / block).max(1);
            let small_h = (rh / block).max(1);
            let down = imageops::resize(&patch, small_w, small_h, FilterType::Triangle);
            let mosaic = imageops::resize(&down, rw, rh, FilterType::Nearest);
            (x1, y1, rw, rh, mosaic)
        }
    };

    for py in 0..rh {
        let gy = ry1 + py;
        for px in 0..rw {
            let gx = rx1 + px;
            let m = mask.get_pixel(gx, gy)[0];
            if m == 0 {
                continue;
            }
            let src = *canvas.get_pixel(gx, gy);
            let dst = *blurred_patch.get_pixel(px, py);
            if m == 255 {
                canvas.put_pixel(gx, gy, dst);
            } else {
                let a = f32::from(m) / 255.0;
                let inv = 1.0 - a;
                canvas.put_pixel(
                    gx,
                    gy,
                    Rgba([
                        (f32::from(dst[0]) * a + f32::from(src[0]) * inv).round() as u8,
                        (f32::from(dst[1]) * a + f32::from(src[1]) * inv).round() as u8,
                        (f32::from(dst[2]) * a + f32::from(src[2]) * inv).round() as u8,
                        src[3],
                    ]),
                );
            }
        }
    }

    Ok(canvas)
}

/// Render a TUI-friendly verification overlay: translucent cyan tint on masked
/// pixels, crisp bright contour along mask boundaries, amber prompt box, and
/// green/red positive/negative prompt points.
pub fn render_preview(
    img: &DynamicImage,
    mask: &GrayImage,
    prompt_box: Option<PromptBox>,
    prompt_points: &[PromptPoint],
) -> Result<RgbaImage> {
    let mut out = img.to_rgba8();
    let w = out.width();
    let h = out.height();
    if mask.width() != w || mask.height() != h {
        bail!(
            "Mask dimensions ({}x{}) do not match image dimensions ({w}x{h}).",
            mask.width(),
            mask.height()
        );
    }

    let tint = [0.0f32, 210.0, 255.0];
    let tint_alpha = 0.42f32;
    let contour_color = Rgba([0, 255, 255, 255]);

    for y in 0..h {
        for x in 0..w {
            let m = mask.get_pixel(x, y)[0];
            if m == 0 {
                continue;
            }
            let is_boundary = m >= 128 && is_mask_boundary(mask, x, y, w, h);
            if is_boundary {
                out.put_pixel(x, y, contour_color);
            } else {
                let a = (f32::from(m) / 255.0) * tint_alpha;
                let inv = 1.0 - a;
                let px = out.get_pixel_mut(x, y);
                px[0] = (tint[0] * a + f32::from(px[0]) * inv).round() as u8;
                px[1] = (tint[1] * a + f32::from(px[1]) * inv).round() as u8;
                px[2] = (tint[2] * a + f32::from(px[2]) * inv).round() as u8;
            }
        }
    }

    let thickness = ((w.min(h) as i32) / 300).clamp(2, 5);
    if let Some(b) = prompt_box {
        draw_rect_outline(
            &mut out,
            b.x1.round() as i32,
            b.y1.round() as i32,
            b.x2.round() as i32,
            b.y2.round() as i32,
            thickness,
            Rgba([255, 200, 0, 255]),
        );
    }

    let radius = ((w.min(h) as i32) / 140).clamp(4, 10);
    for pt in prompt_points {
        let cx = pt.x.round() as i32;
        let cy = pt.y.round() as i32;
        draw_filled_circle(&mut out, cx, cy, radius + 2, Rgba([0, 0, 0, 255]));
        let color = if pt.positive {
            Rgba([40, 240, 90, 255])
        } else {
            Rgba([255, 60, 60, 255])
        };
        draw_filled_circle(&mut out, cx, cy, radius, color);
    }

    Ok(out)
}

fn is_mask_boundary(mask: &GrayImage, x: u32, y: u32, w: u32, h: u32) -> bool {
    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
        return true;
    }
    mask.get_pixel(x - 1, y)[0] < 128
        || mask.get_pixel(x + 1, y)[0] < 128
        || mask.get_pixel(x, y - 1)[0] < 128
        || mask.get_pixel(x, y + 1)[0] < 128
}

fn draw_rect_outline(
    img: &mut RgbaImage,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    thickness: i32,
    color: Rgba<u8>,
) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let t = thickness.max(1);
    let fill = |img: &mut RgbaImage, rx: i32, ry: i32, rw: i32, rh: i32| {
        let sx = rx.max(0);
        let sy = ry.max(0);
        let ex = (rx + rw).min(w);
        let ey = (ry + rh).min(h);
        for py in sy..ey {
            for px in sx..ex {
                img.put_pixel(px as u32, py as u32, color);
            }
        }
    };
    fill(img, x1, y1, (x2 - x1).max(0), t);
    fill(img, x1, y2 - t, (x2 - x1).max(0), t);
    fill(img, x1, y1, t, (y2 - y1).max(0));
    fill(img, x2 - t, y1, t, (y2 - y1).max(0));
}

fn draw_filled_circle(img: &mut RgbaImage, cx: i32, cy: i32, radius: i32, color: Rgba<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let r = radius.max(1);
    let r2 = r * r;
    for dy in -r..=r {
        let py = cy + dy;
        if py < 0 || py >= h {
            continue;
        }
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                let px = cx + dx;
                if px >= 0 && px < w {
                    img.put_pixel(px as u32, py as u32, color);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn apply_cutout_zeroes_rgb_where_alpha_is_zero() {
        let img = DynamicImage::ImageRgba8(RgbaImage::from_fn(2, 1, |x, _| {
            if x == 0 {
                Rgba([100, 150, 200, 255])
            } else {
                Rgba([210, 120, 60, 255])
            }
        }));
        let mask = GrayImage::from_raw(2, 1, vec![255, 0]).unwrap();
        let (out, crop) = apply_cutout(&img, &mask, None, false, 0).unwrap();
        assert!(crop.is_none());
        assert_eq!(out.get_pixel(0, 0), &Rgba([100, 150, 200, 255]));
        assert_eq!(out.get_pixel(1, 0), &Rgba([0, 0, 0, 0]));
    }
}
