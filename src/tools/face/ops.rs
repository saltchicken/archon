//! Face-aware image operations: smart portrait cropping, blur/pixelate
//! redaction, and annotated detection previews.

use super::{
    align::{extract_aligned_crop, eye_roll_radians},
    detector::FaceDetection,
    embedder::{EmbeddedFace, centroid_embedding, cosine_similarity},
};
use anyhow::{Result, bail};
use image::{
    DynamicImage, GenericImageView, Rgba, RgbaImage,
    imageops::{self, FilterType},
};

/// Which detected face(s) an action applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaceSelector {
    /// Largest face by bounding-box area (index `0` after primary-first sort).
    Largest,
    /// Every detected face.
    All,
    /// Specific 0-based face indices (deduplicated, preserving order).
    Indices(Vec<usize>),
}

impl FaceSelector {
    pub fn parse(raw: &str, default_all: bool) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(if default_all {
                Self::All
            } else {
                Self::Largest
            });
        }
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "largest" | "primary" | "main" => Ok(Self::Largest),
            "all" | "*" => Ok(Self::All),
            _ => {
                let mut indices = Vec::new();
                for part in lower.split(',') {
                    let p = part.trim().trim_start_matches('#');
                    if p.is_empty() {
                        continue;
                    }
                    let idx: usize = p.parse().map_err(|_| {
                        anyhow::anyhow!(
                            "Invalid `face` selector '{trimmed}'. Use `largest`, `all`, or 0-based index(es) like `0` or `0,2`."
                        )
                    })?;
                    if !indices.contains(&idx) {
                        indices.push(idx);
                    }
                }
                if indices.is_empty() {
                    bail!(
                        "Invalid `face` selector '{trimmed}'. Use `largest`, `all`, or 0-based index(es) like `0` or `0,2`."
                    );
                }
                Ok(Self::Indices(indices))
            }
        }
    }

    /// Resolve the selector into concrete 0-based indices into `faces`.
    pub fn resolve(&self, faces: &[FaceDetection]) -> Result<Vec<usize>> {
        if faces.is_empty() {
            bail!("No faces detected in image.");
        }
        match self {
            Self::Largest => Ok(vec![0]),
            Self::All => Ok((0..faces.len()).collect()),
            Self::Indices(ids) => {
                for &id in ids {
                    if id >= faces.len() {
                        bail!(
                            "Face index {id} is out of range (detected {} face(s), valid indices 0..{}).",
                            faces.len(),
                            faces.len() - 1
                        );
                    }
                }
                Ok(ids.clone())
            }
        }
    }
}

/// Parse an aspect ratio string such as `"1:1"`, `"3:4"`, `"16:9"`, `"4/5"`.
pub fn parse_aspect_ratio(raw: &str) -> Result<Option<(u32, u32)>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let sep = if trimmed.contains(':') {
        ':'
    } else if trimmed.contains('/') {
        '/'
    } else {
        bail!(
            "Invalid `aspect_ratio` '{trimmed}'. Use W:H format such as `1:1`, `3:4`, or `16:9`."
        );
    };
    let Some((lhs, rhs)) = trimmed.split_once(sep) else {
        bail!(
            "Invalid `aspect_ratio` '{trimmed}'. Use W:H format such as `1:1`, `3:4`, or `16:9`."
        );
    };
    let w: u32 = lhs.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid `aspect_ratio` width in '{trimmed}'. Expected positive integer.")
    })?;
    let h: u32 = rhs.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid `aspect_ratio` height in '{trimmed}'. Expected positive integer.")
    })?;
    if w == 0 || h == 0 {
        bail!("`aspect_ratio` dimensions must be positive (got '{trimmed}').");
    }
    Ok(Some((w, h)))
}

// ── Smart portrait crop ──────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct PortraitCropParams {
    pub padding: f32,
    pub headroom: f32,
    pub aspect_ratio: Option<(u32, u32)>,
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub align: bool,
}

/// Compute a face-centered portrait crop rectangle inside `(img_w, img_h)`.
///
/// Expands the raw tight face bbox by `padding` (default `2.2` so hair, chin,
/// and neck fit naturally), shifts slightly upward by `headroom * face_h` so
/// hair isn't clipped, fits the target aspect ratio, and clamps safely inside
/// the image without distorting the requested aspect ratio.
pub fn compute_portrait_crop(
    face: &FaceDetection,
    img_w: u32,
    img_h: u32,
    params: &PortraitCropParams,
) -> CropRect {
    let padding = if params.padding.is_finite() {
        params.padding.clamp(0.5, 10.0)
    } else {
        2.2
    };
    let headroom = if params.headroom.is_finite() {
        params.headroom.clamp(-1.0, 1.0)
    } else {
        0.15
    };

    let fw = face.width().max(1.0);
    let fh = face.height().max(1.0);
    let cx = (face.bbox[0] + face.bbox[2]) * 0.5;
    let cy = (face.bbox[1] + face.bbox[3]) * 0.5 - headroom * fh;

    // Determine target aspect ratio (explicit `aspect_ratio`, else `width:height`, else 1:1 square).
    let ratio: f32 = if let Some((rw, rh)) = params.aspect_ratio {
        rw as f32 / rh as f32
    } else if let (Some(tw), Some(th)) = (params.target_width, params.target_height) {
        if tw > 0 && th > 0 {
            tw as f32 / th as f32
        } else {
            1.0
        }
    } else {
        1.0
    };

    let base = fw.max(fh) * padding;
    let (mut crop_w, mut crop_h) = if ratio >= 1.0 {
        (base * ratio, base)
    } else {
        (base, base / ratio)
    };

    // Scale down proportionally if the crop exceeds the source image dimensions.
    let iw = img_w as f32;
    let ih = img_h as f32;
    let fit_scale = (iw / crop_w).min(ih / crop_h).min(1.0);
    crop_w *= fit_scale;
    crop_h *= fit_scale;

    let cw = (crop_w.round() as u32).clamp(1, img_w);
    let ch = (crop_h.round() as u32).clamp(1, img_h);

    let max_x = img_w.saturating_sub(cw) as f32;
    let max_y = img_h.saturating_sub(ch) as f32;
    let left = (cx - cw as f32 * 0.5).clamp(0.0, max_x).round() as u32;
    let top = (cy - ch as f32 * 0.5).clamp(0.0, max_y).round() as u32;

    CropRect {
        x: left.min(img_w.saturating_sub(cw)),
        y: top.min(img_h.saturating_sub(ch)),
        width: cw,
        height: ch,
    }
}

/// Perform a face-aware portrait crop (with optional eye-level alignment and
/// optional final `Lanczos3` resize).
pub fn crop_face(
    img: &DynamicImage,
    face: &FaceDetection,
    params: &PortraitCropParams,
) -> Result<(DynamicImage, CropRect, Option<f32>)> {
    let (img_w, img_h) = img.dimensions();
    let rect = compute_portrait_crop(face, img_w, img_h, params);

    let (cropped, roll_deg) = if params.align
        && let Some(lms) = face.landmarks.as_ref()
    {
        let roll_rad = eye_roll_radians(lms);
        let rgba = img.to_rgba8();
        let center_x = rect.x as f32 + rect.width as f32 * 0.5;
        let center_y = rect.y as f32 + rect.height as f32 * 0.5;
        let warped =
            extract_aligned_crop(&rgba, center_x, center_y, rect.width, rect.height, roll_rad)?;
        (
            DynamicImage::ImageRgba8(warped),
            Some(roll_rad.to_degrees()),
        )
    } else {
        (img.crop_imm(rect.x, rect.y, rect.width, rect.height), None)
    };

    let resized = match (params.target_width, params.target_height) {
        (Some(0), _) | (_, Some(0)) => bail!("Target `width` and `height` must be positive."),
        (Some(tw), Some(th)) => {
            DynamicImage::ImageRgba8(imageops::resize(&cropped, tw, th, FilterType::Lanczos3))
        }
        (Some(tw), None) => {
            let (cw, ch) = cropped.dimensions();
            let th = ((f64::from(ch) * f64::from(tw)) / f64::from(cw))
                .round()
                .max(1.0) as u32;
            DynamicImage::ImageRgba8(imageops::resize(&cropped, tw, th, FilterType::Lanczos3))
        }
        (None, Some(th)) => {
            let (cw, ch) = cropped.dimensions();
            let tw = ((f64::from(cw) * f64::from(th)) / f64::from(ch))
                .round()
                .max(1.0) as u32;
            DynamicImage::ImageRgba8(imageops::resize(&cropped, tw, th, FilterType::Lanczos3))
        }
        (None, None) => cropped,
    };

    Ok((resized, rect, roll_deg))
}

// ── Blur / pixelate redaction ────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlurMode {
    Gaussian,
    Pixelate,
}

impl BlurMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "gaussian" | "blur" => Ok(Self::Gaussian),
            "pixelate" | "mosaic" | "pixel" => Ok(Self::Pixelate),
            other => bail!("Unknown `blur_mode` '{other}'. Use `gaussian` or `pixelate`."),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Pixelate => "pixelate",
        }
    }
}

fn padded_face_rect(face: &FaceDetection, padding: f32, img_w: u32, img_h: u32) -> CropRect {
    let pad = if padding.is_finite() {
        padding.clamp(0.5, 5.0)
    } else {
        1.0
    };
    let cx = (face.bbox[0] + face.bbox[2]) * 0.5;
    let cy = (face.bbox[1] + face.bbox[3]) * 0.5;
    let half_w = face.width() * 0.5 * pad;
    let half_h = face.height() * 0.5 * pad;

    let x1 = (cx - half_w)
        .floor()
        .clamp(0.0, img_w.saturating_sub(1) as f32) as u32;
    let y1 = (cy - half_h)
        .floor()
        .clamp(0.0, img_h.saturating_sub(1) as f32) as u32;
    let x2 = (cx + half_w).ceil().clamp((x1 + 1) as f32, img_w as f32) as u32;
    let y2 = (cy + half_h).ceil().clamp((y1 + 1) as f32, img_h as f32) as u32;

    CropRect {
        x: x1,
        y: y1,
        width: x2.saturating_sub(x1).max(1),
        height: y2.saturating_sub(y1).max(1),
    }
}

/// Redact selected faces in-place on an `RgbaImage` via Gaussian blur or pixelation.
pub fn blur_faces(
    canvas: &mut RgbaImage,
    faces: &[FaceDetection],
    indices: &[usize],
    mode: BlurMode,
    padding: f32,
    strength: Option<f32>,
) {
    let (img_w, img_h) = canvas.dimensions();
    if img_w == 0 || img_h == 0 {
        return;
    }

    for &idx in indices {
        let Some(face) = faces.get(idx) else {
            continue;
        };
        let rect = padded_face_rect(face, padding, img_w, img_h);
        let min_side = rect.width.min(rect.height) as f32;

        match mode {
            BlurMode::Gaussian => {
                let sigma = strength
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| (min_side / 6.0).clamp(4.0, 40.0))
                    .clamp(0.5, 100.0);
                // Expand sampling margin so Gaussian kernel doesn't darken border edges.
                let margin = (sigma * 2.0).ceil() as u32;
                let sx = rect.x.saturating_sub(margin);
                let sy = rect.y.saturating_sub(margin);
                let ex = (rect.x + rect.width + margin).min(img_w);
                let ey = (rect.y + rect.height + margin).min(img_h);
                let sw = ex - sx;
                let sh = ey - sy;

                let patch = imageops::crop_imm(canvas, sx, sy, sw, sh).to_image();
                let blurred = imageops::blur(&patch, sigma);

                let off_x = rect.x - sx;
                let off_y = rect.y - sy;
                for dy in 0..rect.height {
                    for dx in 0..rect.width {
                        let px = *blurred.get_pixel(off_x + dx, off_y + dy);
                        canvas.put_pixel(rect.x + dx, rect.y + dy, px);
                    }
                }
            }
            BlurMode::Pixelate => {
                let block = strength
                    .filter(|v| v.is_finite() && *v >= 2.0)
                    .map(|v| v.round() as u32)
                    .unwrap_or_else(|| ((min_side / 10.0).round() as u32).clamp(4, 48))
                    .clamp(2, rect.width.max(rect.height).max(2));

                let mut by = rect.y;
                while by < rect.y + rect.height {
                    let bh = block.min(rect.y + rect.height - by);
                    let mut bx = rect.x;
                    while bx < rect.x + rect.width {
                        let bw = block.min(rect.x + rect.width - bx);
                        let mut sum = [0u64; 4];
                        let count = u64::from(bw) * u64::from(bh);
                        for y in by..(by + bh) {
                            for x in bx..(bx + bw) {
                                let p = canvas.get_pixel(x, y).0;
                                for c in 0..4 {
                                    sum[c] += u64::from(p[c]);
                                }
                            }
                        }
                        let avg = Rgba([
                            (sum[0] / count) as u8,
                            (sum[1] / count) as u8,
                            (sum[2] / count) as u8,
                            (sum[3] / count) as u8,
                        ]);
                        for y in by..(by + bh) {
                            for x in bx..(bx + bw) {
                                canvas.put_pixel(x, y, avg);
                            }
                        }
                        bx += bw;
                    }
                    by += bh;
                }
            }
        }
    }
}

// ── Annotated preview rendering ──────────────────────────────────────────────

/// Tiny 5×7 monochrome bitmap glyphs for digits `0`–`9` (used for index tags).
const DIGIT_GLYPHS: [[u8; 7]; 10] = [
    [
        0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
    ], // 0
    [
        0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
    ], // 1
    [
        0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
    ], // 2
    [
        0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
    ], // 3
    [
        0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
    ], // 4
    [
        0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
    ], // 5
    [
        0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
    ], // 6
    [
        0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
    ], // 7
    [
        0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
    ], // 8
    [
        0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
    ], // 9
];

fn fill_rect(img: &mut RgbaImage, x: i32, y: i32, w: i32, h: i32, color: Rgba<u8>) {
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    let x0 = x.max(0).min(iw);
    let y0 = y.max(0).min(ih);
    let x1 = (x + w).max(0).min(iw);
    let y1 = (y + h).max(0).min(ih);
    for py in y0..y1 {
        for px in x0..x1 {
            img.put_pixel(px as u32, py as u32, color);
        }
    }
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
    let w = (x2 - x1).max(1);
    let h = (y2 - y1).max(1);
    fill_rect(img, x1, y1, w, thickness, color);
    fill_rect(img, x1, y2 - thickness, w, thickness, color);
    fill_rect(img, x1, y1, thickness, h, color);
    fill_rect(img, x2 - thickness, y1, thickness, h, color);
}

fn draw_filled_circle(img: &mut RgbaImage, cx: i32, cy: i32, radius: i32, color: Rgba<u8>) {
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    let r2 = radius * radius;
    for dy in -radius..=radius {
        let py = cy + dy;
        if py < 0 || py >= ih {
            continue;
        }
        for dx in -radius..=radius {
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let px = cx + dx;
            if px >= 0 && px < iw {
                img.put_pixel(px as u32, py as u32, color);
            }
        }
    }
}

fn draw_index_badge(
    img: &mut RgbaImage,
    x: i32,
    y: i32,
    index: usize,
    scale: i32,
    bg: Rgba<u8>,
    fg: Rgba<u8>,
) {
    let label = index.to_string();
    let pad = 2 * scale;
    let glyph_w = 5 * scale;
    let glyph_h = 7 * scale;
    let gap = scale;
    let n = label.len() as i32;
    let badge_w = pad * 2 + n * glyph_w + (n - 1).max(0) * gap;
    let badge_h = pad * 2 + glyph_h;

    let bx = x.clamp(0, (img.width() as i32 - badge_w).max(0));
    let by = if y >= badge_h {
        y - badge_h
    } else {
        y.clamp(0, (img.height() as i32 - badge_h).max(0))
    };

    fill_rect(img, bx, by, badge_w, badge_h, bg);

    for (di, ch) in label.bytes().enumerate() {
        let digit = (ch.saturating_sub(b'0') as usize).min(9);
        let glyph = DIGIT_GLYPHS[digit];
        let gx = bx + pad + di as i32 * (glyph_w + gap);
        let gy = by + pad;
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    fill_rect(
                        img,
                        gx + col * scale,
                        gy + row as i32 * scale,
                        scale,
                        scale,
                        fg,
                    );
                }
            }
        }
    }
}

/// Render bounding boxes, face index tags, and color-coded 5-point landmarks
/// onto a copy of `img`.
pub fn annotate_faces(img: &DynamicImage, faces: &[FaceDetection]) -> RgbaImage {
    let mut canvas = img.to_rgba8();
    let min_dim = canvas.width().min(canvas.height());
    let thickness = ((min_dim / 260) as i32).clamp(2, 6);
    let dot_radius = ((min_dim / 220) as i32).clamp(2, 7);
    let badge_scale = ((min_dim / 400) as i32).clamp(1, 3);

    let box_color = Rgba([0, 230, 118, 255]); // bright green
    let badge_fg = Rgba([16, 16, 16, 255]);
    let landmark_colors = [
        Rgba([0, 229, 255, 255]),  // left eye (cyan)
        Rgba([0, 229, 255, 255]),  // right eye (cyan)
        Rgba([255, 234, 0, 255]),  // nose (yellow)
        Rgba([255, 64, 129, 255]), // left mouth (magenta)
        Rgba([255, 64, 129, 255]), // right mouth (magenta)
    ];

    for (idx, face) in faces.iter().enumerate() {
        let x1 = face.bbox[0].round() as i32;
        let y1 = face.bbox[1].round() as i32;
        let x2 = face.bbox[2].round() as i32;
        let y2 = face.bbox[3].round() as i32;

        draw_rect_outline(&mut canvas, x1, y1, x2, y2, thickness, box_color);
        draw_index_badge(&mut canvas, x1, y1, idx, badge_scale, box_color, badge_fg);

        if let Some(lms) = face.landmarks.as_ref() {
            for (pt, &color) in lms.iter().zip(landmark_colors.iter()) {
                draw_filled_circle(
                    &mut canvas,
                    pt[0].round() as i32,
                    pt[1].round() as i32,
                    dot_radius,
                    color,
                );
            }
        }
    }

    canvas
}

// ── Identity comparison, ranking, and UPGMA clustering (Phase 2) ─────────────

/// Result of comparing a candidate image's faces against a reference embedding.
#[derive(Debug, Clone)]
pub struct CandidateMatch {
    pub label: String,
    pub face_count: usize,
    /// `(best_face_index, best_similarity, detection_score)` when at least one face was detected.
    pub best_match: Option<(usize, f32, f32)>,
}

/// Score every detected face in a candidate image against `ref_embedding` and
/// return the best matching face (if any).
pub fn best_face_match(
    label: String,
    faces: &[EmbeddedFace],
    ref_embedding: &[f32],
) -> CandidateMatch {
    let mut best: Option<(usize, f32, f32)> = None;
    for (idx, f) in faces.iter().enumerate() {
        let sim = cosine_similarity(ref_embedding, &f.embedding);
        let replace = match best {
            None => true,
            Some((_, best_sim, best_score)) => {
                sim > best_sim || ((sim - best_sim).abs() < 1e-6 && f.detection.score > best_score)
            }
        };
        if replace {
            best = Some((idx, sim, f.detection.score));
        }
    }
    CandidateMatch {
        label,
        face_count: faces.len(),
        best_match: best,
    }
}

/// A single face entry supplied to [`cluster_face_embeddings`].
#[derive(Debug, Clone)]
pub struct ClusterFaceItem {
    pub label: String,
    pub face_index: usize,
    pub face_count_in_image: usize,
    pub score: f32,
    pub embedding: Vec<f32>,
}

/// One member inside a resulting identity cluster.
#[derive(Debug, Clone)]
pub struct ClusterMember {
    pub item_index: usize,
    pub similarity_to_centroid: f32,
}

/// A cluster of faces sharing the same identity.
#[derive(Debug, Clone)]
pub struct IdentityCluster {
    pub members: Vec<ClusterMember>,
    pub mean_pairwise_similarity: f32,
}

/// Average-linkage agglomerative clustering (UPGMA) over L2-normalized face
/// embeddings. Merges the most similar pair of clusters while their average
/// pairwise cosine similarity is `>= threshold`, preventing single-link chaining.
///
/// Returned clusters are ordered deterministically by size descending, then
/// mean intra-cluster similarity descending, then earliest member label.
pub fn cluster_face_embeddings(items: &[ClusterFaceItem], threshold: f32) -> Vec<IdentityCluster> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }

    // Precompute full pairwise similarity matrix (symmetric, diagonal = 1.0).
    let mut pair_sim = vec![0.0_f32; n * n];
    for i in 0..n {
        pair_sim[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let s = cosine_similarity(&items[i].embedding, &items[j].embedding);
            pair_sim[i * n + j] = s;
            pair_sim[j * n + i] = s;
        }
    }

    // Active clusters stored as lists of original item indices.
    let mut active: Vec<Option<Vec<usize>>> = (0..n).map(|i| Some(vec![i])).collect();
    // Working average-linkage cluster similarity matrix (indexed by cluster slot).
    let mut cl_sim = pair_sim.clone();

    loop {
        let mut best_pair: Option<(usize, usize, f32)> = None;
        for i in 0..n {
            if active[i].is_none() {
                continue;
            }
            for j in (i + 1)..n {
                if active[j].is_none() {
                    continue;
                }
                let s = cl_sim[i * n + j];
                if s >= threshold && best_pair.is_none_or(|(_, _, bs)| s > bs) {
                    best_pair = Some((i, j, s));
                }
            }
        }

        let Some((a, b, _)) = best_pair else {
            break;
        };

        let size_a = active[a].as_ref().map_or(0, Vec::len) as f32;
        let size_b = active[b].as_ref().map_or(0, Vec::len) as f32;
        let merged_size = size_a + size_b;

        // Lance-Williams UPGMA update for every other active cluster k.
        for k in 0..n {
            if k == a || k == b || active[k].is_none() {
                continue;
            }
            let new_s = (size_a * cl_sim[a * n + k] + size_b * cl_sim[b * n + k]) / merged_size;
            cl_sim[a * n + k] = new_s;
            cl_sim[k * n + a] = new_s;
        }

        if let Some(mut members_b) = active[b].take()
            && let Some(members_a) = active[a].as_mut()
        {
            members_a.append(&mut members_b);
        }
    }

    let mut clusters: Vec<IdentityCluster> = Vec::new();
    for members in active.into_iter().flatten() {
        let emb_refs: Vec<&[f32]> = members
            .iter()
            .map(|&idx| items[idx].embedding.as_slice())
            .collect();
        let centroid = centroid_embedding(&emb_refs).ok();

        let mean_pairwise = if members.len() <= 1 {
            1.0
        } else {
            let mut sum = 0.0_f64;
            let mut pairs = 0u64;
            for (mi, &i) in members.iter().enumerate() {
                for &j in &members[(mi + 1)..] {
                    sum += f64::from(pair_sim[i * n + j]);
                    pairs += 1;
                }
            }
            if pairs == 0 {
                1.0
            } else {
                (sum / pairs as f64) as f32
            }
        };

        let mut scored_members: Vec<ClusterMember> = members
            .into_iter()
            .map(|idx| {
                let sim = centroid
                    .as_deref()
                    .map_or(1.0, |c| cosine_similarity(c, &items[idx].embedding));
                ClusterMember {
                    item_index: idx,
                    similarity_to_centroid: sim,
                }
            })
            .collect();

        scored_members.sort_by(|a, b| {
            b.similarity_to_centroid
                .total_cmp(&a.similarity_to_centroid)
                .then_with(|| items[a.item_index].label.cmp(&items[b.item_index].label))
                .then_with(|| {
                    items[a.item_index]
                        .face_index
                        .cmp(&items[b.item_index].face_index)
                })
        });

        clusters.push(IdentityCluster {
            members: scored_members,
            mean_pairwise_similarity: mean_pairwise,
        });
    }

    clusters.sort_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then_with(|| {
                b.mean_pairwise_similarity
                    .total_cmp(&a.mean_pairwise_similarity)
            })
            .then_with(|| {
                let la = a
                    .members
                    .first()
                    .map(|m| items[m.item_index].label.as_str())
                    .unwrap_or("");
                let lb = b
                    .members
                    .first()
                    .map(|m| items[m.item_index].label.as_str())
                    .unwrap_or("");
                la.cmp(lb)
            })
    });

    clusters
}
