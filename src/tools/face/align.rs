//! 5-point Umeyama 2D similarity alignment and bilinear image warping.
//!
//! Used in Phase 1 for eye-level portrait alignment (`crop` with `align: true`)
//! and directly reusable in Phase 2 for ArcFace `112×112` canonical face
//! alignment (`align_arcface_112`).

use anyhow::{Result, bail};
use image::{Rgba, RgbaImage};

/// Standard InsightFace / ArcFace 5-point canonical landmark targets for a
/// `112×112` crop: `[left_eye, right_eye, nose, left_mouth, right_mouth]`.
#[allow(dead_code)] // Used by Phase 2 ArcFace embedder + unit tests
pub const ARCFACE_REF_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// A 2D proper similarity transform (uniform scale + rotation + translation):
/// ```text
/// x' = a * x - b * y + tx
/// y' = b * x + a * y + ty
/// ```
/// Guaranteed non-reflecting (`det = a^2 + b^2 > 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity2D {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Similarity2D {
    /// Apply the forward transform `(x, y) -> (x', y')`.
    #[inline]
    pub fn apply(&self, x: f32, y: f32) -> [f32; 2] {
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    /// Invert the transform so destination pixels map back to source pixels.
    pub fn inverse(&self) -> Result<Self> {
        let det = self.a * self.a + self.b * self.b;
        if !det.is_finite() || det < 1e-12 {
            bail!("Degenerate similarity transform (determinant near zero)");
        }
        let inv_a = self.a / det;
        let inv_b = -self.b / det;
        let inv_tx = -(inv_a * self.tx - inv_b * self.ty);
        let inv_ty = -(inv_b * self.tx + inv_a * self.ty);
        Ok(Self {
            a: inv_a,
            b: inv_b,
            tx: inv_tx,
            ty: inv_ty,
        })
    }
}

/// Closed-form 2D Umeyama least-squares similarity transform mapping `src` points
/// onto `dst` points (`dst_i ≈ s * R * src_i + t`, no reflection).
pub fn estimate_similarity_2d(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Result<Similarity2D> {
    let n = 5.0_f64;
    let mut msx = 0.0_f64;
    let mut msy = 0.0_f64;
    let mut mdx = 0.0_f64;
    let mut mdy = 0.0_f64;
    for i in 0..5 {
        msx += f64::from(src[i][0]);
        msy += f64::from(src[i][1]);
        mdx += f64::from(dst[i][0]);
        mdy += f64::from(dst[i][1]);
    }
    msx /= n;
    msy /= n;
    mdx /= n;
    mdy /= n;

    let mut denom = 0.0_f64;
    let mut num_a = 0.0_f64;
    let mut num_b = 0.0_f64;
    for i in 0..5 {
        let px = f64::from(src[i][0]) - msx;
        let py = f64::from(src[i][1]) - msy;
        let qx = f64::from(dst[i][0]) - mdx;
        let qy = f64::from(dst[i][1]) - mdy;
        denom += px * px + py * py;
        num_a += px * qx + py * qy;
        num_b += px * qy - py * qx;
    }

    if !denom.is_finite() || denom < 1e-9 {
        bail!("Cannot estimate similarity transform from degenerate (coincident) landmarks");
    }

    let a = num_a / denom;
    let b = num_b / denom;
    let tx = mdx - (a * msx - b * msy);
    let ty = mdy - (b * msx + a * msy);

    let transform = Similarity2D {
        a: a as f32,
        b: b as f32,
        tx: tx as f32,
        ty: ty as f32,
    };
    // Verify invertibility right away.
    let _ = transform.inverse()?;
    Ok(transform)
}

/// Bilinearly sample an `RgbaImage` at fractional `(x, y)` with edge-pixel clamping
/// (prevents black border wedges when rotating near image edges).
#[inline]
pub fn sample_bilinear_clamped(src: &RgbaImage, x: f32, y: f32) -> Rgba<u8> {
    let w = src.width();
    let h = src.height();
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);

    let x0 = cx.floor() as u32;
    let y0 = cy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;

    let p00 = src.get_pixel(x0, y0).0;
    let p10 = src.get_pixel(x1, y0).0;
    let p01 = src.get_pixel(x0, y1).0;
    let p11 = src.get_pixel(x1, y1).0;

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let mut out = [0u8; 4];
    for c in 0..4 {
        let v = f32::from(p00[c]) * w00
            + f32::from(p10[c]) * w10
            + f32::from(p01[c]) * w01
            + f32::from(p11[c]) * w11;
        out[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    Rgba(out)
}

/// Warp `src` into an output image of `(out_w, out_h)` using a forward similarity
/// transform `src -> dst`.
pub fn warp_similarity(
    src: &RgbaImage,
    forward: Similarity2D,
    out_w: u32,
    out_h: u32,
) -> Result<RgbaImage> {
    if src.width() == 0 || src.height() == 0 {
        bail!("Cannot warp a zero-sized source image");
    }
    if out_w == 0 || out_h == 0 {
        bail!("Cannot warp to zero-sized output ({out_w}x{out_h})");
    }
    let inv = forward.inverse()?;
    let mut dst = RgbaImage::new(out_w, out_h);
    for dy in 0..out_h {
        let dy_f = dy as f32;
        for dx in 0..out_w {
            let [sx, sy] = inv.apply(dx as f32, dy_f);
            dst.put_pixel(dx, dy, sample_bilinear_clamped(src, sx, sy));
        }
    }
    Ok(dst)
}

/// Compute the eye-line roll angle in radians (positive when the right eye is
/// lower than the left eye in image coordinates).
pub fn eye_roll_radians(landmarks: &[[f32; 2]; 5]) -> f32 {
    let left_eye = landmarks[0];
    let right_eye = landmarks[1];
    let dx = right_eye[0] - left_eye[0];
    let dy = right_eye[1] - left_eye[1];
    if dx.abs() < 1e-4 && dy.abs() < 1e-4 {
        return 0.0;
    }
    dy.atan2(dx)
}

/// Extract an eye-level rotated crop of size `(crop_w, crop_h)` centered at
/// `(center_x, center_y)` in `src`, counter-rotating by `eye_roll_radians` so
/// the eyes become horizontal.
pub fn extract_aligned_crop(
    src: &RgbaImage,
    center_x: f32,
    center_y: f32,
    crop_w: u32,
    crop_h: u32,
    roll_rad: f32,
) -> Result<RgbaImage> {
    // Forward transform rotates by `-roll_rad` around `(center_x, center_y)` and
    // maps `(center_x, center_y)` to `(crop_w / 2, crop_h / 2)`.
    let cos = (-roll_rad).cos();
    let sin = (-roll_rad).sin();
    let half_w = crop_w as f32 * 0.5;
    let half_h = crop_h as f32 * 0.5;
    let forward = Similarity2D {
        a: cos,
        b: sin,
        tx: half_w - (cos * center_x - sin * center_y),
        ty: half_h - (sin * center_x + cos * center_y),
    };
    warp_similarity(src, forward, crop_w, crop_h)
}

/// Align a face to InsightFace's canonical `112×112` ArcFace frame using the
/// 5-point Umeyama similarity transform. Ready for Phase 2 recognition embeddings.
#[allow(dead_code)] // Used by Phase 2 ArcFace embedder + unit tests
pub fn align_arcface_112(src: &RgbaImage, landmarks: &[[f32; 2]; 5]) -> Result<RgbaImage> {
    let sim = estimate_similarity_2d(landmarks, &ARCFACE_REF_112)?;
    warp_similarity(src, sim, 112, 112)
}
