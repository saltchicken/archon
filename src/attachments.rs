use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{ImageBuffer, ImageFormat, Rgba};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use tempfile::TempDir;
use wl_clipboard_rs::{
    copy::{MimeType as CopyMimeType, Options as CopyOptions, Source as CopySource},
    paste::{ClipboardType, MimeType, Seat, get_contents},
};

pub fn copy_text_to_clipboard(text: &str) -> Result<()> {
    let bytes = text.as_bytes().to_vec().into_boxed_slice();
    if CopyOptions::new()
        .copy(CopySource::Bytes(bytes), CopyMimeType::Text)
        .is_ok()
    {
        return Ok(());
    }

    arboard::Clipboard::new()
        .and_then(|mut cb| cb.set_text(text.to_owned()))
        .context("Failed to copy text to clipboard")
}

/// Copy a local image file to the system clipboard.
///
/// Prefers the Wayland data-control protocol (best on Hyprland/Wayland),
/// offering the raw file bytes under an auto-detected MIME type, then falls
/// back to `arboard` which handles pixel conversion and also works on X11.
pub fn copy_image_to_clipboard(path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("Cannot read image: {}", path.display()))?;
    // Decode upfront so non-image or corrupt files are rejected on Wayland too
    // (where raw bytes would otherwise be copied with `CopyMimeType::Autodetect`),
    // while still offering the original lossless bytes to the Wayland clipboard.
    let img = image::load_from_memory(&bytes)
        .with_context(|| format!("Cannot decode image: {}", path.display()))?;

    if CopyOptions::new()
        .copy(
            CopySource::Bytes(bytes.into_boxed_slice()),
            CopyMimeType::Autodetect,
        )
        .is_ok()
    {
        return Ok(());
    }

    let rgba = img.to_rgba8();
    let width = rgba.width() as usize;
    let height = rgba.height() as usize;
    arboard::Clipboard::new()
        .and_then(|mut cb| {
            cb.set_image(arboard::ImageData {
                width,
                height,
                bytes: std::borrow::Cow::Owned(rgba.into_raw()),
            })
        })
        .context("Failed to copy image to clipboard")
}

pub fn read_text_from_clipboard() -> Result<String> {
    if let Ok((mut pipe, _)) =
        get_contents(ClipboardType::Regular, Seat::Unspecified, MimeType::Text)
        && let Ok(text) = std::io::read_to_string(&mut pipe)
    {
        if text.is_empty() {
            bail!("Clipboard is empty");
        }
        return Ok(text);
    }

    let text = arboard::Clipboard::new()
        .and_then(|mut cb| cb.get_text())
        .context("Failed to read text from clipboard")?;
    if text.is_empty() {
        bail!("Clipboard is empty");
    }
    Ok(text)
}

pub fn read_image_from_clipboard() -> Result<image::DynamicImage> {
    if let Some(bytes) = read_wayland_clipboard_image() {
        return image::load_from_memory(&bytes)
            .context("Failed to decode image from Wayland clipboard");
    }

    if let Some(buffer) = arboard::Clipboard::new()
        .ok()
        .and_then(|mut cb| cb.get_image().ok())
        .and_then(|img| {
            ImageBuffer::<Rgba<u8>, _>::from_raw(
                img.width as u32,
                img.height as u32,
                img.bytes.into_owned(),
            )
        })
    {
        return Ok(image::DynamicImage::ImageRgba8(buffer));
    }

    bail!("No valid image found in clipboard")
}

fn read_wayland_clipboard_image() -> Option<Vec<u8>> {
    ["image/png", "image/jpeg", "image/webp", "image/bmp"]
        .into_iter()
        .find_map(|mime| {
            let (mut pipe, _) = get_contents(
                ClipboardType::Regular,
                Seat::Unspecified,
                MimeType::Specific(mime),
            )
            .ok()?;
            let mut buf = Vec::new();
            (pipe.read_to_end(&mut buf).is_ok() && !buf.is_empty()).then_some(buf)
        })
}

#[derive(Debug, Clone)]
pub struct ImageAttachment {
    pub path: PathBuf,
    pub name: String,
    pub dimensions: (u32, u32),
    pub size_kb: u64,
}

pub struct ImageStaging {
    _tmp_dir: TempDir,
    img_dir: PathBuf,
}

impl ImageStaging {
    pub fn new() -> Result<Self> {
        let tmp_dir = tempfile::Builder::new().prefix("archon-").tempdir()?;
        let img_dir = tmp_dir.path().join("images");
        fs::create_dir_all(&img_dir)?;
        Ok(Self {
            _tmp_dir: tmp_dir,
            img_dir,
        })
    }

    /// Returns the staged attachment file paths sorted by modification time
    /// (oldest first, most recent last). Unlike [`Self::list_attachments`], this
    /// skips decoding image dimensions so callers that only need file paths
    /// avoid opening image headers.
    pub fn attachment_paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = fs::read_dir(&self.img_dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "png"))
            .collect();
        paths.sort_by_key(|p| {
            p.metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH)
        });
        paths
    }

    pub fn list_attachments(&self) -> Vec<ImageAttachment> {
        self.attachment_paths()
            .into_iter()
            .filter_map(|path| {
                let dimensions = image::image_dimensions(&path).ok()?;
                let size_kb = (path.metadata().ok()?.len() / 1024).max(1);
                let name = path.file_name()?.to_string_lossy().into_owned();
                Some(ImageAttachment {
                    path,
                    name,
                    dimensions,
                    size_kb,
                })
            })
            .collect()
    }

    pub fn encode_bytes(bytes: &[u8]) -> String {
        STANDARD.encode(bytes)
    }

    pub fn paste_clipboard(&self) -> Result<PathBuf> {
        let out_path = self.gen_path("paste");
        read_image_from_clipboard()?.save_with_format(&out_path, ImageFormat::Png)?;
        Ok(out_path)
    }

    pub fn import_file(&self, src: impl AsRef<Path>) -> Result<PathBuf> {
        let src = src.as_ref();
        let out_path = self.gen_path("file");
        image::open(src)
            .with_context(|| format!("Cannot open image: {}", src.display()))?
            .save_with_format(&out_path, ImageFormat::Png)?;
        Ok(out_path)
    }

    /// Stage a freshly captured browser screenshot, evicting any previously
    /// staged screenshot first. Screenshots are transient "where am I now" views
    /// of the current page, so only the latest one is kept — unlike user-pasted
    /// or imported images, which persist in the attachment list.
    pub fn stage_screenshot(&self, src: impl AsRef<Path>) -> Result<PathBuf> {
        self.evict_prefix("screenshot_");
        let src = src.as_ref();
        let out_path = self.gen_path("screenshot");
        image::open(src)
            .with_context(|| format!("Cannot open image: {}", src.display()))?
            .save_with_format(&out_path, ImageFormat::Png)?;
        Ok(out_path)
    }

    /// Remove staged files whose name starts with `prefix` (e.g. prior browser
    /// screenshots) so they don't accumulate in the attachment list.
    fn evict_prefix(&self, prefix: &str) {
        for entry in fs::read_dir(&self.img_dir).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().starts_with(prefix) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    pub fn restore_from_bytes(&self, assets: &[(String, Vec<u8>)]) -> Vec<PathBuf> {
        self.clear();
        assets
            .iter()
            .enumerate()
            .filter_map(|(idx, (raw_name, bytes))| {
                let safe_name = Path::new(raw_name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map_or_else(|| format!("restored_{idx}.png"), String::from);
                let dest = self.img_dir.join(safe_name);
                fs::write(&dest, bytes).ok().map(|()| dest)
            })
            .collect()
    }

    pub fn clear(&self) {
        for entry in fs::read_dir(&self.img_dir).into_iter().flatten().flatten() {
            let _ = fs::remove_file(entry.path());
        }
    }

    fn gen_path(&self, prefix: &str) -> PathBuf {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros();
        self.img_dir.join(format!("{prefix}_{ts}.png"))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn make_png(dir: &Path) -> PathBuf {
        let p = dir.join("shot.png");
        image::ImageBuffer::from_fn(1, 1, |_, _| Rgba([255u8, 0, 0, 255]))
            .save(&p)
            .unwrap();
        p
    }

    #[test]
    fn stage_screenshot_keeps_only_latest() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::Builder::new()
            .prefix("archon-test-src")
            .tempdir()
            .unwrap();
        let src = make_png(src_dir.path());

        let first = staging.stage_screenshot(&src).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let second = staging.stage_screenshot(&src).unwrap();

        assert!(second.exists());
        assert!(!first.exists(), "previous screenshot should be evicted");
        let shots: Vec<_> = staging
            .list_attachments()
            .into_iter()
            .filter(|a| a.name.starts_with("screenshot_"))
            .collect();
        assert_eq!(shots.len(), 1);
    }

    #[test]
    fn stage_screenshot_preserves_other_attachments() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::Builder::new()
            .prefix("archon-test-src")
            .tempdir()
            .unwrap();
        let src = make_png(src_dir.path());

        // Simulate a user-pasted image already sitting in the staging area.
        let pasted = staging.img_dir.join("paste_123.png");
        fs::copy(&src, &pasted).unwrap();

        staging.stage_screenshot(&src).unwrap();

        assert!(pasted.exists(), "non-screenshot attachments must survive");
    }

    #[test]
    fn attachment_paths_filters_png_and_sorts_oldest_first() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::Builder::new()
            .prefix("archon-test-paths")
            .tempdir()
            .unwrap();
        let src = make_png(src_dir.path());

        let first = staging.import_file(&src).unwrap();
        // Sleep past coarse filesystem mtime granularity (10ms is safe on tmpfs/ext4/btrfs).
        std::thread::sleep(std::time::Duration::from_millis(15));
        let second = staging.import_file(&src).unwrap();
        // Non-PNG files in the staging directory must be ignored.
        fs::write(staging.img_dir.join("notes.txt"), b"ignore me").unwrap();

        let paths = staging.attachment_paths();
        assert_eq!(paths, vec![first, second]);
    }
}
