use crate::tools::knowledge::sha256_hex;
use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{
    DynamicImage, ImageBuffer, ImageFormat, Rgba, codecs::jpeg::JpegEncoder, imageops::FilterType,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    fs,
    io::{Cursor, Read},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use tempfile::TempDir;
use wl_clipboard_rs::{
    copy::{MimeType as CopyMimeType, Options as CopyOptions, Source as CopySource},
    paste::{ClipboardType, MimeType, Seat, get_contents},
};

/// Safety cap when hashing external on-disk images (50 MiB).
const MAX_HASH_FILE_BYTES: u64 = 50 * 1024 * 1024;
/// Default max edge length in pixels for LLM vision renditions.
pub const DEFAULT_VISION_MAX_DIM: u32 = 1280;
/// Minimum non-zero max edge length when downscaling for vision.
pub const MIN_VISION_MAX_DIM: u32 = 64;
/// JPEG quality used when re-encoding opaque resized/non-web images for vision.
pub const VISION_JPEG_QUALITY: u8 = 85;
/// Max cached encoded base64 vision renditions per session registry.
const MAX_VISION_CACHE_ENTRIES: usize = 32;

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

pub fn read_image_from_clipboard() -> Result<DynamicImage> {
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
        return Ok(DynamicImage::ImageRgba8(buffer));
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

/// Origin category for an image tracked in [`SessionImageRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageKind {
    /// Pasted from the system clipboard (TUI paste or `clipboard read_image`).
    Paste,
    /// Imported from a local file (TUI import or CLI `--image`).
    Import,
    /// Ephemeral browser viewport/element screenshot.
    Screenshot,
    /// Produced by image generation (`image_gen` or `comfyui fetch_output`).
    Generated,
    /// Produced by local raster editing (`image_ops`, `face`).
    Edited,
    /// Captured or extracted video frame (`video_gen`, `video_ops`).
    VideoFrame,
}

impl ImageKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Paste => "paste",
            Self::Import => "import",
            Self::Screenshot => "screenshot",
            Self::Generated => "generated",
            Self::Edited => "edited",
            Self::VideoFrame => "video_frame",
        }
    }

    pub const fn file_prefix(self) -> &'static str {
        match self {
            Self::Paste => "paste",
            Self::Import => "file",
            Self::Screenshot => "screenshot",
            Self::Generated => "generated",
            Self::Edited => "edited",
            Self::VideoFrame => "video_frame",
        }
    }

    /// Whether this image belongs to the user-attachment stream (eligible for
    /// `attachment` / `attachment:N` selectors and automatic next-prompt
    /// collection) as opposed to durable tool outputs (`Generated`, `Edited`,
    /// `VideoFrame`).
    pub const fn is_attachment(self) -> bool {
        matches!(self, Self::Paste | Self::Import | Self::Screenshot)
    }

    /// Parse a persisted kind string, falling back to legacy filename prefix
    /// conventions when migrating pre-registry rows.
    pub fn from_str_or_name(raw_kind: &str, file_name: &str) -> Self {
        match raw_kind.trim().to_ascii_lowercase().as_str() {
            "paste" => Self::Paste,
            "import" | "file" => Self::Import,
            "screenshot" => Self::Screenshot,
            "generated" => Self::Generated,
            "edited" => Self::Edited,
            "video_frame" => Self::VideoFrame,
            _ => {
                if file_name.starts_with("screenshot_") {
                    Self::Screenshot
                } else if file_name.starts_with("paste_") {
                    Self::Paste
                } else {
                    Self::Import
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageAttachment {
    /// Monotonic 1-based handle within the session (`i#1`, `i#2`, ...).
    pub id: u64,
    pub path: PathBuf,
    pub name: String,
    pub kind: ImageKind,
    pub mime: String,
    pub dimensions: (u32, u32),
    pub size_kb: u64,
    /// Optional parent image handle (lineage, e.g. `i#3` edited from `i#1`).
    pub parent_id: Option<u64>,
    /// True when backed by an external durable path on disk rather than a
    /// staged file in the ephemeral `img_dir`.
    pub is_external: bool,
    /// Hex-encoded SHA-256 content hash.
    pub content_hash: String,
    /// True when this image is currently in the prompt attachment tray and will
    /// be sent with the next user prompt.
    pub queued_for_prompt: bool,
    /// True once this image has been sent in at least one user message in the
    /// session.
    pub sent: bool,
    /// True when the user explicitly pinned this image so its pixels remain
    /// hydrated for the model across turns (exempt from `max_inline_image_turns` pruning).
    pub pinned: bool,
}

/// Canonical visibility state of a tracked session image from the model's
/// perspective, computed from `SessionImageRegistry` + current `ChatMessage`
/// history + `max_inline_image_turns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageVisibility {
    /// Explicitly pinned by the user; pixels are hydrated on every turn
    /// regardless of `max_inline_image_turns`.
    Pinned,
    /// Queued in the prompt attachment tray; pixels will be sent with the next
    /// user prompt. `also_visible` is true when an earlier turn in the active
    /// inline window already carries this image's pixels.
    Queued { also_visible: bool },
    /// Pixels are currently hydrated and sent to the model on every turn.
    Visible {
        /// 1-based user-turn ordinal of the most recent message carrying this
        /// image.
        last_sent_user_turn: usize,
        /// How many more image-bearing turns remain before this image ages out
        /// of the inline window (`None` when `max_inline_image_turns == 0`).
        turns_until_prune: Option<usize>,
    },
    /// Model does not currently receive pixels for this image (either a tool
    /// output/capture that was never attached inline, or an older sent image
    /// pruned to a text stub outside `max_inline_image_turns`).
    Ref {
        /// 1-based user-turn ordinal if previously sent and later pruned.
        pruned_from_user_turn: Option<usize>,
    },
}

/// Computes the pixel dimensions `encode_image_bytes_for_vision` will emit for
/// `orig_dims` under `max_dim` (`0` = unchanged), without decoding pixels.
pub fn vision_target_dims(orig_dims: (u32, u32), max_dim: u32) -> (u32, u32) {
    let (w, h) = orig_dims;
    if w == 0 || h == 0 || max_dim == 0 {
        return orig_dims;
    }
    let effective_max = max_dim.max(MIN_VISION_MAX_DIM);
    if w <= effective_max && h <= effective_max {
        return orig_dims;
    }
    let wratio = f64::from(effective_max) / f64::from(w);
    let hratio = f64::from(effective_max) / f64::from(h);
    let ratio = wratio.min(hratio);
    let nw = ((f64::from(w) * ratio).round() as u64).max(1) as u32;
    let nh = ((f64::from(h) * ratio).round() as u64).max(1) as u32;
    (nw, nh)
}

/// Returns indices of context-bearing messages in `messages` that reference
/// one or more session images (ignoring `assistant`, `local`, `hook`, `error`).
/// Shared by turn hydration, pre-flight token estimation, engine guards, and
/// `/images` visibility rendering so all four agree identically.
pub fn image_bearing_message_indices(messages: &[crate::session::ChatMessage]) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            !matches!(m.role.as_str(), "assistant" | "local" | "hook" | "error")
                && m.has_image_refs()
        })
        .map(|(idx, _)| idx)
        .collect()
}

/// Returns the first message index in `messages` whose inline image pixels are
/// kept in the active vision window (`0` keeps all).
pub fn inline_window_start_index(
    image_msg_indices: &[usize],
    max_inline_image_turns: usize,
) -> usize {
    if max_inline_image_turns == 0 || image_msg_indices.len() <= max_inline_image_turns {
        0
    } else {
        image_msg_indices[image_msg_indices.len() - max_inline_image_turns]
    }
}

/// Returns `true` if `msg` references image `(id, name)` via `image_ids` (exact
/// match when present) or falls back to `image_names` for legacy messages.
pub fn message_references_image(msg: &crate::session::ChatMessage, id: u64, name: &str) -> bool {
    if let Some(ids) = msg.image_ids.as_ref().filter(|v| !v.is_empty()) {
        return ids.contains(&id);
    }
    msg.image_names
        .as_ref()
        .is_some_and(|names| names.iter().any(|n| n == name))
}

/// Returns `true` when image `(id, name)` is currently hydrated with inline
/// pixels for the model (inside the active `max_inline_image_turns` window).
pub fn is_image_visible_to_model(
    id: u64,
    name: &str,
    messages: &[crate::session::ChatMessage],
    max_inline_image_turns: usize,
) -> bool {
    let image_msg_indices = image_bearing_message_indices(messages);
    if image_msg_indices.is_empty() {
        return false;
    }
    let keep_from_idx = inline_window_start_index(&image_msg_indices, max_inline_image_turns);
    image_msg_indices
        .iter()
        .rev()
        .take_while(|&&idx| idx >= keep_from_idx)
        .any(|&idx| message_references_image(&messages[idx], id, name))
}

/// Computes the canonical [`ImageVisibility`] of `entry` given the active
/// session's `messages` and `max_inline_image_turns`.
pub fn compute_image_visibility(
    entry: &ImageAttachment,
    messages: &[crate::session::ChatMessage],
    max_inline_image_turns: usize,
) -> ImageVisibility {
    if entry.pinned {
        return ImageVisibility::Pinned;
    }
    let image_msg_indices = image_bearing_message_indices(messages);
    let keep_from_idx = inline_window_start_index(&image_msg_indices, max_inline_image_turns);

    let last_pos = image_msg_indices
        .iter()
        .enumerate()
        .rev()
        .find(|&(_, &msg_idx)| message_references_image(&messages[msg_idx], entry.id, &entry.name))
        .map(|(pos, _)| pos);

    if entry.queued_for_prompt {
        let also_visible = last_pos.is_some_and(|p| image_msg_indices[p] >= keep_from_idx);
        return ImageVisibility::Queued { also_visible };
    }

    let Some(pos) = last_pos else {
        return ImageVisibility::Ref {
            pruned_from_user_turn: None,
        };
    };

    let msg_idx = image_msg_indices[pos];
    let user_turn = messages[..=msg_idx]
        .iter()
        .filter(|m| m.role == "user")
        .count()
        .max(1);

    if msg_idx >= keep_from_idx {
        let newer = (image_msg_indices.len() - 1).saturating_sub(pos);
        let turns_until_prune =
            (max_inline_image_turns > 0).then(|| max_inline_image_turns.saturating_sub(newer));
        ImageVisibility::Visible {
            last_sent_user_turn: user_turn,
            turns_until_prune,
        }
    } else {
        ImageVisibility::Ref {
            pruned_from_user_turn: Some(user_turn),
        }
    }
}

/// Encoded vision-ready image payload (optionally downscaled and compressed for
/// LLM context efficiency while keeping full-res canonical assets untouched).
#[derive(Debug, Clone)]
pub struct VisionRendition {
    pub b64: String,
    pub orig_dims: (u32, u32),
    pub sent_dims: (u32, u32),
    pub format_label: &'static str,
    pub bytes_sent: usize,
}

fn encode_vision_pixels(img: &DynamicImage, has_alpha: bool) -> Result<(Vec<u8>, &'static str)> {
    let mut out = Vec::new();
    if has_alpha {
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .context("Failed to encode image as PNG")?;
        Ok((out, "png"))
    } else {
        let rgb = img.to_rgb8();
        let mut enc = JpegEncoder::new_with_quality(&mut out, VISION_JPEG_QUALITY);
        enc.encode_image(&rgb)
            .context("Failed to encode image as JPEG")?;
        Ok((out, "jpeg"))
    }
}

/// Decodes raw image bytes, optionally downscales so the longest edge is at
/// most `max_dim` (`0` keeps original dimensions), preserves original bytes
/// when already PNG/JPEG/WebP and within `max_dim`, and returns base64 + dims.
pub fn encode_image_bytes_for_vision(raw_bytes: &[u8], max_dim: u32) -> Result<VisionRendition> {
    let effective_max = if max_dim == 0 {
        0
    } else {
        max_dim.max(MIN_VISION_MAX_DIM)
    };
    let detected_fmt = image::guess_format(raw_bytes).ok();
    let img = image::load_from_memory(raw_bytes).context("Cannot decode image")?;
    let orig_dims = (img.width(), img.height());

    let needs_resize =
        effective_max > 0 && (orig_dims.0 > effective_max || orig_dims.1 > effective_max);
    let (bytes, sent_dims, format_label) = if needs_resize {
        let resized = img.resize(effective_max, effective_max, FilterType::Triangle);
        let dims = (resized.width(), resized.height());
        let (encoded, label) = encode_vision_pixels(&resized, resized.color().has_alpha())?;
        (encoded, dims, label)
    } else if let Some(fmt) = detected_fmt.filter(|&f| web_native_ext_and_mime(f).is_some()) {
        let label = match fmt {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::WebP => "webp",
            _ => "image",
        };
        (raw_bytes.to_vec(), orig_dims, label)
    } else {
        let (encoded, label) = encode_vision_pixels(&img, img.color().has_alpha())?;
        (encoded, orig_dims, label)
    };

    let bytes_sent = bytes.len();
    let b64 = SessionImageRegistry::encode_bytes(&bytes);
    Ok(VisionRendition {
        b64,
        orig_dims,
        sent_dims,
        format_label,
        bytes_sent,
    })
}

/// Serializable registry metadata snapshot persisted into `session_images`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedImageMeta {
    pub seq_id: u64,
    pub name: String,
    pub kind: ImageKind,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub sha256: String,
    pub external_path: Option<PathBuf>,
    pub parent_id: Option<u64>,
    pub pinned: bool,
}

/// Raw row loaded back from SQLite `session_images` during session restore.
#[derive(Debug, Clone)]
pub struct PersistedImageRecord {
    pub name: String,
    pub data: Vec<u8>,
    pub seq_id: u64,
    pub kind: String,
    pub mime: String,
    pub width: u32,
    pub height: u32,
    pub sha256: String,
    pub external_path: Option<String>,
    pub parent_id: Option<u64>,
    pub pinned: bool,
}

struct RegistryState {
    session_id: Option<String>,
    next_id: u64,
    entries: Vec<ImageAttachment>,
}

/// Unified per-session image catalog and attachment staging area.
///
/// Tracks every image that enters or is produced in a session (pastes, file
/// imports, browser screenshots, generated/edited outputs, and captured video
/// frames) under a single monotonic `#N` handle namespace, without relying on
/// filesystem `mtime` ordering or string-prefix eviction.
pub struct SessionImageRegistry {
    _tmp_dir: TempDir,
    img_dir: PathBuf,
    state: Mutex<RegistryState>,
    vision_cache: Mutex<HashMap<(String, u32), String>>,
    revision: AtomicU64,
}

/// Backward-compatible alias while callers transition to [`SessionImageRegistry`].
pub type ImageStaging = SessionImageRegistry;

fn web_native_ext_and_mime(fmt: ImageFormat) -> Option<(&'static str, &'static str)> {
    match fmt {
        ImageFormat::Png => Some(("png", "image/png")),
        ImageFormat::Jpeg => Some(("jpg", "image/jpeg")),
        ImageFormat::WebP => Some(("webp", "image/webp")),
        _ => None,
    }
}

fn mime_from_extension(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        Some("tif" | "tiff") => "image/tiff",
        _ => "image/png",
    }
}

fn sniff_mime(bytes: &[u8], fallback_path: &Path) -> &'static str {
    if let Ok(fmt) = image::guess_format(bytes) {
        return match fmt {
            ImageFormat::Png => "image/png",
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::WebP => "image/webp",
            ImageFormat::Gif => "image/gif",
            ImageFormat::Bmp => "image/bmp",
            ImageFormat::Tiff => "image/tiff",
            _ => mime_from_extension(fallback_path),
        };
    }
    mime_from_extension(fallback_path)
}

struct PreparedStagedImage {
    bytes: Vec<u8>,
    ext: &'static str,
    mime: &'static str,
    dims: (u32, u32),
}

/// Validates raw image bytes and returns the bytes, extension, MIME type, and
/// dimensions ready to write into `img_dir`.
///
/// Already web-native formats (PNG, JPEG, WebP) are preserved verbatim to avoid
/// unnecessary decode/re-encode CPU overhead and file bloat; other formats
/// (BMP, TIFF, GIF, etc.) are transcoded to PNG.
fn prepare_staged_bytes(raw_bytes: &[u8]) -> Result<PreparedStagedImage> {
    let detected = image::guess_format(raw_bytes).ok();
    let img = image::load_from_memory(raw_bytes).context("Cannot decode image bytes")?;
    let dims = (img.width(), img.height());

    if let Some((ext, mime)) = detected.and_then(web_native_ext_and_mime) {
        return Ok(PreparedStagedImage {
            bytes: raw_bytes.to_vec(),
            ext,
            mime,
            dims,
        });
    }

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .context("Failed to encode image as PNG")?;
    Ok(PreparedStagedImage {
        bytes: png_bytes,
        ext: "png",
        mime: "image/png",
        dims,
    })
}

impl SessionImageRegistry {
    pub fn new() -> Result<Self> {
        let tmp_dir = tempfile::Builder::new().prefix("archon-").tempdir()?;
        let img_dir = tmp_dir.path().join("images");
        fs::create_dir_all(&img_dir)?;
        Ok(Self {
            _tmp_dir: tmp_dir,
            img_dir,
            state: Mutex::new(RegistryState {
                session_id: None,
                next_id: 1,
                entries: Vec::new(),
            }),
            vision_cache: Mutex::new(HashMap::new()),
            revision: AtomicU64::new(0),
        })
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, RegistryState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Associates this registry with the currently active session ID so
    /// asynchronous background jobs finishing for a different session never
    /// pollute the active session's catalog.
    pub fn set_session_id(&self, session_id: Option<String>) {
        self.lock_state().session_id = session_id;
    }

    /// Monotonic revision counter bumped whenever the registry is mutated.
    /// Used by the engine to detect direct tool mutations (e.g. `clipboard
    /// read_image`, `browser screenshot`, `image_ops`) and emit
    /// `AttachmentsUpdated` without polling disk.
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    fn bump_revision(&self) {
        self.revision.fetch_add(1, Ordering::Release);
    }

    /// Returns paths of user-attachment entries (`Paste`, `Import`,
    /// `Screenshot`) in deterministic creation order (oldest first).
    pub fn attachment_paths(&self) -> Vec<PathBuf> {
        self.lock_state()
            .entries
            .iter()
            .filter(|e| e.kind.is_attachment())
            .map(|e| e.path.clone())
            .collect()
    }

    /// Returns all images currently tracked in this session (attachments plus
    /// registered tool outputs) in deterministic `#id` order.
    pub fn list_attachments(&self) -> Vec<ImageAttachment> {
        self.lock_state().entries.clone()
    }

    /// Look up an image by its 1-based monotonic handle (`#N` / `img:N`).
    pub fn get_by_id(&self, id: u64) -> Option<ImageAttachment> {
        self.lock_state()
            .entries
            .iter()
            .find(|e| e.id == id)
            .cloned()
    }

    /// Return the most recently registered image of any kind.
    pub fn latest_any(&self) -> Option<ImageAttachment> {
        self.lock_state().entries.last().cloned()
    }

    /// Return the most recent user attachment (`Paste`, `Import`, `Screenshot`).
    pub fn latest_attachment(&self) -> Option<ImageAttachment> {
        self.lock_state()
            .entries
            .iter()
            .rev()
            .find(|e| e.kind.is_attachment())
            .cloned()
    }

    /// Return the 1-based oldest-first user attachment (`attachment:N`).
    pub fn attachment_by_index(&self, one_based: usize) -> Option<ImageAttachment> {
        if one_based < 1 {
            return None;
        }
        self.lock_state()
            .entries
            .iter()
            .filter(|e| e.kind.is_attachment())
            .nth(one_based - 1)
            .cloned()
    }

    /// Return the most recent image matching `kind` (e.g. `Generated`,
    /// `Edited`, `Screenshot`, `VideoFrame`), verifying external files still
    /// exist on disk.
    pub fn latest_by_kind(&self, kind: ImageKind) -> Option<ImageAttachment> {
        self.lock_state()
            .entries
            .iter()
            .rev()
            .find(|e| e.kind == kind && (!e.is_external || e.path.is_file()))
            .cloned()
    }

    /// Find the most recent registry handle whose path matches `path` (used to
    /// propagate `parent_id` lineage when editing or transforming an image).
    pub fn id_for_path(&self, path: &Path) -> Option<u64> {
        let canon = dunce::canonicalize(path).ok();
        let state = self.lock_state();
        state
            .entries
            .iter()
            .rev()
            .find(|e| {
                e.path == path
                    || canon.as_deref().is_some_and(|c| {
                        e.path == c || dunce::canonicalize(&e.path).ok().as_deref() == Some(c)
                    })
            })
            .map(|e| e.id)
    }

    /// Snapshot metadata for all current entries to persist in SQLite.
    pub fn persisted_metadata_snapshot(&self) -> Vec<PersistedImageMeta> {
        self.lock_state()
            .entries
            .iter()
            .map(|e| PersistedImageMeta {
                seq_id: e.id,
                name: e.name.clone(),
                kind: e.kind,
                mime: e.mime.clone(),
                width: e.dimensions.0,
                height: e.dimensions.1,
                sha256: e.content_hash.clone(),
                external_path: e.is_external.then(|| e.path.clone()),
                parent_id: e.parent_id,
                pinned: e.pinned,
            })
            .collect()
    }

    pub fn encode_bytes(bytes: &[u8]) -> String {
        STANDARD.encode(bytes)
    }

    /// Encode `raw_bytes` into a vision-optimized base64 payload for `max_dim`,
    /// reusing a per-session in-memory cache keyed by `(cache_key, max_dim)` so
    /// repeated turns never resize or re-encode the same image. Falls back to
    /// raw base64 if `raw_bytes` cannot be decoded as a raster image.
    pub fn vision_base64_cached(&self, cache_key: &str, raw_bytes: &[u8], max_dim: u32) -> String {
        let key = (cache_key.to_string(), max_dim);
        if let Some(hit) = self
            .vision_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
        {
            return hit;
        }

        let b64 = encode_image_bytes_for_vision(raw_bytes, max_dim)
            .map(|r| r.b64)
            .unwrap_or_else(|_| Self::encode_bytes(raw_bytes));

        let mut cache = self
            .vision_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.len() >= MAX_VISION_CACHE_ENTRIES && !cache.contains_key(&key) {
            cache.clear();
        }
        cache.insert(key, b64.clone());
        b64
    }

    /// Explicitly queue or unqueue image `#id` in the prompt attachment tray.
    pub fn set_queued(&self, id: u64, queued: bool) -> Option<ImageAttachment> {
        let mut state = self.lock_state();
        let entry = state.entries.iter_mut().find(|e| e.id == id)?;
        if entry.queued_for_prompt != queued {
            entry.queued_for_prompt = queued;
            let updated = entry.clone();
            drop(state);
            self.bump_revision();
            return Some(updated);
        }
        Some(entry.clone())
    }

    /// Toggle whether image `#id` is queued to go out with the next user prompt.
    pub fn toggle_queued(&self, id: u64) -> Option<ImageAttachment> {
        let mut state = self.lock_state();
        let entry = state.entries.iter_mut().find(|e| e.id == id)?;
        entry.queued_for_prompt = !entry.queued_for_prompt;
        let updated = entry.clone();
        drop(state);
        self.bump_revision();
        Some(updated)
    }

    /// Toggle whether image `#id` is pinned (pixels stay hydrated across turns,
    /// exempt from `max_inline_image_turns` pruning).
    pub fn toggle_pinned(&self, id: u64) -> Option<ImageAttachment> {
        let mut state = self.lock_state();
        let entry = state.entries.iter_mut().find(|e| e.id == id)?;
        entry.pinned = !entry.pinned;
        let updated = entry.clone();
        drop(state);
        self.bump_revision();
        Some(updated)
    }

    /// Explicitly set whether image `#id` is pinned.
    pub fn set_pinned(&self, id: u64, pinned: bool) -> Option<ImageAttachment> {
        let mut state = self.lock_state();
        let entry = state.entries.iter_mut().find(|e| e.id == id)?;
        if entry.pinned != pinned {
            entry.pinned = pinned;
            let updated = entry.clone();
            drop(state);
            self.bump_revision();
            return Some(updated);
        }
        Some(entry.clone())
    }

    /// Return the set of all currently pinned image handles (`#id`).
    pub fn pinned_image_ids(&self) -> HashSet<u64> {
        self.lock_state()
            .entries
            .iter()
            .filter(|e| e.pinned)
            .map(|e| e.id)
            .collect()
    }

    /// Return all currently pinned image entries in deterministic `#id` order.
    pub fn pinned_entries(&self) -> Vec<ImageAttachment> {
        self.lock_state()
            .entries
            .iter()
            .filter(|e| e.pinned)
            .cloned()
            .collect()
    }

    /// Remove a single image `#id` from the session registry (deleting its
    /// staged file in `img_dir` if non-external; durable external files on disk
    /// are left untouched).
    pub fn remove_by_id(&self, id: u64) -> Option<ImageAttachment> {
        let removed = {
            let mut state = self.lock_state();
            let pos = state.entries.iter().position(|e| e.id == id)?;
            state.entries.remove(pos)
        };
        if !removed.is_external {
            let _ = fs::remove_file(&removed.path);
        }
        self.bump_revision();
        Some(removed)
    }

    /// Atomically drain all images currently queued for the next prompt,
    /// flipping them to `queued_for_prompt = false, sent = true`.
    pub fn take_queued_for_prompt(&self) -> Vec<ImageAttachment> {
        let mut taken = Vec::new();
        {
            let mut state = self.lock_state();
            for entry in &mut state.entries {
                if entry.queued_for_prompt {
                    entry.queued_for_prompt = false;
                    entry.sent = true;
                    taken.push(entry.clone());
                }
            }
        }
        if !taken.is_empty() {
            self.bump_revision();
        }
        taken
    }

    /// Look up an image by its stored filename (most recent match wins).
    pub fn find_by_name(&self, name: &str) -> Option<ImageAttachment> {
        self.lock_state()
            .entries
            .iter()
            .rev()
            .find(|e| e.name == name)
            .cloned()
    }

    /// Snapshot `name -> (width, height)` for dimension-aware pre-flight token
    /// estimation.
    pub fn dims_by_name(&self) -> HashMap<String, (u32, u32)> {
        self.lock_state()
            .entries
            .iter()
            .filter(|e| e.dimensions.0 > 0 && e.dimensions.1 > 0)
            .map(|e| (e.name.clone(), e.dimensions))
            .collect()
    }

    /// Snapshot `id -> (width, height)` for dimension-aware pre-flight token
    /// estimation using exact `#id` handles.
    pub fn dims_by_id(&self) -> HashMap<u64, (u32, u32)> {
        self.lock_state()
            .entries
            .iter()
            .filter(|e| e.dimensions.0 > 0 && e.dimensions.1 > 0)
            .map(|e| (e.id, e.dimensions))
            .collect()
    }

    /// Format a compact Markdown catalog stub of all images currently tracked in
    /// the session, used in compaction checkpoints so the model retains handle
    /// awareness (`i#1`, `i#2`, ...) after earlier messages are summarized away.
    pub fn format_catalog_stub(&self) -> Option<String> {
        let entries = self.list_attachments();
        if entries.is_empty() {
            return None;
        }
        let mut out = String::from(
            "### Session Images Still Available\nReference any of these by handle (`i#N`) in `image_analyze`, `image_gen`, `image_ops`, `video_gen`, or `clipboard`:\n",
        );
        for e in entries {
            let lineage = e
                .parent_id
                .map(|p| format!(" ← `i#{p}`"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "- `i#{}` [{}] `{}` ({}x{}){lineage}",
                e.id,
                e.kind.as_str(),
                e.name,
                e.dimensions.0,
                e.dimensions.1
            );
        }
        Some(out.trim_end().to_string())
    }

    /// Stage raw image bytes directly into the registry, preserving native
    /// PNG/JPEG/WebP bytes without unnecessary re-encoding.
    ///
    /// User-initiated attachments (`Paste` / `Import`) default to queued for
    /// the next prompt; tool-captured `Screenshot` entries default to ref-only
    /// (`queued_for_prompt = false`) so tools never hijack the user's prompt tray.
    pub fn stage_bytes(
        &self,
        raw_bytes: &[u8],
        kind: ImageKind,
        parent_id: Option<u64>,
    ) -> Result<ImageAttachment> {
        let queued = matches!(kind, ImageKind::Paste | ImageKind::Import);
        self.stage_bytes_with_queued(raw_bytes, kind, parent_id, queued)
    }

    /// Stage raw image bytes with explicit `queued_for_prompt` control.
    ///
    /// When `kind == ImageKind::Screenshot`, only previously staged **unsent,
    /// unqueued** screenshots are evicted so already-sent or user-queued
    /// screenshots remain intact in `/images` and conversation history.
    pub fn stage_bytes_with_queued(
        &self,
        raw_bytes: &[u8],
        kind: ImageKind,
        parent_id: Option<u64>,
        queued_for_prompt: bool,
    ) -> Result<ImageAttachment> {
        let PreparedStagedImage {
            bytes: out_bytes,
            ext,
            mime,
            dims,
        } = prepare_staged_bytes(raw_bytes)?;
        let content_hash = sha256_hex(&out_bytes);
        let size_kb = (out_bytes.len() as u64 / 1024).max(1);

        let mut evicted_paths = Vec::new();
        let (id, name, out_path) = {
            let mut state = self.lock_state();
            if kind == ImageKind::Screenshot {
                state.entries.retain(|e| {
                    if e.kind == ImageKind::Screenshot && !e.sent && !e.queued_for_prompt {
                        if !e.is_external {
                            evicted_paths.push(e.path.clone());
                        }
                        false
                    } else {
                        true
                    }
                });
            }
            let id = state.next_id;
            state.next_id += 1;
            let name = format!("{}_{id:04}.{ext}", kind.file_prefix());
            let out_path = self.img_dir.join(&name);
            (id, name, out_path)
        };

        for old_path in evicted_paths {
            let _ = fs::remove_file(old_path);
        }

        fs::write(&out_path, &out_bytes)
            .with_context(|| format!("Failed to write staged image: {}", out_path.display()))?;

        let entry = ImageAttachment {
            id,
            path: out_path,
            name,
            kind,
            mime: mime.to_string(),
            dimensions: dims,
            size_kb,
            parent_id,
            is_external: false,
            content_hash,
            queued_for_prompt,
            sent: false,
            pinned: false,
        };

        self.lock_state().entries.push(entry.clone());
        self.bump_revision();
        Ok(entry)
    }

    /// Stage raw screenshot bytes directly (e.g. from CDP `browser screenshot`)
    /// as a ref-only session image (`queued_for_prompt = false`), evicting any
    /// prior unsent/unqueued screenshot without temp-file round-trips or PNG
    /// re-encoding.
    pub fn stage_screenshot_bytes(&self, raw_bytes: &[u8]) -> Result<ImageAttachment> {
        self.stage_bytes_with_queued(raw_bytes, ImageKind::Screenshot, None, false)
    }

    /// Read an image from the system clipboard and stage it with explicit
    /// `queued_for_prompt` control (`true` for user `Ctrl+V` paste; `false` for
    /// tool-initiated `clipboard read_image` ref-only capture).
    pub fn paste_clipboard_with_queued(&self, queued_for_prompt: bool) -> Result<ImageAttachment> {
        if let Some(bytes) = read_wayland_clipboard_image() {
            return self.stage_bytes_with_queued(&bytes, ImageKind::Paste, None, queued_for_prompt);
        }
        let img = read_image_from_clipboard()?;
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .context("Failed to encode clipboard image as PNG")?;
        self.stage_bytes_with_queued(&png_bytes, ImageKind::Paste, None, queued_for_prompt)
    }

    pub fn paste_clipboard(&self) -> Result<PathBuf> {
        Ok(self.paste_clipboard_with_queued(true)?.path)
    }

    pub fn import_file(&self, src: impl AsRef<Path>) -> Result<PathBuf> {
        let src = src.as_ref();
        let bytes =
            fs::read(src).with_context(|| format!("Cannot open image: {}", src.display()))?;
        let entry = self
            .stage_bytes_with_queued(&bytes, ImageKind::Import, None, true)
            .with_context(|| format!("Cannot open image: {}", src.display()))?;
        Ok(entry.path)
    }

    /// Stage a screenshot from a file path as a ref-only session image,
    /// evicting any previously staged unsent/unqueued screenshot first. Prefer
    /// [`Self::stage_screenshot_bytes`] when raw bytes are already in memory.
    pub fn stage_screenshot(&self, src: impl AsRef<Path>) -> Result<PathBuf> {
        let src = src.as_ref();
        let bytes =
            fs::read(src).with_context(|| format!("Cannot open image: {}", src.display()))?;
        let entry = self
            .stage_bytes_with_queued(&bytes, ImageKind::Screenshot, None, false)
            .with_context(|| format!("Cannot open image: {}", src.display()))?;
        Ok(entry.path)
    }

    /// Register an existing on-disk durable image (e.g. from `image_gen`,
    /// `image_ops`, `comfyui fetch_output`, or `video_gen` final frames) without
    /// duplicating its bytes into `img_dir`.
    pub fn register_external(
        &self,
        src: impl AsRef<Path>,
        kind: ImageKind,
        parent_id: Option<u64>,
    ) -> Result<ImageAttachment> {
        let src = src.as_ref();
        let canon = dunce::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
        if !canon.is_file() {
            bail!("Cannot register non-file image: {}", canon.display());
        }
        let meta = fs::metadata(&canon)
            .with_context(|| format!("Cannot inspect image: {}", canon.display()))?;
        let size_bytes = meta.len();
        let size_kb = (size_bytes / 1024).max(1);
        let dimensions = image::image_dimensions(&canon).unwrap_or((0, 0));
        let (mime, content_hash) = if size_bytes <= MAX_HASH_FILE_BYTES {
            match fs::read(&canon) {
                Ok(bytes) => (sniff_mime(&bytes, &canon).to_string(), sha256_hex(&bytes)),
                Err(_) => (mime_from_extension(&canon).to_string(), String::new()),
            }
        } else {
            (mime_from_extension(&canon).to_string(), String::new())
        };
        let name = canon
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("{}.png", kind.file_prefix()));

        let mut state = self.lock_state();
        if let Some(existing) = state.entries.iter().rev().find(|e| {
            e.is_external
                && e.path == canon
                && e.kind == kind
                && !content_hash.is_empty()
                && e.content_hash == content_hash
        }) {
            return Ok(existing.clone());
        }

        let id = state.next_id;
        state.next_id += 1;
        let entry = ImageAttachment {
            id,
            path: canon,
            name,
            kind,
            mime,
            dimensions,
            size_kb,
            parent_id,
            is_external: true,
            content_hash,
            queued_for_prompt: false,
            sent: false,
            pinned: false,
        };
        state.entries.push(entry.clone());
        drop(state);
        self.bump_revision();
        Ok(entry)
    }

    /// Same as [`Self::register_external`], but checks that the registry is
    /// still bound to `session_id` (if both are set) so background jobs from a
    /// previous session never pollute the active session's catalog.
    pub fn register_external_for_session(
        &self,
        session_id: Option<&str>,
        src: impl AsRef<Path>,
        kind: ImageKind,
        parent_id: Option<u64>,
    ) -> Option<ImageAttachment> {
        {
            let state = self.lock_state();
            if let (Some(active), Some(target)) = (state.session_id.as_deref(), session_id)
                && active != target
            {
                return None;
            }
        }
        self.register_external(src, kind, parent_id).ok()
    }

    /// Restore the session's image registry from persisted SQLite rows,
    /// preserving exact `#id` ordering, kinds, MIME types, lineage, accurate
    /// `sent` state (for both inline and external entries), and both inline
    /// blobs and durable external paths.
    pub fn restore_from_registry(
        &self,
        records: &[PersistedImageRecord],
        message_image_order: &[String],
        sent_image_ids: &HashSet<u64>,
    ) -> Vec<PathBuf> {
        self.clear();

        // Build deterministic ordering for legacy rows (`seq_id == 0`) using
        // their first appearance in chat messages, then row order.
        let msg_rank: HashMap<&str, usize> =
            message_image_order
                .iter()
                .enumerate()
                .fold(HashMap::new(), |mut acc, (idx, name)| {
                    acc.entry(name.as_str()).or_insert(idx);
                    acc
                });

        let mut indexed: Vec<(usize, &PersistedImageRecord)> = records.iter().enumerate().collect();
        indexed.sort_by_key(|(orig_idx, rec)| {
            if rec.seq_id > 0 {
                (0u8, rec.seq_id, *orig_idx)
            } else {
                let rank = msg_rank
                    .get(rec.name.as_str())
                    .copied()
                    .unwrap_or(usize::MAX) as u64;
                (1u8, rank, *orig_idx)
            }
        });

        let max_explicit_id = records.iter().map(|r| r.seq_id).max().unwrap_or(0);
        let mut next_legacy_id = max_explicit_id + 1;

        let mut restored_entries = Vec::new();
        let mut restored_inline_paths = Vec::new();
        let mut max_id = 0u64;

        for (idx, rec) in indexed {
            let id = if rec.seq_id > 0 {
                rec.seq_id
            } else {
                let assigned = next_legacy_id;
                next_legacy_id += 1;
                assigned
            };

            if let Some(ext_str) = rec
                .external_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let ext_path = PathBuf::from(ext_str);
                if !ext_path.is_file() {
                    continue;
                }
                let size_kb = fs::metadata(&ext_path)
                    .map(|m| (m.len() / 1024).max(1))
                    .unwrap_or(1);
                let dimensions = if rec.width > 0 && rec.height > 0 {
                    (rec.width, rec.height)
                } else {
                    image::image_dimensions(&ext_path).unwrap_or((0, 0))
                };
                let mime = if !rec.mime.is_empty() {
                    rec.mime.clone()
                } else {
                    mime_from_extension(&ext_path).to_string()
                };
                let kind = ImageKind::from_str_or_name(&rec.kind, &rec.name);
                let name = if !rec.name.is_empty() {
                    rec.name.clone()
                } else {
                    ext_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| format!("external_{id}.png"))
                };
                let was_sent = sent_image_ids.contains(&id) || msg_rank.contains_key(name.as_str());
                max_id = max_id.max(id);
                restored_entries.push(ImageAttachment {
                    id,
                    path: ext_path,
                    name,
                    kind,
                    mime,
                    dimensions,
                    size_kb,
                    parent_id: rec.parent_id,
                    is_external: true,
                    content_hash: rec.sha256.clone(),
                    queued_for_prompt: false,
                    sent: was_sent,
                    pinned: rec.pinned,
                });
                continue;
            }

            if rec.data.is_empty() {
                continue;
            }
            let safe_name = Path::new(&rec.name)
                .file_name()
                .and_then(|n| n.to_str())
                .map_or_else(|| format!("restored_{idx}.png"), String::from);
            let dest = self.img_dir.join(&safe_name);
            if fs::write(&dest, &rec.data).is_err() {
                continue;
            }

            let kind = ImageKind::from_str_or_name(&rec.kind, &safe_name);
            let dimensions = if rec.width > 0 && rec.height > 0 {
                (rec.width, rec.height)
            } else {
                image::image_dimensions(&dest).unwrap_or((0, 0))
            };
            let mime = if !rec.mime.is_empty() {
                rec.mime.clone()
            } else {
                sniff_mime(&rec.data, &dest).to_string()
            };
            let content_hash = if !rec.sha256.is_empty() {
                rec.sha256.clone()
            } else {
                sha256_hex(&rec.data)
            };
            let size_kb = (rec.data.len() as u64 / 1024).max(1);

            max_id = max_id.max(id);
            restored_inline_paths.push(dest.clone());
            restored_entries.push(ImageAttachment {
                id,
                path: dest,
                name: safe_name,
                kind,
                mime,
                dimensions,
                size_kb,
                parent_id: rec.parent_id,
                is_external: false,
                content_hash,
                queued_for_prompt: false,
                sent: true,
                pinned: rec.pinned,
            });
        }

        {
            let mut state = self.lock_state();
            state.entries = restored_entries;
            state.next_id = max_id + 1;
        }
        if !records.is_empty() {
            self.bump_revision();
        }
        restored_inline_paths
    }

    pub fn restore_from_bytes(&self, assets: &[(String, Vec<u8>)]) -> Vec<PathBuf> {
        let records: Vec<PersistedImageRecord> = assets
            .iter()
            .enumerate()
            .map(|(idx, (name, data))| PersistedImageRecord {
                name: name.clone(),
                data: data.clone(),
                seq_id: (idx as u64) + 1,
                kind: String::new(),
                mime: String::new(),
                width: 0,
                height: 0,
                sha256: String::new(),
                external_path: None,
                parent_id: None,
                pinned: false,
            })
            .collect();
        self.restore_from_registry(&records, &[], &HashSet::new())
    }

    pub fn clear(&self) {
        {
            let mut state = self.lock_state();
            state.entries.clear();
            state.next_id = 1;
        }
        self.vision_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        for entry in fs::read_dir(&self.img_dir).into_iter().flatten().flatten() {
            let _ = fs::remove_file(entry.path());
        }
        self.bump_revision();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use image::Rgb;

    fn make_png(dir: &Path) -> PathBuf {
        let p = dir.join("shot.png");
        ImageBuffer::from_fn(2, 3, |_, _| Rgba([255u8, 0, 0, 255]))
            .save(&p)
            .unwrap();
        p
    }

    fn make_jpeg(dir: &Path) -> PathBuf {
        let p = dir.join("photo.jpg");
        ImageBuffer::from_fn(4, 5, |x, y| Rgb([x as u8 * 40, y as u8 * 40, 128]))
            .save_with_format(&p, ImageFormat::Jpeg)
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
        let second = staging.stage_screenshot(&src).unwrap();

        assert!(second.exists());
        assert!(!first.exists(), "previous screenshot should be evicted");
        let shots: Vec<_> = staging
            .list_attachments()
            .into_iter()
            .filter(|a| a.kind == ImageKind::Screenshot)
            .collect();
        assert_eq!(shots.len(), 1);
        assert_eq!(shots[0].id, 2);
    }

    #[test]
    fn stage_screenshot_preserves_other_attachments() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::Builder::new()
            .prefix("archon-test-src")
            .tempdir()
            .unwrap();
        let src = make_png(src_dir.path());

        let imported = staging.import_file(&src).unwrap();
        staging.stage_screenshot(&src).unwrap();

        assert!(imported.exists(), "non-screenshot attachments must survive");
        assert_eq!(staging.attachment_paths().len(), 2);
    }

    #[test]
    fn attachment_paths_preserves_deterministic_order_and_ignores_external_outputs() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::Builder::new()
            .prefix("archon-test-paths")
            .tempdir()
            .unwrap();
        let src = make_png(src_dir.path());

        let first = staging.import_file(&src).unwrap();
        let second = staging.import_file(&src).unwrap();
        let generated = staging
            .register_external(&src, ImageKind::Generated, Some(1))
            .unwrap();
        // Stray non-registered files in img_dir are ignored.
        fs::write(staging.img_dir.join("notes.txt"), b"ignore me").unwrap();

        assert_eq!(staging.attachment_paths(), vec![first, second]);
        assert_eq!(staging.list_attachments().len(), 3);
        assert_eq!(generated.id, 3);
        assert_eq!(generated.parent_id, Some(1));
        assert!(generated.is_external);
        assert_eq!(
            staging.latest_by_kind(ImageKind::Generated).map(|e| e.id),
            Some(3)
        );
    }

    #[test]
    fn import_file_preserves_jpeg_bytes_verbatim_and_transcodes_bmp() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let jpg = make_jpeg(src_dir.path());
        let orig_bytes = fs::read(&jpg).unwrap();

        let staged_jpg = staging.import_file(&jpg).unwrap();
        assert_eq!(staged_jpg.extension().and_then(|e| e.to_str()), Some("jpg"));
        assert_eq!(fs::read(&staged_jpg).unwrap(), orig_bytes);
        let meta = staging.get_by_id(1).unwrap();
        assert_eq!(meta.mime, "image/jpeg");
        assert_eq!(meta.dimensions, (4, 5));

        let bmp = src_dir.path().join("raw.bmp");
        ImageBuffer::from_fn(3, 3, |_, _| Rgb([10u8, 20, 30]))
            .save_with_format(&bmp, ImageFormat::Bmp)
            .unwrap();
        let staged_bmp = staging.import_file(&bmp).unwrap();
        assert_eq!(staged_bmp.extension().and_then(|e| e.to_str()), Some("png"));
        assert_eq!(staging.get_by_id(2).unwrap().mime, "image/png");
    }

    #[test]
    fn register_external_for_session_guards_cross_session_writes() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let src = make_png(src_dir.path());

        staging.set_session_id(Some("session-a".into()));
        assert!(
            staging
                .register_external_for_session(Some("session-b"), &src, ImageKind::Generated, None)
                .is_none()
        );
        assert!(staging.list_attachments().is_empty());

        let ok = staging
            .register_external_for_session(Some("session-a"), &src, ImageKind::Generated, None)
            .unwrap();
        assert_eq!(ok.id, 1);
    }

    #[test]
    fn restore_from_registry_preserves_order_kinds_and_external_paths() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let png_path = make_png(src_dir.path());
        let jpg_path = make_jpeg(src_dir.path());
        let png_bytes = fs::read(&png_path).unwrap();

        let records = vec![
            PersistedImageRecord {
                name: "paste_0001.png".into(),
                data: png_bytes,
                seq_id: 1,
                kind: "paste".into(),
                mime: "image/png".into(),
                width: 2,
                height: 3,
                sha256: sha256_hex(&fs::read(&png_path).unwrap()),
                external_path: None,
                parent_id: None,
                pinned: false,
            },
            PersistedImageRecord {
                name: "photo.jpg".into(),
                data: Vec::new(),
                seq_id: 2,
                kind: "generated".into(),
                mime: "image/jpeg".into(),
                width: 4,
                height: 5,
                sha256: "abc".into(),
                external_path: Some(jpg_path.to_string_lossy().into_owned()),
                parent_id: Some(1),
                pinned: false,
            },
            PersistedImageRecord {
                name: "gone.png".into(),
                data: Vec::new(),
                seq_id: 3,
                kind: "generated".into(),
                mime: "image/png".into(),
                width: 10,
                height: 10,
                sha256: "def".into(),
                external_path: Some(
                    src_dir
                        .path()
                        .join("missing.png")
                        .to_string_lossy()
                        .into_owned(),
                ),
                parent_id: None,
                pinned: false,
            },
        ];

        let restored_inline = staging.restore_from_registry(&records, &[], &HashSet::new());
        assert_eq!(restored_inline.len(), 1);
        let list = staging.list_attachments();
        assert_eq!(list.len(), 2, "missing external file should be skipped");
        assert_eq!(list[0].id, 1);
        assert_eq!(list[0].kind, ImageKind::Paste);
        assert_eq!(list[1].id, 2);
        assert_eq!(list[1].kind, ImageKind::Generated);
        assert_eq!(list[1].parent_id, Some(1));
        assert!(list[1].is_external);

        // Next newly staged image continues cleanly from max_id + 1 (3).
        let next = staging
            .stage_screenshot_bytes(&fs::read(&png_path).unwrap())
            .unwrap();
        assert_eq!(next.id, 3);
    }

    #[test]
    fn revision_increments_on_mutations() {
        let staging = ImageStaging::new().unwrap();
        let src_dir = tempfile::Builder::new()
            .prefix("archon-test-rev")
            .tempdir()
            .unwrap();
        let src = make_png(src_dir.path());
        let bytes = fs::read(&src).unwrap();

        assert_eq!(staging.revision(), 0);

        staging.import_file(&src).unwrap();
        let r1 = staging.revision();
        assert!(r1 > 0);

        staging.stage_screenshot(&src).unwrap();
        let r2 = staging.revision();
        assert!(r2 > r1);

        staging.restore_from_bytes(&[("restored.png".into(), bytes)]);
        let r3 = staging.revision();
        assert!(r3 > r2);

        staging.clear();
        let r4 = staging.revision();
        assert!(r4 > r3);
    }

    #[test]
    fn prompt_tray_toggle_remove_and_requeue_external_image() {
        let staging = SessionImageRegistry::new().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let src = make_png(src_dir.path());
        let ext = make_jpeg(src_dir.path());

        let staged_path = staging.import_file(&src).unwrap(); // #1 (queued by default)
        let gen_entry = staging
            .register_external(&ext, ImageKind::Generated, Some(1))
            .unwrap(); // #2 (catalog-only by default)

        assert!(staging.get_by_id(1).unwrap().queued_for_prompt);
        assert!(!staging.get_by_id(2).unwrap().queued_for_prompt);

        // Toggle #2 into the prompt tray, then drain the tray.
        assert!(staging.toggle_queued(2).unwrap().queued_for_prompt);
        let taken = staging.take_queued_for_prompt();
        assert_eq!(taken.len(), 2);
        assert!(!staging.get_by_id(1).unwrap().queued_for_prompt);
        assert!(staging.get_by_id(1).unwrap().sent);
        assert!(!staging.get_by_id(2).unwrap().queued_for_prompt);
        assert!(staging.get_by_id(2).unwrap().sent);

        // Re-queuing an already-sent image puts it back in the tray.
        assert!(staging.set_queued(1, true).unwrap().queued_for_prompt);
        assert_eq!(staging.take_queued_for_prompt().len(), 1);

        // Removing a staged file deletes it from disk; removing an external entry preserves the file on disk.
        assert!(staging.remove_by_id(1).is_some());
        assert!(!staged_path.exists());
        assert!(staging.remove_by_id(gen_entry.id).is_some());
        assert!(ext.exists(), "external durable output must not be deleted");
        assert!(staging.list_attachments().is_empty());
    }

    #[test]
    fn vision_rendition_downscales_caches_and_formats_catalog_stub() {
        let staging = SessionImageRegistry::new().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let big_jpg = src_dir.path().join("big.jpg");
        ImageBuffer::from_fn(1600, 800, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 64])
        })
        .save_with_format(&big_jpg, ImageFormat::Jpeg)
        .unwrap();
        let bytes = fs::read(&big_jpg).unwrap();

        let rendition = encode_image_bytes_for_vision(&bytes, 800).unwrap();
        assert_eq!(rendition.orig_dims, (1600, 800));
        assert_eq!(rendition.sent_dims, (800, 400));
        assert_eq!(rendition.format_label, "jpeg");
        assert!(rendition.b64.starts_with("/9j/"));

        let cached1 = staging.vision_base64_cached("key-big", &bytes, 800);
        let cached2 = staging.vision_base64_cached("key-big", b"not-even-redecoded", 800);
        assert_eq!(cached1, rendition.b64);
        assert_eq!(cached1, cached2, "second call should hit the vision cache");

        staging.import_file(&big_jpg).unwrap();
        staging
            .register_external(&big_jpg, ImageKind::Generated, Some(1))
            .unwrap();
        let stub = staging.format_catalog_stub().unwrap();
        assert!(stub.contains("`i#1` [import]"), "{stub}");
        assert!(stub.contains("`i#2` [generated]"), "{stub}");
        assert!(stub.contains("← `i#1`"), "{stub}");
    }

    #[test]
    fn screenshot_option_a_is_ref_only_and_preserves_sent_screenshots() {
        let staging = SessionImageRegistry::new().unwrap();
        let src_dir = tempfile::tempdir().unwrap();
        let src = make_png(src_dir.path());
        let bytes = fs::read(&src).unwrap();

        // Option A: screenshots start ref-only (`queued_for_prompt == false`).
        let s1 = staging.stage_screenshot_bytes(&bytes).unwrap();
        assert_eq!(s1.id, 1);
        assert!(!s1.queued_for_prompt);

        // Manually queue & send #1 so it enters conversation history.
        staging.set_queued(1, true);
        let taken = staging.take_queued_for_prompt();
        assert_eq!(taken.len(), 1);
        assert!(staging.get_by_id(1).unwrap().sent);

        // Taking screenshot #2 must NOT evict already-sent screenshot #1.
        let s2 = staging.stage_screenshot_bytes(&bytes).unwrap();
        assert_eq!(s2.id, 2);
        assert!(!s2.queued_for_prompt);
        assert!(
            staging.get_by_id(1).is_some(),
            "sent screenshot #1 must survive"
        );
        assert!(s1.path.exists());

        // Taking screenshot #3 evicts unsent/unqueued #2 while still keeping #1.
        let s3 = staging.stage_screenshot_bytes(&bytes).unwrap();
        assert_eq!(s3.id, 3);
        assert!(staging.get_by_id(1).is_some());
        assert!(staging.get_by_id(2).is_none());
        assert!(!s2.path.exists());
        assert!(staging.get_by_id(3).is_some());
    }

    #[test]
    fn compute_image_visibility_tracks_queued_visible_pruned_and_ref_states() {
        use crate::session::ChatMessage;

        let make_entry = |id: u64, name: &str, queued: bool, sent: bool| ImageAttachment {
            id,
            path: PathBuf::from(format!("/tmp/{name}")),
            name: name.into(),
            kind: ImageKind::Import,
            mime: "image/png".into(),
            dimensions: (1600, 800),
            size_kb: 10,
            parent_id: None,
            is_external: false,
            content_hash: format!("h{id}"),
            queued_for_prompt: queued,
            sent,
            pinned: false,
        };

        let e1 = make_entry(1, "file_0001.png", false, true);
        let e2 = make_entry(2, "file_0002.png", false, true);
        let e3 = make_entry(3, "file_0003.png", true, true);
        let e4 = make_entry(4, "gen_0004.png", false, false);
        let e5 = make_entry(5, "paste_0005.png", true, false);

        let msgs = vec![
            ChatMessage {
                image_ids: Some(vec![1]),
                image_names: Some(vec!["file_0001.png".into()]),
                ..ChatMessage::new("user", "turn 1")
            },
            ChatMessage::new("assistant", "ok"),
            ChatMessage {
                image_ids: Some(vec![2]),
                image_names: Some(vec!["file_0002.png".into()]),
                ..ChatMessage::new("user", "turn 2")
            },
            ChatMessage::new("assistant", "ok"),
            ChatMessage {
                image_ids: Some(vec![3]),
                image_names: Some(vec!["file_0003.png".into()]),
                ..ChatMessage::new("user", "turn 3")
            },
        ];

        // With max_inline_image_turns = 2, turn 1 (#1) is pruned, turns 2 & 3 (#2, #3) are visible.
        assert_eq!(
            compute_image_visibility(&e1, &msgs, 2),
            ImageVisibility::Ref {
                pruned_from_user_turn: Some(1)
            }
        );
        assert!(!is_image_visible_to_model(1, &e1.name, &msgs, 2));

        assert_eq!(
            compute_image_visibility(&e2, &msgs, 2),
            ImageVisibility::Visible {
                last_sent_user_turn: 2,
                turns_until_prune: Some(1)
            }
        );
        assert!(is_image_visible_to_model(2, &e2.name, &msgs, 2));

        // #3 is visible AND re-queued -> Queued { also_visible: true } and still visible.
        assert_eq!(
            compute_image_visibility(&e3, &msgs, 2),
            ImageVisibility::Queued { also_visible: true }
        );
        assert!(is_image_visible_to_model(3, &e3.name, &msgs, 2));

        // #4 never sent -> Ref { pruned_from_user_turn: None }.
        assert_eq!(
            compute_image_visibility(&e4, &msgs, 2),
            ImageVisibility::Ref {
                pruned_from_user_turn: None
            }
        );

        // #5 newly queued, never sent -> Queued { also_visible: false }.
        assert_eq!(
            compute_image_visibility(&e5, &msgs, 2),
            ImageVisibility::Queued {
                also_visible: false
            }
        );

        // Unlimited window (`max_inline_image_turns = 0`) keeps #1 visible with None countdown.
        assert_eq!(
            compute_image_visibility(&e1, &msgs, 0),
            ImageVisibility::Visible {
                last_sent_user_turn: 1,
                turns_until_prune: None
            }
        );

        // Vision downscale dimension helper matches 1600x800 @ 1280 -> 1280x640.
        assert_eq!(vision_target_dims((1600, 800), 1280), (1280, 640));
        assert_eq!(vision_target_dims((800, 600), 1280), (800, 600));
        assert_eq!(vision_target_dims((1600, 800), 0), (1600, 800));
    }
}
