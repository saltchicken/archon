//! Inline image decoding, caching, sizing, and terminal graphics rendering for
//! the ratatui conversation window.
//!
//! Uses a three-tier cache so long conversations with many images (or many
//! non-existent `.png` filenames in prose) never thrash:
//! 1. **Negative cache** (`failed`, up to 512 entries): remembers missing or
//!    invalid paths per message generation without competing with real images.
//! 2. **Header dimension cache** (`dims`, up to 512 entries): reads only image
//!    headers via `ImageReader::into_dimensions()` so layout reserves exact
//!    row heights for every image in history without decoding pixels.
//! 3. **Encoded protocol LRU cache** (`protocols`, up to 24 entries): holds
//!    decoded `Arc<DynamicImage>` + `ratatui-image` [`SlicedProtocol`]s only
//!    for images actually rendered in the visible viewport.

use crate::config::VideoPreviewSettings;
use image::{DynamicImage, ImageReader, imageops::FilterType};
use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect, Size},
    style::{Modifier, Style},
    widgets::Widget,
};
use ratatui_image::{
    FontSize, Resize,
    picker::{Picker, cap_parser::QueryStdioOptions},
    sliced::{SignedPosition, SlicedImage, SlicedProtocol},
};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};
use tokio::sync::{Semaphore, mpsc::UnboundedSender};

use super::{
    markdown::InlineMediaKind,
    theme,
    video_preview::{self, VideoPreviewError},
};

/// Maximum number of decoded & terminal-encoded images kept in memory at once.
const MAX_CACHED_PROTOCOLS: usize = 24;

/// Maximum number of lightweight image header dimension entries kept in memory.
const MAX_DIM_ENTRIES: usize = 512;

/// Maximum number of negative-cached (missing/unreadable) paths kept in memory.
const MAX_FAILED_ENTRIES: usize = 512;

/// Safety cap on raw image file size read from disk (50 MiB).
const MAX_IMAGE_FILE_BYTES: u64 = 50 * 1024 * 1024;

/// Maximum concurrent `ffprobe`/`ffmpeg` contact-sheet extractions in flight.
const MAX_CONCURRENT_VIDEO_PREVIEWS: usize = 2;

/// Resize filter used when downscaling embedded conversation images.
const IMAGE_RESIZE: Resize = Resize::Fit(Some(FilterType::Triangle));

/// An image (or video contact-sheet preview) scheduled for rendering inside
/// the conversation viewport.
#[derive(Debug, Clone)]
pub(crate) struct EmbeddedImagePlacement {
    /// Visual row index in the full (unscrolled) conversation line buffer.
    pub visual_y: usize,
    /// Horizontal cell offset inside `chat_inner_area` (centered within the
    /// message body width).
    pub x_offset: u16,
    /// Target cell width reserved in the conversation layout.
    pub width: u16,
    /// Target cell height reserved in the conversation layout.
    pub height: u16,
    /// Viewport bounding box (in cells) this placement was sized against.
    pub bounds: Size,
    /// Resolved filesystem path of the referenced media (image or video), used
    /// as the cache key.
    pub path: PathBuf,
    /// Whether this placement is a raster image or a video contact-sheet grid.
    pub kind: InlineMediaKind,
}

/// Message sent from a background worker back to the TUI event loop once an
/// image or video contact sheet finishes decoding and encoding.
pub(super) struct ImageLoadResult {
    path: PathBuf,
    epoch: u64,
    req_id: u64,
    file_sig: FileSig,
    bounds: Size,
    /// Cached contact-sheet PNG path when `path` is a video.
    preview_png: Option<PathBuf>,
    /// True when `ffprobe`/`ffmpeg` was missing from `PATH`.
    tools_unavailable: bool,
    outcome: Result<EncodedImage, String>,
}

pub(super) type FileSig = (Option<SystemTime>, u64);

struct EncodedImage {
    source: Arc<DynamicImage>,
    protocol: SlicedProtocol,
    size: Size,
}

struct DimEntry {
    file_sig: FileSig,
    checked_gen: u64,
    /// `Some((w, h))` once image or contact-sheet PNG header dimensions are
    /// known; `None` while an uncached video preview has not been generated yet.
    pixels: Option<(u32, u32)>,
    /// For video placements whose contact sheet exists on disk, the cached PNG path.
    preview_png: Option<PathBuf>,
    last_used: u64,
}

struct FailedEntry {
    generation: u64,
    last_used: u64,
}

enum ProtocolEntry {
    Ready {
        source: Arc<DynamicImage>,
        file_sig: FileSig,
        bounds: Size,
        protocol: SlicedProtocol,
        size: Size,
        /// Tracks whether a Kitty protocol instance has been rendered at least
        /// once without an overlay covering its top-left transmit cell.
        kitty_transmitted: bool,
        /// Pending resize re-encode request `(req_id, target_bounds)`.
        pending_resize: Option<(u64, Size)>,
        last_used: u64,
    },
    Loading {
        req_id: u64,
        file_sig: FileSig,
        bounds: Size,
        last_used: u64,
    },
}

impl ProtocolEntry {
    fn last_used(&self) -> u64 {
        match self {
            Self::Ready { last_used, .. } | Self::Loading { last_used, .. } => *last_used,
        }
    }
}

/// Query the terminal for graphics protocol support (Kitty, Sixel, iTerm2) and
/// cell pixel dimensions, falling back cleanly to Unicode halfblocks.
///
/// Must be called **before** enabling mouse capture or creating crossterm's
/// `EventStream` so stdin replies are not raced.
pub(super) fn query_terminal_picker() -> Picker {
    let mut options = QueryStdioOptions::default();
    #[cfg(not(windows))]
    {
        options.kitty_shared_memory_object = QueryStdioOptions::probe_kitty_smo();
    }
    match Picker::from_query_stdio_with_options(options) {
        Ok(picker) => {
            tracing::info!(
                protocol = ?picker.protocol_type(),
                font_size = ?picker.font_size(),
                "Initialized terminal image protocol"
            );
            picker
        }
        Err(e) => {
            tracing::warn!("Terminal image protocol query failed, falling back to halfblocks: {e}");
            Picker::halfblocks()
        }
    }
}

/// Expand a leading `~/` against `home`.
fn expand_tilde_with_home(path: &str, home: Option<&str>) -> String {
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = home
        && !home.is_empty()
    {
        let home = home.trim_end_matches('/');
        return format!("{home}/{rest}");
    }
    path.to_string()
}

/// Resolve a raw local media path (image or video) extracted from message text
/// against `$HOME` (for `~/...`) or `workspace_root` (for relative paths).
pub(super) fn resolve_local_media_path(raw: &str, workspace_root: &Path) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok();
    resolve_local_media_path_with_home(raw, workspace_root, home.as_deref())
}

fn resolve_local_media_path_with_home(
    raw: &str,
    workspace_root: &Path,
    home: Option<&str>,
) -> Option<PathBuf> {
    let cleaned = raw
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim();
    if cleaned.is_empty() {
        return None;
    }
    let expanded = expand_tilde_with_home(cleaned, home);
    let candidate = PathBuf::from(&expanded);
    if candidate.is_absolute() {
        Some(candidate)
    } else {
        Some(workspace_root.join(candidate))
    }
}

/// Returns `true` if `text` references at least one existing local raster image
/// file on disk (used to keep image-producing tool outputs expanded by default).
pub(super) fn text_has_existing_local_image(text: &str, workspace_root: &Path) -> bool {
    super::markdown::extract_image_refs(text)
        .into_iter()
        .filter_map(|raw| resolve_local_media_path(&raw, workspace_root))
        .any(|p| std::fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// Compute the target bounding box (in terminal cells) for an embedded image
/// given the available chat body width and chat viewport height.
pub(super) fn target_image_bounds(available_width: usize, chat_view_height: usize) -> Size {
    let max_w = (available_width.min(usize::from(u16::MAX)) as u16).max(1);
    // Aim for ~65% of the viewport height (clamped to [8, 32] rows and never
    // exceeding the viewport minus 2 rows) so generated images are crisp and
    // prominent while still fitting alongside their message header and caption.
    let desired_h = (chat_view_height.saturating_mul(65) / 100).clamp(8, 32);
    let cap_h = chat_view_height.saturating_sub(2).max(4);
    let max_h = (desired_h.min(cap_h).min(usize::from(u16::MAX)) as u16).max(1);
    Size::new(max_w, max_h)
}

/// Pure calculation matching `ratatui_image::Resize::Fit`'s cell sizing so
/// off-screen images reserve exact row counts from header dimensions alone.
fn fit_size_for_pixels(img_w: u32, img_h: u32, font_size: FontSize, available: Size) -> Size {
    if img_w == 0
        || img_h == 0
        || font_size.width == 0
        || font_size.height == 0
        || available.width == 0
        || available.height == 0
    {
        return Size::new(0, 0);
    }
    let max_px_w = u32::from(available.width).saturating_mul(u32::from(font_size.width));
    let max_px_h = u32::from(available.height).saturating_mul(u32::from(font_size.height));
    let nwidth = max_px_w.min(img_w);
    let nheight = max_px_h.min(img_h);
    let wratio = f64::from(nwidth) / f64::from(img_w);
    let hratio = f64::from(nheight) / f64::from(img_h);
    let ratio = wratio.min(hratio);
    let fitted_w = ((f64::from(img_w) * ratio).round() as u64).max(1) as u32;
    let fitted_h = ((f64::from(img_h) * ratio).round() as u64).max(1) as u32;
    let cols = (fitted_w as f32 / f32::from(font_size.width)).ceil() as u16;
    let rows = (fitted_h as f32 / f32::from(font_size.height)).ceil() as u16;
    Size::new(cols.min(available.width), rows.min(available.height))
}

fn rects_intersect(a: Rect, b: Rect) -> bool {
    a.width > 0
        && a.height > 0
        && b.width > 0
        && b.height > 0
        && a.x < b.right()
        && b.x < a.right()
        && a.y < b.bottom()
        && b.y < a.bottom()
}

fn read_file_sig_with_cap(path: &Path, max_bytes: u64) -> Option<FileSig> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > max_bytes {
        return None;
    }
    Some((meta.modified().ok(), meta.len()))
}

fn read_header_dimensions(path: &Path) -> Option<(u32, u32)> {
    let (w, h) = ImageReader::open(path)
        .ok()?
        .with_guessed_format()
        .ok()?
        .into_dimensions()
        .ok()?;
    (w > 0 && h > 0).then_some((w, h))
}

fn encode_sliced(
    picker: &Picker,
    source: Arc<DynamicImage>,
    bounds: Size,
) -> Result<EncodedImage, String> {
    let protocol = SlicedProtocol::new_with_resize(picker, (*source).clone(), bounds, IMAGE_RESIZE)
        .map_err(|e| format!("Failed to encode terminal image: {e}"))?;
    let size = protocol.size();
    if size.width == 0 || size.height == 0 {
        return Err("Encoded image has zero dimensions".into());
    }
    Ok(EncodedImage {
        source,
        protocol,
        size,
    })
}

fn decode_and_encode(picker: &Picker, path: &Path, bounds: Size) -> Result<EncodedImage, String> {
    let reader = ImageReader::open(path)
        .map_err(|e| format!("Cannot open image '{}': {e}", path.display()))?
        .with_guessed_format()
        .map_err(|e| format!("Cannot identify image format '{}': {e}", path.display()))?;
    let img = reader
        .decode()
        .map_err(|e| format!("Cannot decode image '{}': {e}", path.display()))?;
    encode_sliced(picker, Arc::new(img), bounds)
}

struct ModalPreviewEntry {
    path: PathBuf,
    file_sig: FileSig,
    bounds: Size,
    protocol: SlicedProtocol,
    size: Size,
}

/// Three-tier cache of negative lookups, lightweight header dimensions, and
/// heavy viewport-scoped encoded terminal graphics protocols (shared across
/// both local raster images and generated video contact sheets).
pub(crate) struct InlineImageCache {
    picker: Picker,
    tx: Option<UnboundedSender<ImageLoadResult>>,
    failed: HashMap<PathBuf, FailedEntry>,
    dims: HashMap<PathBuf, DimEntry>,
    protocols: HashMap<PathBuf, ProtocolEntry>,
    /// Dedicated single-slot preview cache for the Images state modal so modal
    /// thumbnail bounds never thrash chat-viewport protocol entries.
    modal_preview: Option<ModalPreviewEntry>,
    video_preview: VideoPreviewSettings,
    video_cache_dir: PathBuf,
    video_semaphore: Arc<Semaphore>,
    /// Set once `ffprobe`/`ffmpeg` returns `ErrorKind::NotFound` so we stop
    /// attempting video previews for the rest of the session.
    video_tools_unavailable: bool,
    /// Incremented on `on_messages_changed()` so overwritten/newly-created files
    /// are re-checked once per message update.
    generation: u64,
    /// Incremented on `clear()` / `set_picker()` so stale in-flight worker
    /// results from prior sessions or pickers are dropped in `apply_loaded`.
    epoch: u64,
    /// Monotonic counter for per-request IDs to reject superseded workers.
    next_req_id: u64,
    /// Monotonic counter for LRU tracking.
    access_seq: u64,
}

impl Default for InlineImageCache {
    fn default() -> Self {
        Self {
            picker: Picker::halfblocks(),
            tx: None,
            failed: HashMap::new(),
            dims: HashMap::new(),
            protocols: HashMap::new(),
            modal_preview: None,
            video_preview: VideoPreviewSettings::default(),
            video_cache_dir: video_preview::default_cache_dir(),
            video_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_VIDEO_PREVIEWS)),
            video_tools_unavailable: false,
            generation: 0,
            epoch: 0,
            next_req_id: 0,
            access_seq: 0,
        }
    }
}

impl InlineImageCache {
    pub(super) fn set_picker(&mut self, picker: Picker) {
        self.picker = picker;
        // Encoded protocols depend on the terminal protocol type & font size.
        self.protocols.clear();
        self.modal_preview = None;
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub(super) fn set_sender(&mut self, tx: UnboundedSender<ImageLoadResult>) {
        self.tx = Some(tx);
    }

    pub(super) fn set_video_preview(&mut self, settings: VideoPreviewSettings) {
        if self.video_preview != settings {
            self.video_preview = settings;
            // Clear cached entries so changed grid dimensions or size limits
            // take effect immediately on the next draw.
            self.failed.clear();
            self.dims.clear();
            self.protocols.clear();
            self.generation = self.generation.wrapping_add(1);
            self.epoch = self.epoch.wrapping_add(1);
        }
    }

    #[cfg(test)]
    pub(super) fn set_video_cache_dir(&mut self, dir: PathBuf) {
        self.video_cache_dir = dir;
    }

    /// Return the filesystem path of a raster image suitable for clipboard copy
    /// (for images, the image itself; for videos, the cached contact-sheet PNG
    /// once generated).
    pub(super) fn copyable_image_path(
        &self,
        path: &Path,
        kind: InlineMediaKind,
    ) -> Option<PathBuf> {
        match kind {
            InlineMediaKind::Image => Some(path.to_path_buf()),
            InlineMediaKind::Video => self
                .dims
                .get(path)
                .and_then(|d| d.preview_png.as_ref())
                .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0))
                .cloned(),
        }
    }

    /// Notify the cache that conversation messages changed so previously
    /// missing or overwritten paths are re-checked on the next draw.
    pub(super) fn on_messages_changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    pub(super) fn clear(&mut self) {
        self.failed.clear();
        self.dims.clear();
        self.protocols.clear();
        self.modal_preview = None;
        self.generation = self.generation.wrapping_add(1);
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub(super) fn clear_modal_preview(&mut self) {
        self.modal_preview = None;
    }

    /// Render a centered thumbnail preview of `path` inside `area` for the
    /// Images modal, caching the encoded protocol in a dedicated single-slot
    /// entry so it never contends with chat-viewport placements.
    ///
    /// Returns `true` if the image was rendered, or `false` if the file is
    /// missing, oversized, or unreadable.
    pub(super) fn render_modal_preview(
        &mut self,
        path: &Path,
        area: Rect,
        buf: &mut Buffer,
    ) -> bool {
        if area.width == 0 || area.height == 0 {
            return false;
        }
        let Some(file_sig) = read_file_sig_with_cap(path, MAX_IMAGE_FILE_BYTES) else {
            return false;
        };
        let bounds = Size::new(area.width, area.height);
        let cache_hit = self.modal_preview.as_ref().is_some_and(|entry| {
            entry.path == path && entry.file_sig == file_sig && entry.bounds == bounds
        });

        if !cache_hit {
            let cached_source = match self.protocols.get(path) {
                Some(ProtocolEntry::Ready {
                    source,
                    file_sig: cached_sig,
                    ..
                }) if *cached_sig == file_sig => Some(Arc::clone(source)),
                _ => None,
            };
            let encoded = match cached_source {
                Some(source) => encode_sliced(&self.picker, source, bounds),
                None => decode_and_encode(&self.picker, path, bounds),
            };
            let Ok(encoded) = encoded else {
                return false;
            };
            self.modal_preview = Some(ModalPreviewEntry {
                path: path.to_path_buf(),
                file_sig,
                bounds,
                protocol: encoded.protocol,
                size: encoded.size,
            });
        }

        let Some(entry) = self.modal_preview.as_ref() else {
            return false;
        };
        let pos_x = i16::try_from(area.width.saturating_sub(entry.size.width) / 2).unwrap_or(0);
        let pos_y = i16::try_from(area.height.saturating_sub(entry.size.height) / 2).unwrap_or(0);
        let widget = SlicedImage::new(&entry.protocol, SignedPosition::from((pos_x, pos_y)));
        widget.render(area, buf);
        true
    }

    /// Compute the exact cell dimensions to reserve during layout for a local
    /// raster image without decoding pixels.
    #[cfg(test)]
    pub(super) fn layout_size(&mut self, path: &Path, bounds: Size) -> Option<Size> {
        self.layout_size_for_media(path, InlineMediaKind::Image, bounds)
    }

    /// Compute the cell dimensions to reserve during layout for `path` (raster
    /// image or video contact sheet) without decoding pixels or spawning
    /// `ffmpeg` synchronously.
    ///
    /// Returns `None` if `path` does not exist, exceeds size limits, or video
    /// previews are disabled/unavailable.
    pub(super) fn layout_size_for_media(
        &mut self,
        path: &Path,
        kind: InlineMediaKind,
        bounds: Size,
    ) -> Option<Size> {
        if kind == InlineMediaKind::Video
            && (!self.video_preview.enabled || self.video_tools_unavailable)
        {
            return None;
        }

        let max_bytes = match kind {
            InlineMediaKind::Image => MAX_IMAGE_FILE_BYTES,
            InlineMediaKind::Video => self.video_preview.effective_max_file_bytes(),
        };

        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;

        // 1. Check lightweight header dimension cache first.
        let mut stale_dim = false;
        if let Some(dim) = self.dims.get_mut(path) {
            dim.last_used = seq;
            if dim.checked_gen != self.generation {
                dim.checked_gen = self.generation;
                if read_file_sig_with_cap(path, max_bytes) != Some(dim.file_sig) {
                    stale_dim = true;
                }
            }
            if !stale_dim {
                // Prefer the authoritative encoded size when already decoded for
                // these exact bounds and file signature.
                if let Some(ProtocolEntry::Ready {
                    file_sig,
                    bounds: proto_bounds,
                    size,
                    ..
                }) = self.protocols.get(path)
                    && *file_sig == dim.file_sig
                    && *proto_bounds == bounds
                {
                    return Some(*size);
                }
                if let Some((pixel_width, pixel_height)) = dim.pixels {
                    let size = fit_size_for_pixels(
                        pixel_width,
                        pixel_height,
                        self.picker.font_size(),
                        bounds,
                    );
                    return (size.width > 0 && size.height > 0).then_some(size);
                }
                // Video exists on disk but contact sheet has not been generated
                // yet: reserve a compact single-row placeholder until visible
                // rendering generates it asynchronously.
                return Some(video_placeholder_size(bounds));
            }
        }

        if stale_dim {
            self.dims.remove(path);
            self.protocols.remove(path);
        }

        // 2. Check negative cache (never competes with real images).
        if let Some(failed) = self.failed.get_mut(path) {
            if failed.generation == self.generation {
                failed.last_used = seq;
                return None;
            }
            self.failed.remove(path);
        }

        // 3. First sight (or re-check after messages changed).
        let Some(file_sig) = read_file_sig_with_cap(path, max_bytes) else {
            self.insert_failed(path.to_path_buf(), seq);
            return None;
        };

        match kind {
            InlineMediaKind::Image => {
                let Some((pixel_width, pixel_height)) = read_header_dimensions(path) else {
                    self.insert_failed(path.to_path_buf(), seq);
                    return None;
                };

                self.dims.insert(
                    path.to_path_buf(),
                    DimEntry {
                        file_sig,
                        checked_gen: self.generation,
                        pixels: Some((pixel_width, pixel_height)),
                        preview_png: None,
                        last_used: seq,
                    },
                );
                self.evict_dims_if_needed();

                let size =
                    fit_size_for_pixels(pixel_width, pixel_height, self.picker.font_size(), bounds);
                (size.width > 0 && size.height > 0).then_some(size)
            }
            InlineMediaKind::Video => {
                let cache_path = video_preview::cache_path_for(
                    &self.video_cache_dir,
                    path,
                    file_sig,
                    &self.video_preview,
                );
                // If a valid contact-sheet PNG already exists in the disk cache,
                // read its header synchronously so layout reserves the exact
                // height immediately with zero placeholder jump.
                if let Some((pixel_width, pixel_height)) = read_header_dimensions(&cache_path) {
                    self.dims.insert(
                        path.to_path_buf(),
                        DimEntry {
                            file_sig,
                            checked_gen: self.generation,
                            pixels: Some((pixel_width, pixel_height)),
                            preview_png: Some(cache_path),
                            last_used: seq,
                        },
                    );
                    self.evict_dims_if_needed();
                    let size = fit_size_for_pixels(
                        pixel_width,
                        pixel_height,
                        self.picker.font_size(),
                        bounds,
                    );
                    return (size.width > 0 && size.height > 0).then_some(size);
                }

                // Not cached on disk yet: reserve a compact 1-row placeholder;
                // actual ffprobe/ffmpeg work is spawned lazily in render_placement
                // only when this video scrolls into the visible viewport.
                self.dims.insert(
                    path.to_path_buf(),
                    DimEntry {
                        file_sig,
                        checked_gen: self.generation,
                        pixels: None,
                        preview_png: None,
                        last_used: seq,
                    },
                );
                self.evict_dims_if_needed();
                Some(video_placeholder_size(bounds))
            }
        }
    }

    fn alloc_req_id(&mut self) -> u64 {
        self.next_req_id = self.next_req_id.wrapping_add(1);
        self.next_req_id
    }

    fn spawn_decode(
        &mut self,
        cache_key: PathBuf,
        image_path: PathBuf,
        preview_png: Option<PathBuf>,
        file_sig: FileSig,
        bounds: Size,
        seq: u64,
    ) {
        let Some(tx) = self.tx.clone() else {
            return;
        };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let req_id = self.alloc_req_id();
        let epoch = self.epoch;
        self.protocols.insert(
            cache_key.clone(),
            ProtocolEntry::Loading {
                req_id,
                file_sig,
                bounds,
                last_used: seq,
            },
        );
        self.evict_protocols_if_needed();

        let picker = self.picker.clone();
        handle.spawn_blocking(move || {
            let outcome = decode_and_encode(&picker, &image_path, bounds);
            let _ = tx.send(ImageLoadResult {
                path: cache_key,
                epoch,
                req_id,
                file_sig,
                bounds,
                preview_png,
                tools_unavailable: false,
                outcome,
            });
        });
    }

    fn spawn_video_preview(
        &mut self,
        video_path: PathBuf,
        file_sig: FileSig,
        bounds: Size,
        seq: u64,
    ) {
        let Some(tx) = self.tx.clone() else {
            return;
        };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let req_id = self.alloc_req_id();
        let epoch = self.epoch;
        self.protocols.insert(
            video_path.clone(),
            ProtocolEntry::Loading {
                req_id,
                file_sig,
                bounds,
                last_used: seq,
            },
        );
        self.evict_protocols_if_needed();

        let picker = self.picker.clone();
        let settings = self.video_preview.clone();
        let cache_path =
            video_preview::cache_path_for(&self.video_cache_dir, &video_path, file_sig, &settings);
        let semaphore = Arc::clone(&self.video_semaphore);

        handle.spawn(async move {
            let Ok(_permit) = semaphore.acquire_owned().await else {
                return;
            };
            match video_preview::generate_contact_sheet(&video_path, &cache_path, &settings).await {
                Ok(png_path) => {
                    let decode_path = png_path.clone();
                    let outcome = tokio::task::spawn_blocking(move || {
                        decode_and_encode(&picker, &decode_path, bounds)
                    })
                    .await
                    .unwrap_or_else(|e| Err(format!("Video preview decode task panicked: {e}")));
                    let _ = tx.send(ImageLoadResult {
                        path: video_path,
                        epoch,
                        req_id,
                        file_sig,
                        bounds,
                        preview_png: Some(png_path),
                        tools_unavailable: false,
                        outcome,
                    });
                }
                Err(VideoPreviewError::ToolsUnavailable(msg)) => {
                    let _ = tx.send(ImageLoadResult {
                        path: video_path,
                        epoch,
                        req_id,
                        file_sig,
                        bounds,
                        preview_png: None,
                        tools_unavailable: true,
                        outcome: Err(msg),
                    });
                }
                Err(VideoPreviewError::Failed(msg)) => {
                    let _ = tx.send(ImageLoadResult {
                        path: video_path,
                        epoch,
                        req_id,
                        file_sig,
                        bounds,
                        preview_png: None,
                        tools_unavailable: false,
                        outcome: Err(msg),
                    });
                }
            }
        });
    }

    fn spawn_reencode(
        &mut self,
        path: PathBuf,
        source: Arc<DynamicImage>,
        preview_png: Option<PathBuf>,
        file_sig: FileSig,
        bounds: Size,
    ) -> Option<u64> {
        let tx = self.tx.clone()?;
        let handle = tokio::runtime::Handle::try_current().ok()?;
        let req_id = self.alloc_req_id();
        let epoch = self.epoch;
        let picker = self.picker.clone();
        handle.spawn_blocking(move || {
            let outcome = encode_sliced(&picker, source, bounds);
            let _ = tx.send(ImageLoadResult {
                path,
                epoch,
                req_id,
                file_sig,
                bounds,
                preview_png,
                tools_unavailable: false,
                outcome,
            });
        });
        Some(req_id)
    }

    /// Apply a completed background decode/encode result. Returns `true` if the
    /// UI should redraw, or `false` if the result is stale and was dropped.
    pub(super) fn apply_loaded(&mut self, res: ImageLoadResult) -> bool {
        if res.epoch != self.epoch {
            return false;
        }

        // Verify this completion still matches the active pending request for
        // `res.path` so superseded decode/reencode jobs cannot clobber newer state.
        let latest_wanted = match self.protocols.get(&res.path) {
            Some(ProtocolEntry::Loading { req_id, bounds, .. }) if *req_id == res.req_id => {
                (*bounds != res.bounds).then_some(*bounds)
            }
            Some(ProtocolEntry::Ready {
                pending_resize: Some((req_id, wanted)),
                ..
            }) if *req_id == res.req_id => (*wanted != res.bounds).then_some(*wanted),
            _ => return false,
        };

        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;

        match res.outcome {
            Ok(encoded) => {
                let pixel_dims = (encoded.source.width(), encoded.source.height());
                let preview_png = res
                    .preview_png
                    .or_else(|| self.dims.get(&res.path).and_then(|d| d.preview_png.clone()));
                if let Some(dim) = self.dims.get_mut(&res.path) {
                    dim.file_sig = res.file_sig;
                    dim.checked_gen = self.generation;
                    dim.pixels = Some(pixel_dims);
                    if preview_png.is_some() {
                        dim.preview_png = preview_png.clone();
                    }
                    dim.last_used = seq;
                } else {
                    self.dims.insert(
                        res.path.clone(),
                        DimEntry {
                            file_sig: res.file_sig,
                            checked_gen: self.generation,
                            pixels: Some(pixel_dims),
                            preview_png: preview_png.clone(),
                            last_used: seq,
                        },
                    );
                    self.evict_dims_if_needed();
                }

                let source_for_followup = latest_wanted.map(|_| Arc::clone(&encoded.source));
                let pending_resize = match (latest_wanted, source_for_followup) {
                    (Some(wanted), Some(src)) => self
                        .spawn_reencode(res.path.clone(), src, preview_png, res.file_sig, wanted)
                        .map(|id| (id, wanted)),
                    _ => None,
                };

                self.protocols.insert(
                    res.path,
                    ProtocolEntry::Ready {
                        source: encoded.source,
                        file_sig: res.file_sig,
                        bounds: res.bounds,
                        protocol: encoded.protocol,
                        size: encoded.size,
                        kitty_transmitted: false,
                        pending_resize,
                        last_used: seq,
                    },
                );
                self.evict_protocols_if_needed();
                true
            }
            Err(err) => {
                if res.tools_unavailable {
                    if !self.video_tools_unavailable {
                        tracing::info!("{err}");
                    }
                    self.video_tools_unavailable = true;
                } else {
                    tracing::debug!(
                        path = %res.path.display(),
                        error = %err,
                        "Skipping inline media preview that could not be decoded"
                    );
                }
                self.protocols.remove(&res.path);
                self.dims.remove(&res.path);
                self.insert_failed(res.path, seq);
                true
            }
        }
    }

    /// Render a single scheduled image placement into `buf`, respecting vertical
    /// scroll clipping, sticky headers, and overlaying modals.
    ///
    /// Full decoding / protocol encoding is triggered lazily **only** for
    /// placements that intersect the visible viewport.
    pub(super) fn render_placement(
        &mut self,
        placement: &EmbeddedImagePlacement,
        viewport: Rect,
        viewport_top_visual_y: usize,
        overlays: &[Rect],
        buf: &mut Buffer,
    ) {
        if viewport.width == 0 || viewport.height == 0 {
            return;
        }
        let rel_y = placement.visual_y as isize - viewport_top_visual_y as isize;
        if rel_y + placement.height as isize <= 0 || rel_y >= viewport.height as isize {
            return;
        }
        let Ok(pos_y) = i16::try_from(rel_y) else {
            return;
        };
        let pos_x = i16::try_from(placement.x_offset).unwrap_or(0);

        let clipped_top = (-rel_y).max(0) as u16;
        let screen_y = viewport.y.saturating_add(rel_y.max(0) as u16);
        let avail_h = viewport.bottom().saturating_sub(screen_y);
        let visible_h = placement.height.saturating_sub(clipped_top).min(avail_h);
        let screen_x = viewport
            .x
            .saturating_add(placement.x_offset.min(viewport.width));
        let avail_w = viewport.right().saturating_sub(screen_x);
        let visible_w = placement.width.min(avail_w);
        if visible_w == 0 || visible_h == 0 {
            return;
        }
        let img_rect = Rect::new(screen_x, screen_y, visible_w, visible_h);

        let Some((expected_sig, preview_png)) = self
            .dims
            .get(&placement.path)
            .map(|d| (d.file_sig, d.preview_png.clone()))
        else {
            return;
        };

        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;

        // Ensure a matching encoded protocol exists or is loading for this visible image.
        let mut need_fresh_decode = false;
        let mut reencode_params: Option<(Arc<DynamicImage>, FileSig)> = None;

        match self.protocols.get_mut(&placement.path) {
            Some(ProtocolEntry::Ready {
                source,
                file_sig,
                bounds,
                pending_resize,
                last_used,
                ..
            }) => {
                *last_used = seq;
                if *file_sig != expected_sig {
                    need_fresh_decode = true;
                } else if *bounds != placement.bounds
                    && !pending_resize.is_some_and(|(_, wanted)| wanted == placement.bounds)
                {
                    reencode_params = Some((Arc::clone(source), *file_sig));
                }
            }
            Some(ProtocolEntry::Loading {
                file_sig,
                bounds,
                last_used,
                ..
            }) => {
                *last_used = seq;
                if *file_sig != expected_sig {
                    need_fresh_decode = true;
                } else {
                    *bounds = placement.bounds;
                    draw_loading_hint(img_rect, overlays, placement.kind, buf);
                    return;
                }
            }
            None => {
                need_fresh_decode = true;
            }
        }

        if need_fresh_decode {
            match placement.kind {
                InlineMediaKind::Image => {
                    self.spawn_decode(
                        placement.path.clone(),
                        placement.path.clone(),
                        None,
                        expected_sig,
                        placement.bounds,
                        seq,
                    );
                }
                InlineMediaKind::Video => {
                    if let Some(png_path) = preview_png {
                        self.spawn_decode(
                            placement.path.clone(),
                            png_path.clone(),
                            Some(png_path),
                            expected_sig,
                            placement.bounds,
                            seq,
                        );
                    } else {
                        self.spawn_video_preview(
                            placement.path.clone(),
                            expected_sig,
                            placement.bounds,
                            seq,
                        );
                    }
                }
            }
            draw_loading_hint(img_rect, overlays, placement.kind, buf);
            return;
        }

        if let Some((src, sig)) = reencode_params
            && let Some(req_id) = self.spawn_reencode(
                placement.path.clone(),
                src,
                preview_png,
                sig,
                placement.bounds,
            )
            && let Some(ProtocolEntry::Ready { pending_resize, .. }) =
                self.protocols.get_mut(&placement.path)
        {
            *pending_resize = Some((req_id, placement.bounds));
        }

        let Some(ProtocolEntry::Ready {
            protocol,
            kitty_transmitted,
            ..
        }) = self.protocols.get_mut(&placement.path)
        else {
            return;
        };

        let mut render_viewport = viewport;
        let top_left = Position::new(img_rect.x, img_rect.y);

        match protocol {
            SlicedProtocol::Halfblocks(_) => {
                // Halfblocks render into normal Unicode cells; modals drawn
                // afterwards with `Clear` occlude them cleanly.
            }
            SlicedProtocol::Kitty(_) => {
                // Kitty Unicode placeholders behave like normal cells once
                // transmitted, but the first render attaches the one-time APC
                // transmission sequence to the top-left visible cell. If an
                // overlay covers that cell, `Clear` would wipe the transmit
                // sequence before it reaches stdout, leaving invisible cells.
                if !*kitty_transmitted {
                    if overlays.iter().any(|o| o.contains(top_left)) {
                        return;
                    }
                    *kitty_transmitted = true;
                }
            }
            SlicedProtocol::Sixel(_) | SlicedProtocol::Sliced(_) => {
                // Sixel / iTerm2 pixel escapes can overdraw overlaying modals.
                // Clip above overlays that only cover lower rows; skip when an
                // overlay covers the top row.
                let mut clipped_bottom = render_viewport.bottom();
                for &overlay in overlays {
                    if rects_intersect(overlay, img_rect) {
                        if overlay.y > img_rect.y {
                            clipped_bottom = clipped_bottom.min(overlay.y);
                        } else {
                            return;
                        }
                    }
                }
                let new_h = clipped_bottom.saturating_sub(render_viewport.y);
                if new_h == 0 || img_rect.y >= clipped_bottom {
                    return;
                }
                render_viewport.height = new_h;
            }
        }

        let widget = SlicedImage::new(protocol, SignedPosition::from((pos_x, pos_y)));
        widget.render(render_viewport, buf);
    }

    fn insert_failed(&mut self, path: PathBuf, seq: u64) {
        self.failed.insert(
            path,
            FailedEntry {
                generation: self.generation,
                last_used: seq,
            },
        );
        self.evict_failed_if_needed();
    }

    fn evict_protocols_if_needed(&mut self) {
        while self.protocols.len() > MAX_CACHED_PROTOCOLS {
            let Some(oldest_key) = self
                .protocols
                .iter()
                .min_by_key(|(_, entry)| entry.last_used())
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.protocols.remove(&oldest_key);
        }
    }

    fn evict_dims_if_needed(&mut self) {
        while self.dims.len() > MAX_DIM_ENTRIES {
            let Some(oldest_key) = self
                .dims
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.dims.remove(&oldest_key);
        }
    }

    fn evict_failed_if_needed(&mut self) {
        while self.failed.len() > MAX_FAILED_ENTRIES {
            let Some(oldest_key) = self
                .failed
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.failed.remove(&oldest_key);
        }
    }

    #[cfg(test)]
    pub(super) fn preload_sync(&mut self, path: &Path, bounds: Size) -> bool {
        let Some(file_sig) = read_file_sig_with_cap(path, MAX_IMAGE_FILE_BYTES) else {
            return false;
        };
        let Some((pixel_width, pixel_height)) = read_header_dimensions(path) else {
            return false;
        };
        match decode_and_encode(&self.picker, path, bounds) {
            Ok(encoded) => {
                self.access_seq = self.access_seq.wrapping_add(1);
                let seq = self.access_seq;
                self.dims.insert(
                    path.to_path_buf(),
                    DimEntry {
                        file_sig,
                        checked_gen: self.generation,
                        pixels: Some((pixel_width, pixel_height)),
                        preview_png: None,
                        last_used: seq,
                    },
                );
                self.protocols.insert(
                    path.to_path_buf(),
                    ProtocolEntry::Ready {
                        source: encoded.source,
                        file_sig,
                        bounds,
                        protocol: encoded.protocol,
                        size: encoded.size,
                        kitty_transmitted: false,
                        pending_resize: None,
                        last_used: seq,
                    },
                );
                true
            }
            Err(_) => false,
        }
    }
}

fn video_placeholder_size(bounds: Size) -> Size {
    Size::new(bounds.width.clamp(1, 30), 1)
}

fn draw_loading_hint(img_rect: Rect, overlays: &[Rect], kind: InlineMediaKind, buf: &mut Buffer) {
    let top_left = Position::new(img_rect.x, img_rect.y);
    if overlays.iter().any(|o| o.contains(top_left)) {
        return;
    }
    let label = match kind {
        InlineMediaKind::Image => "[loading image…]",
        InlineMediaKind::Video => "[generating video preview…]",
    };
    let style = Style::default()
        .fg(theme::MODAL_MUTED)
        .add_modifier(Modifier::ITALIC);
    buf.set_stringn(
        img_rect.x,
        img_rect.y,
        label,
        usize::from(img_rect.width),
        style,
    );
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use image::{ImageBuffer, Rgba};
    use ratatui_image::picker::ProtocolType;

    fn write_test_png(dir: &Path, name: &str, w: u32, h: u32, rgba: [u8; 4]) -> PathBuf {
        let p = dir.join(name);
        ImageBuffer::from_fn(w, h, |_, _| Rgba(rgba))
            .save(&p)
            .unwrap();
        p
    }

    #[test]
    fn resolve_local_media_path_expands_tilde_and_resolves_relative() {
        let ws = Path::new("/work/repo");
        assert_eq!(
            resolve_local_media_path_with_home("~/Pictures/shot.png", ws, Some("/home/tester/")),
            Some(PathBuf::from("/home/tester/Pictures/shot.png"))
        );
        assert_eq!(
            resolve_local_media_path_with_home("assets/logo.png", ws, None),
            Some(PathBuf::from("/work/repo/assets/logo.png"))
        );
        assert_eq!(
            resolve_local_media_path_with_home("`/tmp/image_gen_00001_.png`", ws, None),
            Some(PathBuf::from("/tmp/image_gen_00001_.png"))
        );
        assert_eq!(resolve_local_media_path_with_home("   ", ws, None), None);
    }

    #[test]
    fn target_image_bounds_scales_sanely_across_terminal_sizes() {
        let large = target_image_bounds(154, 48);
        assert_eq!(large.width, 154);
        assert_eq!(large.height, 31);

        let small = target_image_bounds(74, 22);
        assert_eq!(small.width, 74);
        assert_eq!(small.height, 14);

        let tiny = target_image_bounds(20, 6);
        assert_eq!(tiny.width, 20);
        assert_eq!(tiny.height, 4);
    }

    #[test]
    fn preload_and_render_halfblocks_clips_vertically_when_scrolled() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = write_test_png(dir.path(), "red.png", 64, 64, [220, 30, 30, 255]);

        let mut cache = InlineImageCache::default();
        let bounds = Size::new(20, 8);
        assert!(cache.preload_sync(&img_path, bounds));

        let size = cache
            .layout_size(&img_path, bounds)
            .expect("expected layout size for preloaded image");
        assert!(size.width > 0 && size.height > 0);
        assert!(size.width <= bounds.width && size.height <= bounds.height);

        let placement = EmbeddedImagePlacement {
            visual_y: 2,
            x_offset: 2,
            width: size.width,
            height: size.height,
            bounds,
            path: img_path.clone(),
            kind: InlineMediaKind::Image,
        };

        // Render partially scrolled off the top (viewport starts at visual_y = 4).
        let viewport = Rect::new(0, 0, 30, 10);
        let mut buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 4, &[], &mut buf);

        // Top visible rows (0..size.height - 2) at x=2 should have the red image color.
        let visible_rows = size.height.saturating_sub(2);
        assert!(visible_rows > 0);
        let cell = buf.cell((2, 0)).unwrap();
        assert_eq!(
            cell.bg,
            ratatui::style::Color::Rgb(220, 30, 30),
            "expected halfblock red pixel at (2, 0)"
        );

        // Row past visible image bottom should remain empty/reset.
        let below = buf.cell((2, visible_rows)).unwrap();
        assert_eq!(below.symbol(), " ");
        assert_eq!(below.bg, ratatui::style::Color::Reset);
    }

    #[test]
    fn kitty_defers_first_transmit_when_overlay_covers_top_left_cell() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = write_test_png(dir.path(), "blue.png", 32, 32, [20, 80, 240, 255]);

        let mut picker = Picker::halfblocks();
        picker.set_protocol_type(ProtocolType::Kitty);

        let mut cache = InlineImageCache::default();
        cache.set_picker(picker);
        let bounds = Size::new(16, 8);
        assert!(cache.preload_sync(&img_path, bounds));

        let size = cache
            .layout_size(&img_path, bounds)
            .expect("expected ready kitty image");
        let placement = EmbeddedImagePlacement {
            visual_y: 0,
            x_offset: 2,
            width: size.width,
            height: size.height,
            bounds,
            path: img_path.clone(),
            kind: InlineMediaKind::Image,
        };

        let viewport = Rect::new(0, 0, 40, 20);
        let overlay = Rect::new(0, 0, 20, 10); // covers (2, 0)

        // First render while occluded must be skipped so the one-time transmit
        // sequence is not wiped by modal `Clear`.
        let mut occluded_buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 0, &[overlay], &mut occluded_buf);
        assert_eq!(occluded_buf.cell((2, 0)).unwrap().symbol(), " ");

        // Once the overlay closes, the first unobstructed render transmits it!
        let mut clear_buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 0, &[], &mut clear_buf);
        assert!(
            clear_buf
                .cell((2, 0))
                .unwrap()
                .symbol()
                .contains('\u{10EEEE}'),
            "expected kitty placeholder + transmit sequence on unobstructed render"
        );
    }

    #[tokio::test]
    async fn missing_file_is_negative_cached_until_messages_change_then_loads_when_visible() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("later.png");

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cache = InlineImageCache::default();
        cache.set_sender(tx);
        let bounds = Size::new(20, 8);
        assert!(cache.layout_size(&img_path, bounds).is_none());

        // Even if the file appears, negative cache holds for the current generation.
        write_test_png(dir.path(), "later.png", 32, 32, [0, 255, 0, 255]);
        assert!(cache.layout_size(&img_path, bounds).is_none());

        // Once messages change, layout_size reads header dimensions without decoding.
        cache.on_messages_changed();
        let size = cache
            .layout_size(&img_path, bounds)
            .expect("expected header dimensions after generation bump");
        assert!(size.width > 0 && size.height > 0);
        assert!(
            cache.protocols.is_empty(),
            "layout_size alone must not decode off-screen images"
        );

        // Rendering inside the viewport triggers background decode.
        let placement = EmbeddedImagePlacement {
            visual_y: 0,
            x_offset: 2,
            width: size.width,
            height: size.height,
            bounds,
            path: img_path.clone(),
            kind: InlineMediaKind::Image,
        };
        let viewport = Rect::new(0, 0, 40, 20);
        let mut buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 0, &[], &mut buf);

        let loaded = rx.recv().await.expect("expected async image load result");
        assert!(cache.apply_loaded(loaded));

        // Subsequent render draws the decoded green pixels.
        let mut buf2 = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 0, &[], &mut buf2);
        assert_eq!(
            buf2.cell((2, 0)).unwrap().bg,
            ratatui::style::Color::Rgb(0, 255, 0)
        );
    }

    #[tokio::test]
    async fn many_images_and_missing_refs_never_thrash_or_evict_visible_protocols() {
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        for i in 0..30 {
            paths.push(write_test_png(
                dir.path(),
                &format!("img_{i:02}.png"),
                32,
                32,
                [(i * 8) as u8, 100, 150, 255],
            ));
        }

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cache = InlineImageCache::default();
        cache.set_sender(tx);
        let bounds = Size::new(20, 8);

        // Layout ALL 30 real images plus 40 missing filenames (well above MAX_CACHED_PROTOCOLS=24).
        let mut sizes = Vec::new();
        for p in &paths {
            sizes.push(cache.layout_size(p, bounds).unwrap());
        }
        for i in 0..40 {
            let missing = dir.path().join(format!("missing_{i}.png"));
            assert!(cache.layout_size(&missing, bounds).is_none());
        }

        // Off-screen layout must not have spawned ANY background decode jobs.
        assert!(rx.try_recv().is_err());
        assert!(cache.protocols.is_empty());

        // Render ONLY the last image (as if scrolled to the bottom of a 30-image chat).
        let last_idx = paths.len() - 1;
        let placement = EmbeddedImagePlacement {
            visual_y: 500,
            x_offset: 2,
            width: sizes[last_idx].width,
            height: sizes[last_idx].height,
            bounds,
            path: paths[last_idx].clone(),
            kind: InlineMediaKind::Image,
        };
        let viewport = Rect::new(0, 0, 40, 20);
        let mut buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 500, &[], &mut buf);

        let loaded = rx.recv().await.unwrap();
        assert!(cache.apply_loaded(loaded));
        assert_eq!(cache.protocols.len(), 1);

        // Running another full layout pass over all 30 real + 40 missing refs
        // must NOT evict the visible decoded protocol or spawn new jobs.
        for p in &paths {
            assert!(cache.layout_size(p, bounds).is_some());
        }
        for i in 0..40 {
            let missing = dir.path().join(format!("missing_{i}.png"));
            assert!(cache.layout_size(&missing, bounds).is_none());
        }
        assert!(cache.protocols.contains_key(&paths[last_idx]));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn stale_inflight_result_after_clear_is_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = write_test_png(dir.path(), "old_sess.png", 32, 32, [10, 20, 30, 255]);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cache = InlineImageCache::default();
        cache.set_sender(tx);
        let bounds = Size::new(20, 8);

        let size = cache.layout_size(&img_path, bounds).unwrap();
        let placement = EmbeddedImagePlacement {
            visual_y: 0,
            x_offset: 2,
            width: size.width,
            height: size.height,
            bounds,
            path: img_path.clone(),
            kind: InlineMediaKind::Image,
        };
        let viewport = Rect::new(0, 0, 40, 20);
        let mut buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 0, &[], &mut buf);

        // Simulate switching sessions while the worker is in flight.
        let loaded = rx.recv().await.unwrap();
        cache.clear();

        assert!(
            !cache.apply_loaded(loaded),
            "stale worker result from prior epoch must be rejected"
        );
        assert!(cache.protocols.is_empty());
    }

    #[test]
    fn sixel_skips_when_overlay_covers_top_and_clips_above_bottom_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = write_test_png(dir.path(), "sixel.png", 64, 64, [240, 120, 20, 255]);

        let mut picker = Picker::halfblocks();
        picker.set_protocol_type(ProtocolType::Sixel);

        let mut cache = InlineImageCache::default();
        cache.set_picker(picker);
        let bounds = Size::new(20, 8);
        assert!(cache.preload_sync(&img_path, bounds));

        let size = cache
            .layout_size(&img_path, bounds)
            .expect("expected ready sixel image");
        let placement = EmbeddedImagePlacement {
            visual_y: 0,
            x_offset: 2,
            width: size.width,
            height: size.height,
            bounds,
            path: img_path,
            kind: InlineMediaKind::Image,
        };

        let viewport = Rect::new(0, 0, 40, 20);
        // Overlay covering the top row skips rendering entirely.
        let top_overlay = Rect::new(0, 0, 40, 5);
        let mut skipped_buf = Buffer::empty(viewport);
        cache.render_placement(&placement, viewport, 0, &[top_overlay], &mut skipped_buf);
        assert_eq!(skipped_buf.cell((2, 0)).unwrap().symbol(), " ");

        // Overlay strictly below the top row clips the render above it.
        if size.height >= 2 {
            let bottom_overlay = Rect::new(0, 1, 40, 10);
            let mut clipped_buf = Buffer::empty(viewport);
            cache.render_placement(&placement, viewport, 0, &[bottom_overlay], &mut clipped_buf);
            assert!(
                clipped_buf.cell((2, 0)).unwrap().symbol().contains("\x1bP"),
                "expected clipped sixel sequence on unobstructed top row"
            );
        }
    }

    #[test]
    fn text_has_existing_local_image_checks_disk_and_ignores_code_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let real = write_test_png(dir.path(), "out.png", 8, 8, [255, 255, 255, 255]);
        let prose = format!("  image: {}\n    (saved locally)", real.display());
        assert!(text_has_existing_local_image(&prose, dir.path()));

        let missing = "  image: /nonexistent/path/nope.png";
        assert!(!text_has_existing_local_image(missing, dir.path()));

        let in_code = format!("```\n{}\n```", real.display());
        assert!(!text_has_existing_local_image(&in_code, dir.path()));
    }

    #[test]
    fn video_layout_respects_enabled_flag_placeholder_and_disk_cache_hit() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("vp-cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let video_path = dir.path().join("clip.mp4");
        std::fs::write(&video_path, b"fake mp4 payload").unwrap();

        let mut cache = InlineImageCache::default();
        cache.set_video_cache_dir(cache_dir.clone());
        let bounds = Size::new(40, 16);

        // Disabled setting suppresses layout completely.
        cache.set_video_preview(VideoPreviewSettings {
            enabled: false,
            ..Default::default()
        });
        assert!(
            cache
                .layout_size_for_media(&video_path, InlineMediaKind::Video, bounds)
                .is_none()
        );

        // Re-enabling yields a compact 1-row placeholder when uncached on disk.
        let settings = VideoPreviewSettings::default();
        cache.set_video_preview(settings.clone());
        let placeholder = cache
            .layout_size_for_media(&video_path, InlineMediaKind::Video, bounds)
            .expect("expected 1-row placeholder for existing uncached video");
        assert_eq!(placeholder.height, 1);
        assert!(
            cache
                .copyable_image_path(&video_path, InlineMediaKind::Video)
                .is_none()
        );

        // Pre-populating the disk cache file lets a fresh cache resolve exact
        // dimensions synchronously without a placeholder jump.
        let meta = std::fs::metadata(&video_path).unwrap();
        let sig = (meta.modified().ok(), meta.len());
        let expected_png = video_preview::cache_path_for(&cache_dir, &video_path, sig, &settings);
        image::ImageBuffer::from_fn(320, 180, |_, _| image::Rgba([40u8, 120, 200, 255]))
            .save(&expected_png)
            .unwrap();

        let mut warm_cache = InlineImageCache::default();
        warm_cache.set_video_cache_dir(cache_dir);
        let warm_size = warm_cache
            .layout_size_for_media(&video_path, InlineMediaKind::Video, bounds)
            .expect("expected cached contact sheet dimensions");
        assert!(warm_size.height > 1, "got {warm_size:?}");
        assert_eq!(
            warm_cache.copyable_image_path(&video_path, InlineMediaKind::Video),
            Some(expected_png)
        );
    }

    #[test]
    fn video_tools_unavailable_disables_subsequent_video_layout() {
        let dir = tempfile::tempdir().unwrap();
        let video_path = dir.path().join("clip.mp4");
        std::fs::write(&video_path, b"fake mp4").unwrap();

        let mut cache = InlineImageCache::default();
        cache.set_video_cache_dir(dir.path().join("vp-cache"));
        let bounds = Size::new(40, 16);

        let ph = cache
            .layout_size_for_media(&video_path, InlineMediaKind::Video, bounds)
            .unwrap();
        assert_eq!(ph.height, 1);

        let sig = cache.dims.get(&video_path).unwrap().file_sig;
        cache.protocols.insert(
            video_path.clone(),
            ProtocolEntry::Loading {
                req_id: 1,
                file_sig: sig,
                bounds,
                last_used: 1,
            },
        );
        let applied = cache.apply_loaded(ImageLoadResult {
            path: video_path.clone(),
            epoch: cache.epoch,
            req_id: 1,
            file_sig: sig,
            bounds,
            preview_png: None,
            tools_unavailable: true,
            outcome: Err("ffprobe not found".into()),
        });
        assert!(applied);
        assert!(cache.video_tools_unavailable);

        // Even a brand new video path is skipped immediately once tools are unavailable.
        let other = dir.path().join("other.mp4");
        std::fs::write(&other, b"fake mp4 2").unwrap();
        assert!(
            cache
                .layout_size_for_media(&other, InlineMediaKind::Video, bounds)
                .is_none()
        );
    }
}
