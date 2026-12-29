//! Shared external-file intake, media extension classification, and generic
//! path-only session registry core shared by [`crate::video_registry`] and
//! [`crate::audio_registry`].
//!
//! Keeps byte-managed images ([`crate::attachments`]) separate while sharing
//! URI/shell-token parsing, Wayland clipboard `text/uri-list` reading,
//! canonical extension checks, session read-allowlisting, and bounded
//! per-session handle/tray state across path-only media registries.

use std::{
    collections::HashMap,
    io::Read as _,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};
use wl_clipboard_rs::paste::{ClipboardType, MimeType, Seat, get_contents};

/// Media modality recognized during external-file intake (drag-and-drop,
/// Wayland clipboard `text/uri-list`, and `Ctrl+F` Add File).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaFileKind {
    Image,
    Video,
    Audio,
}

/// Canonical raster image extensions for TUI attachment/intake.
///
/// Note: `.gif` is classified as [`MediaFileKind::Video`] for intake so
/// animated GIFs follow the video pipeline.
pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff"
            )
        })
}

/// Canonical video extensions for TUI attachment/intake and local video tools.
pub fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "mp4" | "webm" | "mkv" | "mov" | "avi" | "m4v" | "gif"
            )
        })
}

/// Canonical standalone audio extensions for TUI attachment/intake and
/// [`crate::audio_registry`].
pub fn is_audio_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "wav"
                    | "mp3"
                    | "flac"
                    | "ogg"
                    | "oga"
                    | "opus"
                    | "m4a"
                    | "aac"
                    | "wma"
                    | "aiff"
                    | "aif"
            )
        })
}

/// Classify a local path into its media modality for intake dispatch.
pub fn classify_media_path(path: &Path) -> Option<MediaFileKind> {
    if is_video_path(path) {
        Some(MediaFileKind::Video)
    } else if is_audio_path(path) {
        Some(MediaFileKind::Audio)
    } else if is_image_path(path) {
        Some(MediaFileKind::Image)
    } else {
        None
    }
}

/// Returns `true` when `candidate` matches a path-only external media file
/// explicitly tracked in `session_id` (video or audio), granting session-scoped
/// read access even when the file resides outside `read_roots`.
pub fn is_session_allowed_media_path(session_id: &str, candidate: &Path) -> bool {
    crate::video_registry::is_session_allowed_video_path(session_id, candidate)
        || crate::audio_registry::is_session_allowed_audio_path(session_id, candidate)
}

// ── Shared path helpers ──────────────────────────────────────────────────────

pub(crate) fn paths_match(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (dunce::canonicalize(a), dunce::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

pub(crate) fn canonicalize_or_keep(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

pub(crate) fn basename_of(path: &Path, fallback: &str) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

// ── Generic path-only session registry core ──────────────────────────────────

pub(crate) trait PathRegistryEntry: Clone {
    fn id(&self) -> u64;
    fn path(&self) -> &Path;
    fn queued_for_prompt(&self) -> bool;
    fn set_queued_for_prompt(&mut self, queued: bool);
    fn sent(&self) -> bool;
    fn set_sent(&mut self, sent: bool);
    fn is_attached(&self) -> bool;
}

#[derive(Debug)]
pub(crate) struct SessionRegistryState<E> {
    next_id: u64,
    revision: u64,
    entries: Vec<E>,
}

impl<E> Default for SessionRegistryState<E> {
    fn default() -> Self {
        Self {
            next_id: 0,
            revision: 0,
            entries: Vec::new(),
        }
    }
}

impl<E: PathRegistryEntry> SessionRegistryState<E> {
    pub(crate) fn alloc_id(&mut self) -> u64 {
        if self.next_id == 0 {
            self.next_id = 1;
        }
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(crate) fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub(crate) fn push_bounded(&mut self, entry: E, max_per_session: usize) {
        if self.entries.len() >= max_per_session {
            self.entries.remove(0);
        }
        self.entries.push(entry);
        self.bump();
    }

    pub(crate) fn entries(&self) -> &[E] {
        &self.entries
    }

    pub(crate) fn entries_mut(&mut self) -> &mut [E] {
        &mut self.entries
    }

    pub(crate) fn find_id_for_path(&self, path: &Path) -> Option<u64> {
        self.entries
            .iter()
            .rev()
            .find(|e| paths_match(e.path(), path))
            .map(PathRegistryEntry::id)
    }
}

pub(crate) struct SessionRegistryStore<E> {
    max_sessions: usize,
    max_per_session: usize,
    store: OnceLock<Mutex<HashMap<String, SessionRegistryState<E>>>>,
}

impl<E: PathRegistryEntry> SessionRegistryStore<E> {
    pub(crate) const fn new(max_sessions: usize, max_per_session: usize) -> Self {
        Self {
            max_sessions,
            max_per_session,
            store: OnceLock::new(),
        }
    }

    fn map(&self) -> &Mutex<HashMap<String, SessionRegistryState<E>>> {
        self.store.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(crate) fn max_per_session(&self) -> usize {
        self.max_per_session
    }

    pub(crate) fn with_session_mut<R>(
        &self,
        session_id: &str,
        f: impl FnOnce(&mut SessionRegistryState<E>) -> R,
    ) -> R {
        let mut guard = self
            .map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= self.max_sessions && !guard.contains_key(session_id) {
            guard.clear();
        }
        let state = guard.entry(session_id.to_string()).or_default();
        f(state)
    }

    pub(crate) fn with_session_ref<R>(
        &self,
        session_id: &str,
        f: impl FnOnce(&SessionRegistryState<E>) -> R,
    ) -> Option<R> {
        let guard = self
            .map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(session_id).map(f)
    }

    pub(crate) fn revision(&self, session_id: &str) -> u64 {
        self.with_session_ref(session_id, |s| s.revision)
            .unwrap_or(0)
    }

    pub(crate) fn list(&self, session_id: &str) -> Vec<E> {
        self.with_session_ref(session_id, |s| s.entries.clone())
            .unwrap_or_default()
    }

    pub(crate) fn drain_queued(&self, session_id: &str) -> Vec<E> {
        let mut guard = self
            .map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.get_mut(session_id) else {
            return Vec::new();
        };
        let mut drained = Vec::new();
        for entry in &mut state.entries {
            if entry.queued_for_prompt() {
                entry.set_queued_for_prompt(false);
                entry.set_sent(true);
                drained.push(entry.clone());
            }
        }
        if !drained.is_empty() {
            state.bump();
        }
        drained
    }

    pub(crate) fn clear_queued(&self, session_id: &str) -> bool {
        let mut guard = self
            .map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.get_mut(session_id) else {
            return false;
        };
        let mut changed = false;
        state.entries.retain_mut(|e| {
            if !e.queued_for_prompt() {
                return true;
            }
            changed = true;
            if !e.sent() && e.is_attached() {
                return false;
            }
            e.set_queued_for_prompt(false);
            true
        });
        if changed {
            state.bump();
        }
        changed
    }

    pub(crate) fn toggle_queued(&self, session_id: &str, id: u64) -> Option<bool> {
        let mut guard = self
            .map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = guard.get_mut(session_id)?;
        let entry = state.entries.iter_mut().find(|e| e.id() == id)?;
        let now = !entry.queued_for_prompt();
        entry.set_queued_for_prompt(now);
        state.bump();
        Some(now)
    }

    pub(crate) fn remove(&self, session_id: &str, id: u64) -> bool {
        let mut guard = self
            .map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.get_mut(session_id) else {
            return false;
        };
        let before = state.entries.len();
        state.entries.retain(|e| e.id() != id);
        let removed = state.entries.len() < before;
        if removed {
            state.bump();
        }
        removed
    }

    pub(crate) fn get_by_id(&self, session_id: &str, id: u64) -> Option<E> {
        self.with_session_ref(session_id, |s| {
            s.entries
                .iter()
                .find(|e| e.id() == id && !e.path().as_os_str().is_empty() && e.path().is_file())
                .cloned()
        })
        .flatten()
    }

    pub(crate) fn entry_for_path(&self, session_id: &str, path: &Path) -> Option<E> {
        self.with_session_ref(session_id, |s| {
            s.entries
                .iter()
                .rev()
                .find(|e| !e.path().as_os_str().is_empty() && paths_match(e.path(), path))
                .cloned()
        })
        .flatten()
    }

    pub(crate) fn is_allowed_path(&self, session_id: &str, candidate: &Path) -> bool {
        self.with_session_ref(session_id, |s| {
            s.entries
                .iter()
                .any(|e| !e.path().as_os_str().is_empty() && paths_match(e.path(), candidate))
        })
        .unwrap_or(false)
    }

    pub(crate) fn restore(&self, session_id: &str, entries: Vec<E>) {
        self.with_session_mut(session_id, |state| {
            let max_id = entries.iter().map(PathRegistryEntry::id).max().unwrap_or(0);
            state.entries = entries;
            state.next_id = max_id + 1;
            state.bump();
        });
    }

    pub(crate) fn clone_session(&self, from_id: &str, to_id: &str) {
        let entries = self.list(from_id);
        if !entries.is_empty() {
            self.restore(to_id, entries);
        }
    }
}

// ── File URI / drag-and-drop path parsing & Wayland clipboard URIs ───────────

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex_str, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn decode_file_uri(raw: &str) -> Option<PathBuf> {
    let rest = raw
        .strip_prefix("file://localhost")
        .or_else(|| raw.strip_prefix("file://"))?;
    if !rest.starts_with('/') {
        return None;
    }
    Some(PathBuf::from(percent_decode(rest)))
}

fn split_shell_like_tokens(raw: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = raw.chars().peekable();

    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if q == '"'
                    && c == '\\'
                    && let Some(next) = chars.next()
                {
                    cur.push(next);
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => quote = Some(c),
                '\\' => {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(c),
            },
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Parse one or more local file paths from terminal drag-and-drop paste text,
/// `AddFile` modal input, or a `text/uri-list` payload.
///
/// Supports:
/// - `file:///...` URIs (with `%20` percent-decoding, single or multi-line)
/// - Shell-quoted paths (`'/path/with spaces/clip.mp4'`)
/// - Backslash-escaped spaces (`/path/with\ spaces/clip.mp4`)
/// - Tilde paths (`~/Videos/clip.mp4`, `~/Music/track.flac`)
pub fn parse_file_paths_from_text(raw: &str) -> Vec<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Fast path: `text/uri-list` or newline-separated `file://` URIs.
    if trimmed.lines().any(|l| l.trim().starts_with("file://")) {
        let mut out = Vec::new();
        for line in trimmed.lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            if let Some(p) = decode_file_uri(l) {
                out.push(p);
            } else {
                // Not a pure URI list — fall through to shell tokenization below.
                out.clear();
                break;
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    // If a single line is an unquoted existing path containing spaces (e.g. typed
    // into `AddFile`), preserve it intact before falling back to tokenization.
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        let unquoted = trimmed.trim_matches(['\'', '"']);
        let expanded = shellexpand::tilde(unquoted);
        let direct = PathBuf::from(expanded.as_ref());
        if direct.exists() {
            return vec![direct];
        }
    }

    split_shell_like_tokens(trimmed)
        .into_iter()
        .map(|tok| {
            if let Some(uri_path) = decode_file_uri(&tok) {
                uri_path
            } else {
                let expanded = shellexpand::tilde(&tok);
                PathBuf::from(expanded.as_ref())
            }
        })
        .collect()
}

fn looks_like_explicit_fs_path_token(raw: &str) -> bool {
    let t = raw.trim().trim_matches(['\'', '"']);
    t.starts_with("file://") || t.starts_with('/') || t.starts_with("~/")
}

/// If `raw` pasted text consists solely of one or more existing local files or
/// directories specified via explicit filesystem paths (`file://`, `/...`, or
/// `~/...` — typical terminal drag-and-drop), return those paths.
///
/// Requires explicit path prefixes so pasting ordinary prose or a bare word
/// that happens to match a relative filename (e.g. `README.md`) is never hijacked.
pub fn extract_dropped_paths(raw: &str) -> Vec<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Check that every non-empty token/line looks like an explicit filesystem path.
    let explicit_ok = if trimmed.lines().any(|l| l.trim().starts_with("file://")) {
        trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .all(|l| l.starts_with("file://"))
    } else if !trimmed.contains('\n')
        && !trimmed.contains('\r')
        && looks_like_explicit_fs_path_token(trimmed)
        && PathBuf::from(shellexpand::tilde(trimmed.trim_matches(['\'', '"'])).as_ref()).exists()
    {
        true
    } else {
        let toks = split_shell_like_tokens(trimmed);
        !toks.is_empty() && toks.iter().all(|t| looks_like_explicit_fs_path_token(t))
    };

    if !explicit_ok {
        return Vec::new();
    }

    let paths = parse_file_paths_from_text(trimmed);
    if paths.is_empty() {
        return Vec::new();
    }
    if paths.iter().all(|p| p.is_file() || p.is_dir()) {
        paths
    } else {
        Vec::new()
    }
}

/// If `raw` pasted text consists solely of one or more existing local image,
/// video, or audio files (typical terminal drag-and-drop), return those paths.
/// Returns empty `Vec` for ordinary text pastes so normal editing is unaffected.
pub fn extract_dropped_media_paths(raw: &str) -> Vec<PathBuf> {
    let paths = parse_file_paths_from_text(raw);
    if paths.is_empty() {
        return Vec::new();
    }
    if paths
        .iter()
        .all(|p| p.is_file() && classify_media_path(p).is_some())
    {
        paths
    } else {
        Vec::new()
    }
}

/// Read copied file or directory URIs from the Wayland clipboard (`text/uri-list`),
/// returning any existing local files or directories.
pub fn read_wayland_clipboard_files() -> Vec<PathBuf> {
    let Ok((mut pipe, _)) = get_contents(
        ClipboardType::Regular,
        Seat::Unspecified,
        MimeType::Specific("text/uri-list"),
    ) else {
        return Vec::new();
    };
    let mut raw = String::new();
    if pipe.read_to_string(&mut raw).is_err() || raw.trim().is_empty() {
        return Vec::new();
    }
    parse_file_paths_from_text(&raw)
        .into_iter()
        .filter(|p| p.is_file() || p.is_dir())
        .collect()
}

/// Read copied file URIs from the Wayland clipboard (`text/uri-list`), returning
/// any existing local image, video, or audio paths.
pub fn read_wayland_clipboard_media_files() -> Vec<PathBuf> {
    read_wayland_clipboard_files()
        .into_iter()
        .filter(|p| p.is_file() && classify_media_path(p).is_some())
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use std::fs;

    #[test]
    fn classify_media_path_covers_image_video_and_audio() {
        assert_eq!(
            classify_media_path(Path::new("/tmp/photo.PNG")),
            Some(MediaFileKind::Image)
        );
        assert_eq!(
            classify_media_path(Path::new("/tmp/clip.mp4")),
            Some(MediaFileKind::Video)
        );
        assert_eq!(
            classify_media_path(Path::new("/tmp/anim.gif")),
            Some(MediaFileKind::Video)
        );
        assert_eq!(
            classify_media_path(Path::new("/tmp/song.flac")),
            Some(MediaFileKind::Audio)
        );
        assert_eq!(
            classify_media_path(Path::new("/tmp/voice.opus")),
            Some(MediaFileKind::Audio)
        );
        assert_eq!(classify_media_path(Path::new("/tmp/notes.txt")), None);
    }

    #[test]
    fn extract_dropped_media_paths_accepts_audio_video_and_image_together() {
        let dir = tempfile::tempdir().unwrap();
        let vid = dir.path().join("my clip.mp4");
        let img = dir.path().join("frame.png");
        let aud = dir.path().join("my track.wav");
        let txt = dir.path().join("notes.txt");
        fs::write(&vid, b"mp4").unwrap();
        fs::write(&img, b"png").unwrap();
        fs::write(&aud, b"wav").unwrap();
        fs::write(&txt, b"txt").unwrap();

        assert!(extract_dropped_media_paths("master this track please").is_empty());
        assert!(extract_dropped_media_paths(&txt.to_string_lossy()).is_empty());

        let quoted_audio = format!("'{}'", aud.display());
        assert_eq!(
            extract_dropped_media_paths(&quoted_audio),
            vec![aud.clone()]
        );

        let multi = format!(
            "file://{}\nfile://{}\nfile://{}",
            vid.display().to_string().replace(' ', "%20"),
            img.display(),
            aud.display().to_string().replace(' ', "%20"),
        );
        assert_eq!(extract_dropped_media_paths(&multi), vec![vid, img, aud]);
    }

    #[test]
    fn extract_dropped_paths_accepts_any_file_or_dir_and_ignores_bare_relative_words() {
        let dir = tempfile::tempdir().unwrap();
        let txt = dir.path().join("report.md");
        let sub = dir.path().join("external dir");
        fs::write(&txt, b"# Report\n").unwrap();
        fs::create_dir_all(&sub).unwrap();

        // Explicit absolute paths and file:// URIs work for non-media files & directories.
        assert_eq!(
            extract_dropped_paths(&txt.to_string_lossy()),
            vec![txt.clone()]
        );
        assert_eq!(
            extract_dropped_paths(&format!("'{}'", sub.display())),
            vec![sub.clone()]
        );
        let multi = format!(
            "file://{}\nfile://{}",
            txt.display(),
            sub.display().to_string().replace(' ', "%20")
        );
        assert_eq!(extract_dropped_paths(&multi), vec![txt, sub]);

        // Plain prose and bare relative filenames (e.g. Cargo.toml) are never hijacked.
        assert!(extract_dropped_paths("Cargo.toml").is_empty());
        assert!(extract_dropped_paths("read src/lib.rs please").is_empty());
    }
}
