//! Lightweight, path-only per-session external file and directory registry.
//!
//! Tracks non-media local files (`f#1`, `f#2`, ...) and directories (`d#1`, `d#2`, ...)
//! attached to a chat session without copying file bytes.
//!
//! Delivery model (Ref-first, Pin-optional):
//! - **Ref** (default for all files and directories): injects only a compact 1-line
//!   catalog entry (`handle`, metadata, canonical path) into the ephemeral turn tail
//!   and grants session-scoped read-only tool access via `ToolContext`.
//! - **Inline** (opt-in toggle for UTF-8 text files): reads live content from disk
//!   (bounded to [`MAX_INLINE_FILE_BYTES`]) into `<pinned_files>` alongside `<pinned_pages>`.

use crate::external_files::{basename_of, canonicalize_or_keep, paths_match};
use anyhow::{Context, Result, bail};
use std::{
    collections::HashMap,
    fmt::Write as _,
    fs::{self, File},
    io::Read as _,
    path::{Component, Path, PathBuf},
    sync::{Mutex, OnceLock},
};

const MAX_TRACKED_SESSIONS: usize = 64;
const MAX_ENTRIES_PER_SESSION: usize = 64;
/// Maximum bytes read from disk when a text file is toggled to inline-pinned mode.
pub const MAX_INLINE_FILE_BYTES: usize = 65_536;
/// Maximum file size scanned for line counts on attach (2 MiB).
const MAX_LINE_COUNT_BYTES: u64 = 2 * 1024 * 1024;
/// Number of leading bytes inspected for NUL bytes to detect binary files.
const BINARY_SNIFF_BYTES: usize = 8192;

/// A path-only external file or directory attached to a single chat session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileAttachment {
    /// 1-based monotonic handle within its kind (`f#N` for files, `d#N` for directories).
    pub id: u64,
    /// Canonicalized local path on disk.
    pub path: PathBuf,
    /// Short display name (basename).
    pub name: String,
    /// `true` for an attached directory (`d#N`, acts as a session read-root);
    /// `false` for an individual file (`f#N`).
    pub is_dir: bool,
    /// File size in bytes at attach/refresh time (`0` for directories).
    pub size_bytes: u64,
    /// Line count for UTF-8 text files under 2 MiB (`None` for dirs, binary, or large files).
    pub line_count: Option<u64>,
    /// `true` when NUL bytes were detected in the leading chunk (prevents inline pinning).
    pub is_binary: bool,
    /// Opt-in flag: when `true` on a non-dir text file, live content (up to 64 KB)
    /// is injected into `<pinned_files>` in the system prompt. Defaults to `false` (Ref).
    pub inline_pinned: bool,
    /// Human-readable attach timestamp.
    pub pinned_at: String,
}

impl FileAttachment {
    /// Returns `"d#N"` for directories or `"f#N"` for files.
    pub fn handle(&self) -> String {
        if self.is_dir {
            format!("d#{}", self.id)
        } else {
            format!("f#{}", self.id)
        }
    }

    /// Compact parenthetical metadata summary (e.g. `"dir"`, `"3.1 KB, 78 lines"`, `"412 KB, binary"`).
    pub fn format_compact_meta(&self) -> String {
        if self.is_dir {
            return "dir".to_string();
        }
        let size = format_size_bytes(self.size_bytes);
        if self.is_binary {
            format!("{size}, binary")
        } else if let Some(lines) = self.line_count {
            let noun = if lines == 1 { "line" } else { "lines" };
            format!("{size}, {lines} {noun}")
        } else {
            size
        }
    }
}

pub fn format_size_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

#[derive(Debug, Default)]
struct SessionFilesState {
    next_file_id: u64,
    next_dir_id: u64,
    revision: u64,
    entries: Vec<FileAttachment>,
}

impl SessionFilesState {
    fn alloc_id(&mut self, is_dir: bool) -> u64 {
        let counter = if is_dir {
            &mut self.next_dir_id
        } else {
            &mut self.next_file_id
        };
        if *counter == 0 {
            *counter = 1;
        }
        let id = *counter;
        *counter += 1;
        id
    }

    fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    fn push_bounded(&mut self, entry: FileAttachment) {
        if self.entries.len() >= MAX_ENTRIES_PER_SESSION {
            self.entries.remove(0);
        }
        self.entries.push(entry);
        self.bump();
    }
}

static SESSION_FILES: OnceLock<Mutex<HashMap<String, SessionFilesState>>> = OnceLock::new();

fn store() -> &'static Mutex<HashMap<String, SessionFilesState>> {
    SESSION_FILES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn with_session_mut<R>(session_id: &str, f: impl FnOnce(&mut SessionFilesState) -> R) -> R {
    let mut guard = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_TRACKED_SESSIONS && !guard.contains_key(session_id) {
        guard.clear();
    }
    let state = guard.entry(session_id.to_string()).or_default();
    f(state)
}

fn with_session_ref<R>(session_id: &str, f: impl FnOnce(&SessionFilesState) -> R) -> Option<R> {
    let guard = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get(session_id).map(f)
}

struct ProbedFileMeta {
    size_bytes: u64,
    line_count: Option<u64>,
    is_binary: bool,
}

fn probe_file_meta(path: &Path) -> ProbedFileMeta {
    let size_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut is_binary = false;
    let mut sample = [0u8; BINARY_SNIFF_BYTES];
    if let Ok(mut f) = File::open(path)
        && let Ok(n) = f.read(&mut sample)
    {
        is_binary = sample[..n].contains(&0);
    }

    let line_count = if !is_binary && size_bytes <= MAX_LINE_COUNT_BYTES {
        fs::read(path).ok().and_then(|bytes| {
            std::str::from_utf8(&bytes).ok().map(|text| {
                if text.is_empty() {
                    0
                } else {
                    text.lines().count() as u64
                }
            })
        })
    } else {
        None
    };

    ProbedFileMeta {
        size_bytes,
        line_count,
        is_binary,
    }
}

/// Attach a local file or directory to `session_id` in Ref mode by default (path-only, zero copy).
///
/// If the exact canonical path is already tracked in this session, refreshes its
/// metadata and returns the existing entry without duplicating it.
pub fn attach_path(session_id: &str, raw_path: &Path) -> Result<FileAttachment> {
    if !raw_path.exists() {
        bail!("Path not found: {}", raw_path.display());
    }
    let is_dir = raw_path.is_dir();
    if !is_dir && !raw_path.is_file() {
        bail!(
            "Path is neither a regular file nor a directory: {}",
            raw_path.display()
        );
    }

    let path = canonicalize_or_keep(raw_path);
    let name = basename_of(&path, if is_dir { "dir" } else { "file" });
    let meta = if is_dir {
        ProbedFileMeta {
            size_bytes: 0,
            line_count: None,
            is_binary: false,
        }
    } else {
        probe_file_meta(&path)
    };
    let pinned_at = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();

    Ok(with_session_mut(session_id, |state| {
        if let Some(existing) = state
            .entries
            .iter_mut()
            .rev()
            .find(|e| e.path == path && e.is_dir == is_dir)
        {
            existing.size_bytes = meta.size_bytes;
            existing.line_count = meta.line_count;
            existing.is_binary = meta.is_binary;
            if existing.is_binary {
                existing.inline_pinned = false;
            }
            let cloned = existing.clone();
            state.bump();
            return cloned;
        }

        let id = state.alloc_id(is_dir);
        let entry = FileAttachment {
            id,
            path,
            name,
            is_dir,
            size_bytes: meta.size_bytes,
            line_count: meta.line_count,
            is_binary: meta.is_binary,
            inline_pinned: false,
            pinned_at,
        };
        state.push_bounded(entry.clone());
        entry
    }))
}

/// Toggle inline content pinning (`ref` ↔ `inline`) for file `f#id`.
///
/// Rejects directories and binary files.
pub fn toggle_inline(session_id: &str, id: u64) -> Result<Option<FileAttachment>> {
    let mut guard = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(state) = guard.get_mut(session_id) else {
        return Ok(None);
    };
    let Some(entry) = state.entries.iter_mut().find(|e| !e.is_dir && e.id == id) else {
        return Ok(None);
    };
    if !entry.inline_pinned {
        if !entry.path.is_file() {
            bail!("File no longer exists on disk: {}", entry.path.display());
        }
        let meta = probe_file_meta(&entry.path);
        entry.size_bytes = meta.size_bytes;
        entry.line_count = meta.line_count;
        entry.is_binary = meta.is_binary;
        if entry.is_binary {
            bail!(
                "Cannot inline binary file `{}` — keep it as a ref and inspect with tools.",
                entry.name
            );
        }
    }
    entry.inline_pinned = !entry.inline_pinned;
    let updated = entry.clone();
    state.bump();
    Ok(Some(updated))
}

/// Explicitly set inline content pinning on file `f#id`.
pub fn set_inline(session_id: &str, id: u64, inline: bool) -> Result<Option<FileAttachment>> {
    let mut guard = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(state) = guard.get_mut(session_id) else {
        return Ok(None);
    };
    let Some(entry) = state.entries.iter_mut().find(|e| !e.is_dir && e.id == id) else {
        return Ok(None);
    };
    if inline {
        if !entry.path.is_file() {
            bail!("File no longer exists on disk: {}", entry.path.display());
        }
        let meta = probe_file_meta(&entry.path);
        entry.size_bytes = meta.size_bytes;
        entry.line_count = meta.line_count;
        entry.is_binary = meta.is_binary;
        if entry.is_binary {
            bail!(
                "Cannot inline binary file `{}` — keep it as a ref and inspect with tools.",
                entry.name
            );
        }
    }
    let changed = entry.inline_pinned != inline;
    entry.inline_pinned = inline;
    let updated = entry.clone();
    if changed {
        state.bump();
    }
    Ok(Some(updated))
}

/// Remove a tracked file (`is_dir = false`) or directory (`is_dir = true`) from `session_id`.
/// Never deletes anything on disk.
pub fn remove_entry(session_id: &str, id: u64, is_dir: bool) -> bool {
    let mut guard = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(state) = guard.get_mut(session_id) else {
        return false;
    };
    let before = state.entries.len();
    state
        .entries
        .retain(|e| !(e.is_dir == is_dir && e.id == id));
    let removed = state.entries.len() < before;
    if removed {
        state.bump();
    }
    removed
}

pub fn clear_session(session_id: &str) {
    let mut guard = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(state) = guard.get_mut(session_id)
        && !state.entries.is_empty()
    {
        state.entries.clear();
        state.next_file_id = 0;
        state.next_dir_id = 0;
        state.bump();
    }
}

/// Replace `session_id`'s in-memory file/dir catalog from persisted SQLite rows.
pub fn restore_session(session_id: &str, entries: Vec<FileAttachment>) {
    with_session_mut(session_id, |state| {
        let max_file = entries
            .iter()
            .filter(|e| !e.is_dir)
            .map(|e| e.id)
            .max()
            .unwrap_or(0);
        let max_dir = entries
            .iter()
            .filter(|e| e.is_dir)
            .map(|e| e.id)
            .max()
            .unwrap_or(0);
        state.entries = entries;
        state.next_file_id = max_file + 1;
        state.next_dir_id = max_dir + 1;
        state.bump();
    });
}

/// Copy `from_id`'s tracked files/directories into `to_id` (used when forking a session).
pub fn clone_session(from_id: &str, to_id: &str) {
    let entries = list_session_files(from_id);
    if !entries.is_empty() {
        restore_session(to_id, entries);
    }
}

pub fn revision(session_id: &str) -> u64 {
    with_session_ref(session_id, |s| s.revision).unwrap_or(0)
}

pub fn list_session_files(session_id: &str) -> Vec<FileAttachment> {
    with_session_ref(session_id, |s| s.entries.clone()).unwrap_or_default()
}

pub fn get_entry(session_id: &str, id: u64, is_dir: bool) -> Option<FileAttachment> {
    with_session_ref(session_id, |s| {
        s.entries
            .iter()
            .find(|e| e.is_dir == is_dir && e.id == id)
            .cloned()
    })
    .flatten()
}

/// Resolve a handle token (`f#N`, `file#N`, `d#N`, `dir#N`, or `d#N/relative/subpath`,
/// with optional leading `@`) to a canonical path on disk.
///
/// Rejects `..` path traversal components on `d#N/...` subpaths.
pub fn resolve_handle(session_id: &str, raw: &str) -> Result<Option<(PathBuf, PathBuf)>> {
    let trimmed = raw.trim();
    let token = trimmed.strip_prefix('@').unwrap_or(trimmed);

    // Split optional subpath after `d#N/...`
    let (head, sub) = match token.split_once('/') {
        Some((h, rest)) => (h, Some(rest)),
        None => (token, None),
    };

    let lower = head.to_ascii_lowercase();
    let (is_dir, id_str) = if let Some(rest) = lower
        .strip_prefix("f#")
        .or_else(|| lower.strip_prefix("file#"))
    {
        (false, rest)
    } else if let Some(rest) = lower
        .strip_prefix("d#")
        .or_else(|| lower.strip_prefix("dir#"))
    {
        (true, rest)
    } else {
        return Ok(None);
    };

    let Ok(id) = id_str.parse::<u64>() else {
        return Ok(None);
    };
    if id == 0 {
        return Ok(None);
    }

    let Some(entry) = get_entry(session_id, id, is_dir) else {
        let prefix = if is_dir { "d#" } else { "f#" };
        bail!("Attached path `{prefix}{id}` not found in this session.");
    };

    if !is_dir {
        if sub.is_some() {
            bail!("`f#{id}` is a file, not a directory; cannot traverse subpath '{trimmed}'.");
        }
        if !entry.path.is_file() {
            bail!(
                "Attached file `f#{id}` no longer exists on disk: {}",
                entry.path.display()
            );
        }
        let canon = canonicalize_or_keep(&entry.path);
        let root = canon.parent().unwrap_or(&canon).to_path_buf();
        return Ok(Some((root, canon)));
    }

    if !entry.path.is_dir() {
        bail!(
            "Attached directory `d#{id}` no longer exists on disk: {}",
            entry.path.display()
        );
    }
    let dir_root = canonicalize_or_keep(&entry.path);
    let Some(rel_raw) = sub.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Some((dir_root.clone(), dir_root)));
    };

    let rel = Path::new(rel_raw);
    if rel.is_absolute()
        || rel
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        bail!("Security violation: path traversal blocked in '{trimmed}'");
    }
    let candidate = dir_root.join(rel);
    if !candidate.exists() {
        bail!("Target path does not exist: '{trimmed}'");
    }
    let canon = dunce::canonicalize(&candidate)
        .with_context(|| format!("Failed to resolve '{trimmed}'"))?;
    if !canon.starts_with(&dir_root) {
        bail!("Security violation: '{trimmed}' escapes attached directory d#{id}");
    }
    Ok(Some((dir_root, canon)))
}

/// Returns canonical paths of all existing directories attached to `session_id`,
/// granting session-scoped read-only root access in `ToolContext`.
pub fn session_read_roots(session_id: &str) -> Vec<PathBuf> {
    with_session_ref(session_id, |s| {
        s.entries
            .iter()
            .filter(|e| e.is_dir && e.path.is_dir())
            .map(|e| canonicalize_or_keep(&e.path))
            .collect()
    })
    .unwrap_or_default()
}

/// Returns `true` when `candidate` matches an individual file explicitly attached
/// to `session_id` (exact canonical file match).
pub fn is_session_allowed_file_path(session_id: &str, candidate: &Path) -> bool {
    with_session_ref(session_id, |s| {
        s.entries
            .iter()
            .any(|e| !e.is_dir && e.path.is_file() && paths_match(&e.path, candidate))
    })
    .unwrap_or(false)
}

/// Read live bounded UTF-8 content for an inline-pinned file.
/// Returns `Some((content, truncated))` if the file exists, is non-binary, and is readable.
pub fn read_inline_content(entry: &FileAttachment, max_bytes: usize) -> Option<(String, bool)> {
    if entry.is_dir || entry.is_binary || !entry.path.is_file() {
        return None;
    }
    let mut f = File::open(&entry.path).ok()?;
    let mut buf = Vec::with_capacity(max_bytes.min(entry.size_bytes as usize) + 1);
    let mut take = f.by_ref().take(max_bytes as u64 + 1);
    take.read_to_end(&mut buf).ok()?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
    }
    if buf.iter().take(BINARY_SNIFF_BYTES).any(|&b| b == 0) {
        return None;
    }
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        // Trim any partial multi-byte replacement tail cleanly at char boundary.
        let cut = text.floor_char_boundary(text.len().min(max_bytes));
        text.truncate(cut);
        text.push_str(
            "\n\n[Truncated to 64 KB inline pin limit — use `read_file` for additional lines]",
        );
    }
    Some((text, truncated))
}

/// Format inline-pinned local files as a `<pinned_files>` system-prompt block
/// (rendered alongside `<pinned_pages>`). Returns `None` when no files are inline-pinned.
pub fn format_pinned_files_for_prompt(session_id: &str) -> Option<String> {
    let entries: Vec<FileAttachment> = list_session_files(session_id)
        .into_iter()
        .filter(|e| !e.is_dir && e.inline_pinned && !e.is_binary && e.path.is_file())
        .collect();
    if entries.is_empty() {
        return None;
    }

    let mut out = String::from(
        "<pinned_files>\nUser-pinned local files (live content, always available in this session):\n",
    );
    let mut added = 0usize;
    for entry in entries {
        let Some((content, _)) = read_inline_content(&entry, MAX_INLINE_FILE_BYTES) else {
            continue;
        };
        let name = entry.name.replace('"', "'");
        let path_str = entry.path.display().to_string().replace('"', "'");
        let _ = writeln!(
            out,
            "<file handle=\"{}\" name=\"{name}\" path=\"{path_str}\">\n{}\n</file>",
            entry.handle(),
            content.trim_end()
        );
        added += 1;
    }
    if added == 0 {
        return None;
    }
    out.push_str("</pinned_files>");
    Some(out)
}

/// Format an ephemeral `<session_files>` catalog block for the turn tail
/// listing all attached files (`f#N`) and directories (`d#N`) in `session_id`.
pub fn format_session_files_for_prompt(session_id: &str) -> Option<String> {
    let entries: Vec<FileAttachment> = list_session_files(session_id)
        .into_iter()
        .filter(|e| {
            if e.is_dir {
                e.path.is_dir()
            } else {
                e.path.is_file()
            }
        })
        .collect();
    if entries.is_empty() {
        return None;
    }

    let mut out = String::from(
        "<session_files>\nExternal files and directories attached to this session (read-only access granted; pass handle `f#N`, `d#N`, `d#N/subpath`, or the full path to `read_file`, `search`, `repo_map`, `fs`, or `sqlite`):\n",
    );
    for e in entries {
        let mode = if e.is_dir {
            "dir"
        } else if e.inline_pinned {
            "inline"
        } else {
            "ref"
        };
        let meta = e.format_compact_meta();
        let meta_part = if e.is_dir || meta.is_empty() {
            String::new()
        } else {
            format!(" ({meta})")
        };
        let _ = writeln!(
            out,
            "- `{}` [{mode}] `{}`{meta_part} -> {}",
            e.handle(),
            e.name,
            e.path.display()
        );
    }
    out.push_str("</session_files>");
    Some(out)
}

/// Read up to `max_lines` preview lines (capped at `max_bytes`) from a local text file
/// for the `[3] Context` inspector right-pane preview.
pub fn read_preview_lines(path: &Path, max_lines: usize, max_bytes: usize) -> Vec<String> {
    let Ok(mut f) = File::open(path) else {
        return vec!["(File not readable on disk)".to_string()];
    };
    let mut buf = Vec::with_capacity(max_bytes.min(16_384));
    let mut take = f.by_ref().take(max_bytes as u64);
    if take.read_to_end(&mut buf).is_err() {
        return vec!["(Failed to read file preview)".to_string()];
    }
    if buf.iter().take(BINARY_SNIFF_BYTES).any(|&b| b == 0) {
        return vec!["(Binary file — no text preview)".to_string()];
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<String> = text
        .lines()
        .take(max_lines)
        .map(|l| l.replace('\t', "    "))
        .collect();
    if lines.is_empty() {
        lines.push("(Empty file)".to_string());
    }
    lines
}

/// List up to `max_entries` sorted top-level entries of a directory for the
/// `[3] Context` inspector right-pane preview.
pub fn list_dir_preview(path: &Path, max_entries: usize) -> (Vec<String>, usize) {
    let Ok(rd) = fs::read_dir(path) else {
        return (vec!["(Directory not readable)".to_string()], 0);
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            dirs.push(format!("{name}/"));
        } else {
            files.push(name);
        }
    }
    dirs.sort_unstable();
    files.sort_unstable();
    let total = dirs.len() + files.len();
    let mut combined = Vec::with_capacity(total.min(max_entries));
    for item in dirs.into_iter().chain(files).take(max_entries) {
        combined.push(item);
    }
    (combined, total)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn attach_file_and_dir_ref_by_default_and_resolve_handles() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("notes.md");
        let dir = tmp.path().join("project");
        let sub = dir.join("src");
        fs::create_dir_all(&sub).unwrap();
        let nested = sub.join("lib.rs");
        fs::write(&file, "# Hello\nLine two\n").unwrap();
        fs::write(&nested, "pub fn hi() {}\n").unwrap();

        let sid = format!("sess-freg-{}", std::process::id());
        clear_session(&sid);

        let f1 = attach_path(&sid, &file).unwrap();
        assert_eq!(f1.id, 1);
        assert!(!f1.is_dir);
        assert!(!f1.inline_pinned, "files must default to Ref mode");
        assert_eq!(f1.line_count, Some(2));
        assert!(!f1.is_binary);
        assert_eq!(f1.handle(), "f#1");
        assert!(is_session_allowed_file_path(&sid, &file));

        // Re-attaching the same path deduplicates.
        let f1_dup = attach_path(&sid, &file).unwrap();
        assert_eq!(f1_dup.id, 1);
        assert_eq!(list_session_files(&sid).len(), 1);

        let d1 = attach_path(&sid, &dir).unwrap();
        assert_eq!(d1.id, 1);
        assert!(d1.is_dir);
        assert_eq!(d1.handle(), "d#1");
        assert_eq!(
            session_read_roots(&sid),
            vec![dunce::canonicalize(&dir).unwrap()]
        );

        // Handle resolution: f#1, d#1, d#1/src/lib.rs, traversal blocked.
        let (_, f1_resolved) = resolve_handle(&sid, "f#1").unwrap().unwrap();
        assert_eq!(f1_resolved, dunce::canonicalize(&file).unwrap());

        let (d1_root, nested_resolved) = resolve_handle(&sid, "d#1/src/lib.rs").unwrap().unwrap();
        assert_eq!(d1_root, dunce::canonicalize(&dir).unwrap());
        assert_eq!(nested_resolved, dunce::canonicalize(&nested).unwrap());

        assert!(resolve_handle(&sid, "d#1/../notes.md").is_err());

        // Tail catalog renders both ref file and dir; pinned_files is None until toggled.
        assert!(format_pinned_files_for_prompt(&sid).is_none());
        let tail = format_session_files_for_prompt(&sid).unwrap();
        assert!(tail.contains("<session_files>"), "{tail}");
        assert!(tail.contains("`f#1` [ref] `notes.md`"), "{tail}");
        assert!(tail.contains("`d#1` [dir] `project`"), "{tail}");

        // Toggle inline on f#1 -> shows up in <pinned_files> and updates tail badge to [inline].
        let toggled = toggle_inline(&sid, 1).unwrap().unwrap();
        assert!(toggled.inline_pinned);
        let pinned = format_pinned_files_for_prompt(&sid).unwrap();
        assert!(pinned.contains("<pinned_files>"), "{pinned}");
        assert!(pinned.contains("handle=\"f#1\""), "{pinned}");
        assert!(pinned.contains("# Hello"), "{pinned}");
        let tail2 = format_session_files_for_prompt(&sid).unwrap();
        assert!(tail2.contains("`f#1` [inline]"), "{tail2}");
    }

    #[test]
    fn binary_file_attaches_as_ref_and_rejects_inline_pin() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("data.bin");
        fs::write(&bin, [0u8, 1, 2, 3, 0, 255]).unwrap();

        let sid = format!("sess-freg-bin-{}", std::process::id());
        clear_session(&sid);

        let f1 = attach_path(&sid, &bin).unwrap();
        assert!(f1.is_binary);
        assert!(!f1.inline_pinned);
        assert!(toggle_inline(&sid, 1).is_err());
    }
}
