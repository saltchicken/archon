//! Shared persistent media-saving layer.
//!
//! Promotes produced or attached media from ephemeral cache/session locations
//! into a durable user output directory (defaulting to
//! `$XDG_DATA_HOME/archon/output` or `~/.local/share/archon/output`), organized
//! into `images/`, `videos/`, and `audio/` subdirectories.
//!
//! Shared by the TUI Context modal (`s`), inline media right-click menu,
//! `/save` slash command, and the model-facing `save_media` tool.

use crate::external_files::{MediaFileKind, classify_media_path};
use anyhow::{Context, Result, bail};
use std::{
    fs::{self, File},
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

const MAX_COLLISION_ATTEMPTS: usize = 10_000;
const COMPARE_BUF_SIZE: usize = 64 * 1024;

/// Resolve the base directory for explicitly saved media.
///
/// If `raw` (from `app.media_save_dir`) is non-empty, expands `~/...` and
/// `$VAR`; relative paths are anchored against `workspace_root`. Otherwise
/// falls back to `$XDG_DATA_HOME/archon/output` (via `dirs::data_local_dir()`),
/// `~/.local/share/archon/output`, or `std::env::temp_dir()/archon/output`.
pub fn resolve_media_save_dir(raw: &str, workspace_root: &Path) -> PathBuf {
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        let expanded = crate::config::expand_tilde(trimmed);
        return if expanded.is_absolute() {
            expanded
        } else {
            workspace_root.join(expanded)
        };
    }
    let base = dirs::data_local_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".local/share")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("archon").join("output")
}

/// Subdirectory under the save root for a given media modality.
pub const fn subdir_for_kind(kind: MediaFileKind) -> &'static str {
    match kind {
        MediaFileKind::Image => "images",
        MediaFileKind::Video => "videos",
        MediaFileKind::Audio => "audio",
    }
}

/// Human-readable noun for a media modality.
pub const fn kind_noun(kind: MediaFileKind) -> &'static str {
    match kind {
        MediaFileKind::Image => "image",
        MediaFileKind::Video => "video",
        MediaFileKind::Audio => "audio",
    }
}

/// Result of a [`save_media_file`] operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveMediaResult {
    /// Final destination path inside the save directory.
    pub dest_path: PathBuf,
    /// Media modality (`Image`, `Video`, or `Audio`).
    pub kind: MediaFileKind,
    /// `true` when the file was already saved (either source already resided
    /// inside `save_root` with no custom rename, or an identical file already
    /// existed at the destination filename).
    pub already_saved: bool,
    /// File size in bytes.
    pub bytes: u64,
}

/// Copy `src` into `save_root/{images,videos,audio}/` without disturbing the
/// source file (preserving session handles, inline previews, and lineage).
///
/// Behavior:
/// - If `custom_name` is omitted and `src` already resides inside `save_root`,
///   returns `already_saved = true` without duplicating it.
/// - If `custom_name` is provided, rejects path separators / `..` traversal
///   and ensures the destination extension matches `src`'s extension so the
///   format is never silently mismatched.
/// - Before appending `_2`, `_3`, ... on a filename collision, checks whether
///   the existing destination file has identical bytes; if so, returns
///   `already_saved = true` instead of duplicating.
/// - Copies through a temporary file in the destination directory and persists
///   via `persist_noclobber` so partial files never appear and concurrent saves
///   cannot overwrite each other.
pub fn save_media_file(
    src: &Path,
    kind_hint: Option<MediaFileKind>,
    custom_name: Option<&str>,
    save_root: &Path,
) -> Result<SaveMediaResult> {
    if src.as_os_str().is_empty() {
        bail!("Source media path is empty.");
    }
    if !src.exists() {
        bail!("Media file not found: {}", src.display());
    }
    if !src.is_file() {
        bail!("Media path is not a regular file: {}", src.display());
    }

    let kind = kind_hint
        .or_else(|| classify_media_path(src))
        .ok_or_else(|| anyhow::anyhow!("Unsupported media file type: {}", src.display()))?;

    let canon_src = dunce::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    let src_bytes = fs::metadata(&canon_src)
        .with_context(|| format!("Failed to read metadata for {}", canon_src.display()))?
        .len();

    let custom = custom_name.map(str::trim).filter(|s| !s.is_empty());

    // If the file is already inside `save_root` and no custom rename was asked
    // for, treat it as already saved rather than creating a duplicate alongside it.
    if custom.is_none()
        && let Ok(canon_root) = dunce::canonicalize(save_root)
        && canon_src.starts_with(&canon_root)
    {
        return Ok(SaveMediaResult {
            dest_path: canon_src,
            kind,
            already_saved: true,
            bytes: src_bytes,
        });
    }

    let filename = build_target_filename(&canon_src, custom)?;
    let dest_dir = save_root.join(subdir_for_kind(kind));
    fs::create_dir_all(&dest_dir).with_context(|| {
        format!(
            "Failed to create media output directory: {}",
            dest_dir.display()
        )
    })?;

    let (stem, ext) = split_stem_ext(&filename);

    for attempt in 0..MAX_COLLISION_ATTEMPTS {
        let candidate_name = if attempt == 0 {
            filename.clone()
        } else if ext.is_empty() {
            format!("{stem}_{}", attempt + 1)
        } else {
            format!("{stem}_{}.{ext}", attempt + 1)
        };
        let candidate = dest_dir.join(&candidate_name);

        if candidate.exists() {
            if files_identical(&canon_src, &candidate, src_bytes)? {
                return Ok(SaveMediaResult {
                    dest_path: candidate,
                    kind,
                    already_saved: true,
                    bytes: src_bytes,
                });
            }
            continue;
        }

        let tmp = tempfile::Builder::new()
            .prefix(".archon-save-")
            .tempfile_in(&dest_dir)
            .with_context(|| {
                format!("Failed to create temporary file in {}", dest_dir.display())
            })?;

        fs::copy(&canon_src, tmp.path()).with_context(|| {
            format!(
                "Failed to copy {} to {}",
                canon_src.display(),
                candidate.display()
            )
        })?;

        match tmp.persist_noclobber(&candidate) {
            Ok(_) => {
                return Ok(SaveMediaResult {
                    dest_path: candidate,
                    kind,
                    already_saved: false,
                    bytes: src_bytes,
                });
            }
            Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists => {
                // Another concurrent save raced into the same filename; retry.
                continue;
            }
            Err(err) => {
                return Err(err.error).with_context(|| {
                    format!("Failed to finalize saved media at {}", candidate.display())
                });
            }
        }
    }

    bail!(
        "Could not find an available filename for '{filename}' in {} after {MAX_COLLISION_ATTEMPTS} attempts",
        dest_dir.display()
    )
}

fn build_target_filename(src: &Path, custom_name: Option<&str>) -> Result<String> {
    let src_ext = src
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty());

    if let Some(raw) = custom_name {
        validate_custom_name(raw)?;
        let final_name = if let Some(ext) = src_ext {
            if let Some((stem, tail)) = raw.rsplit_once('.')
                && !stem.is_empty()
                && tail.eq_ignore_ascii_case(ext)
            {
                format!("{stem}.{ext}")
            } else {
                format!("{raw}.{ext}")
            }
        } else {
            raw.to_string()
        };
        return Ok(final_name);
    }

    let base = src
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("media");
    Ok(base.to_string())
}

fn validate_custom_name(raw: &str) -> Result<()> {
    if raw.is_empty() {
        bail!("Custom filename cannot be empty.");
    }
    if raw == "." || raw == ".." || raw.contains("..") {
        bail!("Invalid filename '{raw}': path traversal ('..') is not allowed.");
    }
    if raw.contains('/') || raw.contains('\\') {
        bail!("Invalid filename '{raw}': directory separators are not allowed.");
    }
    if raw.chars().any(|c| c.is_control() || c == '\0') {
        bail!("Invalid filename '{raw}': control characters are not allowed.");
    }
    if raw.starts_with('.') {
        bail!("Invalid filename '{raw}': filename cannot start with '.'.");
    }
    Ok(())
}

fn split_stem_ext(filename: &str) -> (&str, &str) {
    match filename.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() => (stem, ext),
        _ => (filename, ""),
    }
}

fn files_identical(a: &Path, b: &Path, a_len: u64) -> Result<bool> {
    let Ok(b_meta) = fs::metadata(b) else {
        return Ok(false);
    };
    if !b_meta.is_file() || b_meta.len() != a_len {
        return Ok(false);
    }

    let mut ra =
        BufReader::new(File::open(a).with_context(|| format!("Cannot read {}", a.display()))?);
    let mut rb =
        BufReader::new(File::open(b).with_context(|| format!("Cannot read {}", b.display()))?);
    let mut buf_a = [0u8; COMPARE_BUF_SIZE];
    let mut buf_b = [0u8; COMPARE_BUF_SIZE];

    loop {
        let na = read_chunk(&mut ra, &mut buf_a)?;
        let nb = read_chunk(&mut rb, &mut buf_b)?;
        if na != nb || buf_a[..na] != buf_b[..nb] {
            return Ok(false);
        }
        if na == 0 {
            return Ok(true);
        }
    }
}

fn read_chunk(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// Format a concise user-facing summary of a [`SaveMediaResult`].
pub fn format_save_summary(label: &str, result: &SaveMediaResult) -> String {
    if result.already_saved {
        format!("{label} already saved at {}", result.dest_path.display())
    } else {
        format!("Saved {label} -> {}", result.dest_path.display())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn resolve_media_save_dir_defaults_and_overrides() {
        let ws = Path::new("/tmp/workspace");

        let def = resolve_media_save_dir("", ws);
        assert!(
            def.ends_with(Path::new("archon").join("output")),
            "expected .../archon/output, got {}",
            def.display()
        );

        let abs = resolve_media_save_dir("/custom/saved", ws);
        assert_eq!(abs, PathBuf::from("/custom/saved"));

        let rel = resolve_media_save_dir("exports/media", ws);
        assert_eq!(rel, ws.join("exports/media"));

        let tilde = resolve_media_save_dir("~/.local/share/archon/output", ws);
        assert!(tilde.is_absolute());
        assert!(tilde.ends_with(Path::new(".local/share/archon/output")));
    }

    #[test]
    fn save_media_routes_by_kind_and_is_idempotent() {
        let src_dir = tempfile::tempdir().unwrap();
        let save_dir = tempfile::tempdir().unwrap();

        let img = src_dir.path().join("Krea2_00001_.png");
        let vid = src_dir.path().join("clip.mp4");
        let aud = src_dir.path().join("song.flac");
        fs::write(&img, b"png-bytes-1").unwrap();
        fs::write(&vid, b"mp4-bytes-1").unwrap();
        fs::write(&aud, b"flac-bytes-1").unwrap();

        let r1 = save_media_file(&img, None, None, save_dir.path()).unwrap();
        assert!(!r1.already_saved);
        assert_eq!(r1.kind, MediaFileKind::Image);
        assert_eq!(
            r1.dest_path,
            save_dir.path().join("images/Krea2_00001_.png")
        );
        assert_eq!(fs::read(&r1.dest_path).unwrap(), b"png-bytes-1");
        assert!(img.exists(), "source file must remain intact");

        // Second save of identical file is idempotent.
        let r1_again = save_media_file(&img, None, None, save_dir.path()).unwrap();
        assert!(r1_again.already_saved);
        assert_eq!(r1_again.dest_path, r1.dest_path);

        // Saving the already-saved destination path itself is a no-op.
        let r1_in_place = save_media_file(&r1.dest_path, None, None, save_dir.path()).unwrap();
        assert!(r1_in_place.already_saved);
        assert_eq!(
            r1_in_place.dest_path,
            dunce::canonicalize(&r1.dest_path).unwrap()
        );

        let rv = save_media_file(&vid, None, None, save_dir.path()).unwrap();
        assert_eq!(rv.kind, MediaFileKind::Video);
        assert_eq!(rv.dest_path, save_dir.path().join("videos/clip.mp4"));

        let ra = save_media_file(&aud, None, None, save_dir.path()).unwrap();
        assert_eq!(ra.kind, MediaFileKind::Audio);
        assert_eq!(ra.dest_path, save_dir.path().join("audio/song.flac"));
    }

    #[test]
    fn save_media_handles_collisions_and_custom_names() {
        let src_dir = tempfile::tempdir().unwrap();
        let save_dir = tempfile::tempdir().unwrap();

        let img1 = src_dir.path().join("shot.png");
        fs::write(&img1, b"version-one").unwrap();
        let r1 = save_media_file(&img1, None, Some("hero_banner"), save_dir.path()).unwrap();
        assert!(!r1.already_saved);
        assert_eq!(r1.dest_path, save_dir.path().join("images/hero_banner.png"));

        // Passing the matching extension doesn't double-append `.png.png`.
        let r1_ext =
            save_media_file(&img1, None, Some("hero_banner.PNG"), save_dir.path()).unwrap();
        assert!(r1_ext.already_saved);

        // Different content with the same name gets `_2` suffix instead of clobbering.
        let img2 = src_dir.path().join("shot2.png");
        fs::write(&img2, b"version-two-different").unwrap();
        let r2 = save_media_file(&img2, None, Some("hero_banner"), save_dir.path()).unwrap();
        assert!(!r2.already_saved);
        assert_eq!(
            r2.dest_path,
            save_dir.path().join("images/hero_banner_2.png")
        );
        assert_eq!(fs::read(&r1.dest_path).unwrap(), b"version-one");
        assert_eq!(fs::read(&r2.dest_path).unwrap(), b"version-two-different");

        // Dots in custom names preserve source extension.
        let r3 = save_media_file(&img2, None, Some("scene_1.2"), save_dir.path()).unwrap();
        assert_eq!(r3.dest_path, save_dir.path().join("images/scene_1.2.png"));
    }

    #[test]
    fn save_media_rejects_traversal_and_invalid_names() {
        let src_dir = tempfile::tempdir().unwrap();
        let save_dir = tempfile::tempdir().unwrap();
        let img = src_dir.path().join("a.png");
        fs::write(&img, b"png").unwrap();

        for bad in ["../escape", "sub/dir", "a\\b", ".hidden", ".."] {
            let err = save_media_file(&img, None, Some(bad), save_dir.path()).unwrap_err();
            assert!(
                err.to_string().contains("Invalid filename"),
                "expected invalid filename error for {bad:?}, got: {err}"
            );
        }
    }
}
