use anyhow::{Context, Result, bail};
use std::{
    fmt::Write as _,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write as _},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::io::{AsyncRead, AsyncReadExt};

use super::hashline;

pub enum FileOutcome {
    Content(String),
    Skipped(&'static str),
    Error(String),
}

pub fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn render_directory_listing<F>(
    target: &Path,
    root: &Path,
    display: &str,
    max_depth: usize,
    max_output_size: usize,
    mut allow_entry: F,
) -> Result<String>
where
    F: FnMut(&Path) -> bool,
{
    if target.is_file() {
        return Ok(format!(
            "{display} (file, {})",
            format_size(target.metadata()?.len())
        ));
    }

    let mut out = format!("Directory listing for '{display}' (max_depth: {max_depth}):\n");
    let mut count = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn walk<F: FnMut(&Path) -> bool>(
        dir: &Path,
        root: &Path,
        depth: usize,
        max_depth: usize,
        out: &mut String,
        max_output_size: usize,
        count: &mut usize,
        allow_entry: &mut F,
    ) -> Result<()> {
        let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
            .with_context(|| format!("Failed to read directory {}", dir.display()))?
            .flatten()
            .collect();

        entries.sort_by(|a, b| {
            let a_dir = a.file_type().is_ok_and(|t| t.is_dir());
            let b_dir = b.file_type().is_ok_and(|t| t.is_dir());
            b_dir
                .cmp(&a_dir)
                .then_with(|| a.file_name().cmp(&b.file_name()))
        });

        let indent = "  ".repeat(depth);
        for entry in entries {
            if out.len() > max_output_size {
                break;
            }
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if name == ".git" || !allow_entry(&path) {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            *count += 1;

            if meta.is_dir() {
                let child_count = fs::read_dir(&path)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|e| e.file_name() != ".git" && allow_entry(&e.path()))
                    .count();
                let _ = writeln!(out, "{indent}{name}/ ({child_count} items)");
                if depth < max_depth
                    && let Ok(canon) = dunce::canonicalize(&path)
                    && canon.starts_with(root)
                {
                    walk(
                        &canon,
                        root,
                        depth + 1,
                        max_depth,
                        out,
                        max_output_size,
                        count,
                        allow_entry,
                    )?;
                }
            } else {
                let _ = writeln!(out, "{indent}{name} ({})", format_size(meta.len()));
            }
        }
        Ok(())
    }

    walk(
        target,
        root,
        1,
        max_depth,
        &mut out,
        max_output_size,
        &mut count,
        &mut allow_entry,
    )?;

    if count == 0 {
        Ok(format!("Directory '{display}' is empty."))
    } else {
        Ok(out.trim_end().to_string())
    }
}

/// Atomically writes `content` to `target_path` via a sibling temporary file,
/// preserving existing file permissions when overwriting an existing file.
pub fn atomic_write_file(target_path: &Path, content: impl AsRef<[u8]>) -> Result<()> {
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let existing_perms = fs::metadata(target_path).ok().map(|m| m.permissions());

    let file_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let pid = std::process::id();

    let (mut tmp_file, tmp_path) = (0..64u32)
        .find_map(|attempt| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let candidate = parent.join(format!(".{file_name}.archon-{pid}-{nanos}-{attempt}.tmp"));
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
                .ok()
                .map(|f| (f, candidate))
        })
        .context("Failed to create temporary file for atomic write")?;

    let write_res = (|| -> Result<()> {
        tmp_file
            .write_all(content.as_ref())
            .context("Error writing to temporary file")?;
        tmp_file
            .sync_all()
            .context("Error syncing temporary file to disk")?;
        drop(tmp_file);

        if let Some(perms) = existing_perms {
            fs::set_permissions(&tmp_path, perms)
                .context("Error preserving file permissions on temporary file")?;
        }

        // Try atomic rename first; fall back to copy+remove if it fails for
        // any reason (ENOTDIR from path-resolution mismatches on btrfs subvolumes,
        // EXDEV cross-device, symlinked directories, etc.).
        if let Err(e) = fs::rename(&tmp_path, target_path) {
            fs::copy(&tmp_path, target_path)
                .with_context(|| format!("Error copying file into place (rename failed: {e})"))?;
            fs::remove_file(&tmp_path)
                .context("Error removing temp file after copy fallback")?;
        }
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    write_res
}

pub async fn read_capped<R: AsyncRead + Unpin>(
    mut reader: R,
    cap: u64,
) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    (&mut reader).take(cap).read_to_end(&mut buf).await?;
    Ok(buf)
}

pub fn read_text_file_inspected(path: &Path, max_file_size: u64) -> FileOutcome {
    let res: Result<FileOutcome, std::io::Error> = (|| {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Ok(FileOutcome::Content(String::new()));
        }
        if len > max_file_size {
            return Ok(FileOutcome::Error(
                "File exceeds maximum size limit.".into(),
            ));
        }

        let mut chunk = [0u8; 8192];
        let n = file.read(&mut chunk)?;
        if n == 0 {
            return Ok(FileOutcome::Content(String::new()));
        }
        let sample = &chunk[..n];
        let ctrl_count = sample
            .iter()
            .filter(|&&b| b < 32 && !matches!(b, b'\n' | b'\r' | b'\t' | 0x0C))
            .count();
        if sample.contains(&0) || (ctrl_count as f32 / sample.len() as f32) > 0.3 {
            return Ok(FileOutcome::Skipped("Binary file detected."));
        }

        let mut buffer = Vec::with_capacity(len as usize);
        buffer.extend_from_slice(sample);
        file.read_to_end(&mut buffer)?;

        Ok(match String::from_utf8(buffer) {
            Ok(s) => FileOutcome::Content(s),
            Err(_) => FileOutcome::Skipped("Non-UTF-8 text / binary file detected."),
        })
    })();

    res.unwrap_or_else(|e| FileOutcome::Error(format!("Error reading file: {e}")))
}

pub fn read_utf8_capped(path: &Path, max_file_size: u64) -> Option<String> {
    match read_text_file_inspected(path, max_file_size) {
        FileOutcome::Content(s) if !s.is_empty() => Some(s),
        _ => None,
    }
}

pub fn read_file_contents(
    target_path: &Path,
    display_path: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
    max_output_size: usize,
    hash_mode: bool,
) -> Result<String> {
    if !target_path.is_file() {
        bail!("Target is not a file: {display_path}");
    }

    // Hashline mode: tag every line with `LINE#HASH:` and expose the file hash so
    // the model can anchor `edit_file` calls (and guard `create_file` overwrites).
    if hash_mode {
        return read_file_contents_hashed(
            target_path,
            start_line,
            end_line,
            max_output_size,
        );
    }

    let file = File::open(target_path).context("Error opening file")?;

    // Fast path: full raw file read when no line range is requested
    if start_line.is_none() && end_line.is_none() {
        let cap = (max_output_size as u64).saturating_add(1);
        let mut buf = Vec::new();
        file.take(cap)
            .read_to_end(&mut buf)
            .context("Error reading file")?;
        return Ok(String::from_utf8_lossy(&buf).into_owned());
    }

    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or(usize::MAX);
    if start > end {
        bail!("Invalid line range: start_line ({start}) cannot be greater than end_line ({end})");
    }

    let mut reader = BufReader::new(file);
    let mut raw_line = Vec::new();
    let mut line_no = 0usize;
    let mut shown_start = None;
    let mut shown_end = 0usize;
    let mut out = String::new();
    let mut hit_cap = false;

    loop {
        raw_line.clear();
        let bytes_read = reader
            .read_until(b'\n', &mut raw_line)
            .context("Error reading file line")?;
        if bytes_read == 0 {
            break;
        }
        line_no += 1;

        if line_no >= start && line_no <= end && !hit_cap {
            let text = String::from_utf8_lossy(&raw_line);
            let trimmed = text.trim_end_matches(['\r', '\n']);
            let _ = writeln!(out, "{line_no:>4}: {trimmed}");
            shown_start.get_or_insert(line_no);
            shown_end = line_no;

            if out.len() > max_output_size {
                hit_cap = true;
            }
        }
    }

    if line_no == 0 {
        return Ok("(Empty file)".into());
    }

    if let Some(first) = shown_start {
        let _ = write!(out, "\n[Showing lines {first}..{shown_end} of {line_no}]");
    } else {
        bail!("Requested start_line ({start}) exceeds total lines in file ({line_no})");
    }

    Ok(out)
}

/// Hashline variant of [`read_file_contents`]: reads the whole file, tags every
/// line with `LINE#HASH:`, and leads with a `[file_hash: <hash>]` header so the
/// model can anchor `edit_file` calls and guard `create_file` overwrites.
pub fn read_file_contents_hashed(
    target_path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
    max_output_size: usize,
) -> Result<String> {
    let bytes = fs::read(target_path).context("Error reading file")?;
    let content = String::from_utf8_lossy(&bytes).into_owned();
    let file_hash = hashline::file_hash_bytes(&bytes);

    let lines: Vec<&str> = content.lines().collect();
    let hashes = hashline::compute_line_hashes(&content);
    let total = lines.len();

    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or(total);
    if start > end {
        bail!("Invalid line range: start_line ({start}) cannot be greater than end_line ({end})");
    }

    let mut out = String::new();
    let _ = writeln!(out, "[file_hash: {file_hash}]");

    if total == 0 {
        out.push_str("(Empty file)");
        return Ok(out);
    }
    if start > total {
        bail!("Requested start_line ({start}) exceeds total lines in file ({total})");
    }

    let shown_end = end.min(total);
    for line_no in start..=shown_end {
        let idx = line_no - 1;
        let _ = writeln!(out, "{}", hashline::format_line(line_no, &hashes[idx], lines[idx]));
        if out.len() > max_output_size {
            break;
        }
    }

    if start_line.is_some() || end_line.is_some() {
        let _ = write!(out, "\n[Showing lines {start}..{shown_end} of {total}]");
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// End-to-end contract: anchors emitted by `read_file` hash mode must be
    /// accepted verbatim by `edit_file`, and the `[file_hash:]` header must match
    /// what `create_file` computes for the same bytes.
    #[test]
    fn read_hash_anchors_round_trip_into_edit_and_create() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.txt");
        std::fs::write(&path, "alpha\nbeta\ngamma\n").unwrap();

        // read_file hash-mode output.
        let out = read_file_contents_hashed(&path, None, None, 4096).unwrap();
        assert!(out.starts_with("[file_hash: "), "unexpected header: {out}");
        let file_hash = out
            .lines()
            .next()
            .unwrap()
            .trim_start_matches("[file_hash: ")
            .trim_end_matches(']')
            .trim()
            .to_string();
        assert_eq!(file_hash.len(), 8, "file hash should be 8 hex chars: {out}");

        // Pull the anchor for line 2 ("beta") straight out of the rendered output.
        let line2 = out.lines().find(|l| l.ends_with(":beta")).unwrap();
        let (anchor, _text) = line2.split_once(':').unwrap();
        let (line_str, hash) = anchor.split_once('#').unwrap();
        assert_eq!(line_str, "2", "line 2 anchor should be on line 2: {line2}");

        // That exact anchor must be accepted by apply_hash_edits.
        let content = std::fs::read_to_string(&path).unwrap();
        let edits = vec![super::super::edit::HashEdit {
            op: super::super::edit::HashEditOp::Replace,
            pos: Some(format!("{line_str}#{hash}")),
            end: None,
            lines: Some(vec!["BETA".to_string()]),
        }];
        let updated = super::super::edit::apply_hash_edits(&content, "sample.txt", &edits).unwrap();
        assert_eq!(updated, "alpha\nBETA\ngamma\n");

        // The header hash must equal what create_file computes over the same bytes.
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(file_hash, hashline::file_hash_bytes(&bytes));
    }

    #[test]
    fn read_hash_mode_respects_line_range() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.txt");
        std::fs::write(&path, "alpha\nbeta\ngamma\ndelta\n").unwrap();

        let out = read_file_contents_hashed(&path, Some(2), Some(3), 4096).unwrap();
        assert!(out.starts_with("[file_hash: "), "unexpected header: {out}");
        // Only lines 2 and 3 are shown, each tagged.
        let body: Vec<&str> = out.lines().skip(1).collect();
        assert!(body.iter().any(|l| l.ends_with(":beta")), "{out}");
        assert!(body.iter().any(|l| l.ends_with(":gamma")), "{out}");
        assert!(!body.iter().any(|l| l.ends_with(":alpha")), "{out}");
        assert!(!body.iter().any(|l| l.ends_with(":delta")), "{out}");
        assert!(out.contains("[Showing lines 2..3 of 4]"), "{out}");
    }
}
