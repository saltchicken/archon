use anyhow::{Context, Result, bail};
use std::{
    fmt::Write as _,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write as _},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::io::{AsyncRead, AsyncReadExt};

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

        fs::rename(&tmp_path, target_path).context("Error committing atomic file write")?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    write_res
}

/// Reads `reader` to EOF, retaining only the first `cap` bytes.
///
/// Unlike a naive `Take(reader, cap).read_to_end(...)`, this keeps draining
/// the stream *after* `cap` bytes so a writer blocked on a full pipe (e.g. a
/// chatty child process) is never starved; only the first `cap` bytes are kept
/// in memory and the rest is discarded. This prevents the classic deadlock
/// where a child blocks writing to a full pipe, the parent stops reading, and
/// `child.wait()` hangs until the timeout fires (surfacing as a spurious
/// timeout + SIGKILL of a command that was still making progress).
pub async fn drain_capped<R: AsyncRead + Unpin>(
    mut reader: R,
    cap: u64,
) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        if (buf.len() as u64) < cap {
            let room = (cap - buf.len() as u64) as usize;
            buf.extend_from_slice(&chunk[..n.min(room)]);
        }
    }
    Ok(buf)
}

fn is_binary_sample(sample: &[u8]) -> bool {
    if sample.is_empty() {
        return false;
    }
    let ctrl_count = sample
        .iter()
        .filter(|&&b| b < 32 && !matches!(b, b'\n' | b'\r' | b'\t' | 0x0C))
        .count();
    sample.contains(&0) || (ctrl_count as f32 / sample.len() as f32) > 0.3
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
        if is_binary_sample(sample) {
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
    line_numbers: bool,
    max_output_size: usize,
) -> Result<String> {
    if !target_path.is_file() {
        bail!("Target is not a file: {display_path}");
    }

    let unranged = start_line.is_none() && end_line.is_none();
    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or(usize::MAX);
    if start > end {
        bail!("Invalid line range: start_line ({start}) cannot be greater than end_line ({end})");
    }

    let mut file = File::open(target_path).context("Error opening file")?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
    // Reserve headroom for the pagination footer so output stays <= max_output_size
    // and never triggers mid-line byte truncation or destructive prose condensation.
    let footer_reserve = 160usize;
    let byte_budget = max_output_size.saturating_sub(footer_reserve).max(64);

    let mut sample = [0u8; 8192];
    let sample_len = file.read(&mut sample).context("Error reading file")?;
    if sample_len == 0 {
        return Ok(if unranged && !line_numbers {
            String::new()
        } else {
            "(Empty file)".into()
        });
    }
    if is_binary_sample(&sample[..sample_len]) {
        bail!("Binary file detected: {display_path}");
    }

    let can_fast_path = unranged && !line_numbers && file_len <= byte_budget as u64;
    let mut prefix = Vec::with_capacity(if can_fast_path {
        file_len as usize
    } else {
        sample_len
    });
    prefix.extend_from_slice(&sample[..sample_len]);

    // Fast path: full raw file read when no line range or line numbering is requested
    // AND the entire file fits comfortably inside `byte_budget`.
    if can_fast_path {
        let remaining_limit = (byte_budget as u64)
            .saturating_sub(sample_len as u64)
            .saturating_add(1);
        Read::by_ref(&mut file)
            .take(remaining_limit)
            .read_to_end(&mut prefix)
            .context("Error reading file")?;
        if prefix.len() <= byte_budget {
            return Ok(String::from_utf8_lossy(&prefix).into_owned());
        }
    }

    let mut reader = BufReader::new(Read::chain(std::io::Cursor::new(prefix), file));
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
            let formatted = if line_numbers {
                format!("{line_no}: {trimmed}\n")
            } else {
                format!("{trimmed}\n")
            };

            if shown_start.is_some() && out.len() + formatted.len() > byte_budget {
                hit_cap = true;
                continue;
            }

            if formatted.len() > byte_budget {
                // Single huge line (e.g. minified JS/JSON): truncate cleanly at a char boundary.
                let keep = byte_budget.saturating_sub(32).max(64);
                let cut = formatted.floor_char_boundary(keep.min(formatted.len()));
                out.push_str(&formatted[..cut]);
                out.push_str("... [line truncated]\n");
                shown_start.get_or_insert(line_no);
                shown_end = line_no;
                hit_cap = true;
                continue;
            }

            out.push_str(&formatted);
            shown_start.get_or_insert(line_no);
            shown_end = line_no;
        }
    }

    if line_no == 0 {
        return Ok("(Empty file)".into());
    }

    if let Some(first) = shown_start {
        if hit_cap && shown_end < line_no {
            let next_start = shown_end + 1;
            let _ = write!(
                out,
                "\n[Showing lines {first}..{shown_end} of {line_no} — output capped at line boundary; pass start_line={next_start} to read further]"
            );
        } else {
            let _ = write!(out, "\n[Showing lines {first}..{shown_end} of {line_no}]");
        }
    } else {
        bail!("Requested start_line ({start}) exceeds total lines in file ({line_no})");
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn unranged_large_file_paginates_on_line_boundary_within_budget() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("big.rs");
        let content: String = (1..=100)
            .map(|i| format!("pub fn helper_{i:03}() -> usize {{ {i} }}\n"))
            .collect();
        fs::write(&path, &content).unwrap();

        let max_out = 600;
        let out = read_file_contents(&path, "big.rs", None, None, false, max_out).unwrap();
        assert!(
            out.len() <= max_out,
            "output ({}) exceeded max_output_size ({max_out})",
            out.len()
        );
        assert!(out.contains("pub fn helper_001()"));
        assert!(
            out.contains("[Showing lines 1.."),
            "missing pagination footer: {out}"
        );
        assert!(
            out.contains("of 100 — output capped at line boundary; pass start_line="),
            "missing next start_line hint: {out}"
        );
    }

    #[test]
    fn unranged_small_file_returns_verbatim_and_empty_returns_empty() {
        let dir = TempDir::new().unwrap();
        let empty = dir.path().join("empty.txt");
        fs::write(&empty, "").unwrap();
        assert_eq!(
            read_file_contents(&empty, "empty.txt", None, None, false, 4096).unwrap(),
            ""
        );

        let small = dir.path().join("small.rs");
        fs::write(&small, "fn main() {}\n").unwrap();
        assert_eq!(
            read_file_contents(&small, "small.rs", None, None, false, 4096).unwrap(),
            "fn main() {}\n"
        );
    }

    #[test]
    fn ranged_read_defaults_to_verbatim_and_supports_compact_line_numbers() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("sample.rs");
        fs::write(&path, "line1\nline2\nline3\nline4\n").unwrap();

        let verbatim =
            read_file_contents(&path, "sample.rs", Some(2), Some(3), false, 4096).unwrap();
        assert_eq!(verbatim, "line2\nline3\n\n[Showing lines 2..3 of 4]");

        let numbered =
            read_file_contents(&path, "sample.rs", Some(2), Some(3), true, 4096).unwrap();
        assert_eq!(numbered, "2: line2\n3: line3\n\n[Showing lines 2..3 of 4]");

        let full_numbered = read_file_contents(&path, "sample.rs", None, None, true, 4096).unwrap();
        assert_eq!(
            full_numbered,
            "1: line1\n2: line2\n3: line3\n4: line4\n\n[Showing lines 1..4 of 4]"
        );
    }

    #[test]
    fn binary_file_is_rejected() {
        let dir = TempDir::new().unwrap();
        let bin = dir.path().join("blob.bin");
        fs::write(&bin, [0x89, b'P', b'N', b'G', 0x00, 0x01, 0x02]).unwrap();

        let err = read_file_contents(&bin, "blob.bin", None, None, false, 4096)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Binary file detected"), "{err}");
    }
}
