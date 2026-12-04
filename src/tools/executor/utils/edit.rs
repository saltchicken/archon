use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::borrow::Cow;

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct EditHunk {
    /// The exact, unique block of text to search for.
    pub search_string: String,
    /// The replacement text to substitute in place of `search_string`.
    pub replace_string: String,
}

fn normalize_eol(s: &str, use_crlf: bool) -> String {
    let lf = s.replace("\r\n", "\n");
    if use_crlf {
        lf.replace('\n', "\r\n")
    } else {
        lf
    }
}

fn locate_hunk_span(
    content: &str,
    file_path: &str,
    search: &str,
    replace: &str,
    hunk_label: &str,
) -> Result<(usize, usize, String)> {
    if search.is_empty() {
        bail!("{hunk_label}: search_string cannot be empty");
    }

    let mut matches: Vec<usize> = content.match_indices(search).map(|(i, _)| i).collect();
    let mut effective_search = Cow::Borrowed(search);
    let mut effective_replace = Cow::Borrowed(replace);

    if matches.is_empty() && search.contains('\n') {
        let target_crlf = content.contains("\r\n");
        let alt_search = normalize_eol(search, target_crlf);
        let alt_matches: Vec<usize> = content.match_indices(&alt_search).map(|(i, _)| i).collect();
        if !alt_matches.is_empty() {
            matches = alt_matches;
            effective_search = Cow::Owned(alt_search);
            effective_replace = Cow::Owned(normalize_eol(replace, target_crlf));
        }
    }

    // Fallback: whitespace-insensitive line matching under `canonical_line`.
    // Tolerates leading indentation, internal-whitespace, and stray outer
    // blank-line differences that commonly occur when an LLM reconstructs code
    // from memory. Applies to single-line searches too; ambiguous windows are
    // still rejected (see `find_canonical_match`).
    if matches.is_empty()
        && let Some((start, end)) = find_canonical_match(content, search)
    {
        let matched_text = &content[start..end];
        let target_crlf = matched_text.contains("\r\n");
        return Ok((start, end, normalize_eol(replace, target_crlf)));
    }

    match matches.as_slice() {
        [] => {
            let hint = nearest_match_hint(content, search);
            bail!("{hunk_label}: search_string not found in {file_path}.{hint}")
        }
        &[start] => Ok((
            start,
            start + effective_search.len(),
            effective_replace.into_owned(),
        )),
        n => bail!(
            "{hunk_label}: search_string matched {} times in {file_path}. Provide more surrounding context to make it unique.",
            n.len()
        ),
    }
}

/// Canonical form of a line used for *matching only* (never for the
/// replacement): both ends trimmed and internal whitespace runs collapsed to
/// single spaces. Two lines are "equal" under this form when their non-whitespace
/// content and token order are identical, which tolerates leading indentation,
/// tabs-vs-spaces, and extra internal spacing.
fn canonical_line(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Finds a search string in content by comparing lines under [`canonical_line`].
/// Tolerates leading indentation, internal-whitespace, and leading/trailing
/// blank-line differences that commonly occur when an LLM reconstructs code
/// from memory. Works for single-line searches too.
///
/// The matched region spans whole lines (including their original leading
/// indentation) and excludes the final newline; callers splice the replacement
/// in verbatim, so the replacement should include any indentation it wants to
/// preserve. Ambiguous windows (more than one candidate) are rejected by
/// returning `None`, so a wrong region is never silently edited.
fn find_canonical_match(content: &str, search: &str) -> Option<(usize, usize)> {
    // Canonical search lines, dropping leading/trailing blank lines so a stray
    // blank line in the model's search string does not break matching.
    let mut search_lines: Vec<String> = search.lines().map(canonical_line).collect();
    while search_lines.first().is_some_and(|l| l.is_empty()) {
        search_lines.remove(0);
    }
    while search_lines.last().is_some_and(|l| l.is_empty()) {
        search_lines.pop();
    }
    let window = search_lines.len();
    if window == 0 {
        return None;
    }

    // (byte_offset, trimmed_len, canonical) per content line. Using
    // split_inclusive keeps byte offsets stable so spans map back into `content`.
    let mut content_lines: Vec<(usize, usize, String)> = Vec::new();
    let mut offset = 0usize;
    for line in content.split_inclusive('\n') {
        let text = line.trim_end_matches(['\n', '\r']);
        content_lines.push((offset, text.len(), canonical_line(text)));
        offset += line.len();
    }

    if content_lines.len() < window {
        return None;
    }

    let mut candidates: Vec<usize> = Vec::new();
    for i in 0..=(content_lines.len() - window) {
        let all_match = (0..window).all(|j| content_lines[i + j].2 == search_lines[j]);
        if all_match {
            candidates.push(i);
        }
    }

    let [start_line] = candidates.as_slice() else {
        return None;
    };

    let start_byte = content_lines[*start_line].0;
    let end_line_idx = start_line + window - 1;
    let end_byte = content_lines[end_line_idx].0 + content_lines[end_line_idx].1;

    Some((start_byte, end_byte))
}

/// Produces an actionable hint for the error message by locating the closest
/// line-based match and showing the real file content with line numbers and a
/// per-line match marker, so the model can copy the exact text (including
/// indentation) and retry in a single step. Always shown when any line is
/// partially similar; empty only when nothing in the file resembles the search.
fn nearest_match_hint(content: &str, search: &str) -> String {
    let mut search_lines: Vec<String> = search.lines().map(canonical_line).collect();
    while search_lines.first().is_some_and(|l| l.is_empty()) {
        search_lines.remove(0);
    }
    while search_lines.last().is_some_and(|l| l.is_empty()) {
        search_lines.pop();
    }
    let window = search_lines.len();
    if window == 0 {
        return String::new();
    }

    let raw_lines: Vec<&str> = content.lines().collect();
    if raw_lines.len() < window {
        return String::new();
    }

    let canon_lines: Vec<String> = raw_lines.iter().map(|l| canonical_line(l)).collect();

    let mut best_score = 0usize;
    let mut best_start = 0usize;
    for i in 0..=(raw_lines.len() - window) {
        let score = (0..window)
            .filter(|&j| canon_lines[i + j] == search_lines[j])
            .count();
        if score > best_score {
            best_score = score;
            best_start = i;
        }
    }

    if best_score == 0 {
        return String::new();
    }

    let show = window.min(8);
    let mut out = String::new();
    out.push_str(&format!(
        "\n  Closest region near line {} ({} of {} line(s) matched under whitespace normalization).\n",
        best_start + 1,
        best_score,
        window
    ));
    out.push_str("  File lines (copy the exact text, including indentation, and retry):\n");
    for (j, expected) in search_lines.iter().take(show).enumerate() {
        let idx = best_start + j;
        let matched = canon_lines[idx] == *expected;
        let marker = if matched { "  " } else { "!=" };
        out.push_str(&format!(
            "    {:>4} {} {}\n",
            idx + 1,
            marker,
            raw_lines[idx]
        ));
    }
    if window > 8 {
        out.push_str("      ... (window truncated)\n");
    }
    out
}

pub fn apply_hunks_to_str(content: &str, file_path: &str, edits: &[EditHunk]) -> Result<String> {
    if edits.is_empty() {
        bail!("'edits' array cannot be empty");
    }

    let total = edits.len();
    let label_for = |idx: usize| {
        if total == 1 {
            "Edit".into()
        } else {
            format!("Hunk {}/{total}", idx + 1)
        }
    };

    let mut resolved: Vec<(usize, usize, usize, String)> = Vec::with_capacity(total);
    for (idx, hunk) in edits.iter().enumerate() {
        let (start, end, replacement) = locate_hunk_span(
            content,
            file_path,
            &hunk.search_string,
            &hunk.replace_string,
            &label_for(idx),
        )?;
        for &(prev_idx, prev_start, prev_end, _) in &resolved {
            if start < prev_end && prev_start < end {
                bail!(
                    "{} and {} overlap in {file_path}. Edits must be disjoint.",
                    label_for(prev_idx),
                    label_for(idx)
                );
            }
        }
        resolved.push((idx, start, end, replacement));
    }

    resolved.sort_by_key(|&(_, start, _, _)| start);

    let mut out = String::with_capacity(content.len());
    let mut cursor = 0;
    for (_, start, end, replacement) in resolved {
        out.push_str(&content[cursor..start]);
        out.push_str(&replacement);
        cursor = end;
    }
    out.push_str(&content[cursor..]);
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────
// Hashline: hash-anchored editing (used by the `edit_file` tool)
//
// Replaces the old search/replace model for `edit_file`. Edits reference lines
// by a `LINE#HASH` anchor (as shown in `read_file` / `search` output) instead of
// by exact text, so they are robust to whitespace drift and unambiguous even
// when the same text appears many times. The shared hashing lives in
// `super::hashline`; `EditHunk`/`apply_hunks_to_str` above remain for the
// `dotfiles` and `skill` tools.
// ─────────────────────────────────────────────────────────────────────────────

use super::hashline;
use std::collections::BTreeMap;

/// A single hash-anchored edit operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HashEditOp {
    /// Replace the line at `pos` (or `pos..=end`) with `lines`.
    Replace,
    /// Insert `lines` after the line at `pos`; omit `pos` to append at EOF.
    InsertAfter,
    /// Insert `lines` before the line at `pos`; omit `pos` to prepend at BOF.
    InsertBefore,
    /// Delete the line at `pos` (or `pos..=end`).
    Delete,
}

/// A single hash-anchored edit. All anchors are `"LINE#HASH"` strings exactly as
/// printed by `read_file` / `search` (e.g. `"42#a3"`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct HashEdit {
    /// Operation: "replace", "insert_after", "insert_before", or "delete".
    pub op: HashEditOp,
    /// Target anchor as "LINE#HASH" (e.g. "42#a3"). Omit only for EOF append
    /// (`insert_after`) or BOF prepend (`insert_before`).
    pub pos: Option<String>,
    /// Optional inclusive end anchor as "LINE#HASH" for multi-line `replace` or
    /// `delete`. Must be on the same or a later line than `pos`.
    pub end: Option<String>,
    /// Raw replacement or inserted lines (no "LINE#HASH:" prefixes). Required
    /// for `replace`, `insert_after`, `insert_before`; ignored for `delete`.
    pub lines: Option<Vec<String>>,
}

/// A fully-resolved edit: where to insert new lines and which original lines to
/// drop. `remove` is a half-open `[lo, hi)` range of 0-based line indices.
struct ResolvedEdit {
    /// 0-based index (in `[0, n]`) at which the replacement lines are inserted.
    insert_at: usize,
    /// Half-open `[lo, hi)` range of original lines to remove, if any.
    remove: Option<(usize, usize)>,
    /// New lines to insert (raw text, no trailing EOL).
    replacement: Vec<String>,
}

fn edit_label(idx: usize, total: usize) -> String {
    if total == 1 {
        "Edit".to_string()
    } else {
        format!("Edit {}/{}", idx + 1, total)
    }
}

/// Parse a `"LINE#HASH"` anchor into `(1-based line, hash fragment)`.
fn parse_anchor(anchor: &str) -> Result<(usize, String)> {
    let (line_str, hash) = anchor.split_once('#').ok_or_else(|| {
        anyhow::anyhow!(
            "invalid anchor '{}': expected the form LINE#HASH (e.g. 42#a3)",
            anchor.trim()
        )
    })?;
    let line = line_str.trim().parse::<usize>().map_err(|_| {
        anyhow::anyhow!("invalid anchor '{}': line number must be a positive integer", anchor.trim())
    })?;
    if line == 0 {
        anyhow::bail!("invalid anchor '{}': line numbers are 1-based", anchor.trim());
    }
    let hash = hash.trim().to_ascii_lowercase();
    if hash.is_empty() || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
        anyhow::bail!("invalid anchor '{}': hash must be 1-2 hex characters", anchor.trim());
    }
    Ok((line, hash))
}

/// Verify that `line` in the file carries the expected hash, with an actionable
/// error (showing the real content + hash) when it does not.
fn verify_anchor(
    lines: &[&str],
    hashes: &[String],
    line: usize,
    provided_hash: &str,
    file_path: &str,
) -> Result<()> {
    if line > lines.len() {
        anyhow::bail!(
            "anchor line {line} is beyond the end of {file_path} ({} line(s))",
            lines.len()
        );
    }
    let idx = line - 1;
    let actual = &hashes[idx];
    if !hashline::line_hash_matches(provided_hash, actual) {
        anyhow::bail!(
            "anchor mismatch at line {line} in {file_path}: expected hash '{provided_hash}' but that line has hash '{actual}' (content: {:?}). The file may have changed — re-read it and copy the current anchor.",
            lines[idx]
        );
    }
    Ok(())
}

fn require_lines(edit: &HashEdit, label: &str) -> Result<Vec<String>> {
    let lines = edit
        .lines
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("{label}: this operation requires a non-null 'lines' array"))?;
    Ok(lines.iter().map(|l| l.to_string()).collect())
}

fn resolve_edit(
    edit: &HashEdit,
    lines: &[&str],
    hashes: &[String],
    file_path: &str,
    n: usize,
    label: &str,
) -> Result<ResolvedEdit> {
    match edit.op {
        HashEditOp::Replace => {
            let pos = parse_anchor(
                edit.pos
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("{label}: 'replace' requires 'pos'"))?,
            )?;
            let end = match &edit.end {
                Some(e) => parse_anchor(e)?,
                None => (pos.0, pos.1.clone()),
            };
            if end.0 < pos.0 {
                anyhow::bail!("{label}: 'end' line {} is before 'pos' line {}", end.0, pos.0);
            }
            verify_anchor(lines, hashes, pos.0, &pos.1, file_path)?;
            if end.0 != pos.0 {
                verify_anchor(lines, hashes, end.0, &end.1, file_path)?;
            }
            let replacement = require_lines(edit, label)?;
            Ok(ResolvedEdit {
                insert_at: pos.0 - 1,
                remove: Some((pos.0 - 1, end.0)),
                replacement,
            })
        }
        HashEditOp::Delete => {
            let pos = parse_anchor(
                edit.pos
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("{label}: 'delete' requires 'pos'"))?,
            )?;
            let end = match &edit.end {
                Some(e) => parse_anchor(e)?,
                None => (pos.0, pos.1.clone()),
            };
            if end.0 < pos.0 {
                anyhow::bail!("{label}: 'end' line {} is before 'pos' line {}", end.0, pos.0);
            }
            verify_anchor(lines, hashes, pos.0, &pos.1, file_path)?;
            if end.0 != pos.0 {
                verify_anchor(lines, hashes, end.0, &end.1, file_path)?;
            }
            Ok(ResolvedEdit {
                insert_at: pos.0 - 1,
                remove: Some((pos.0 - 1, end.0)),
                replacement: Vec::new(),
            })
        }
        HashEditOp::InsertAfter => {
            if edit.end.is_some() {
                anyhow::bail!("{label}: 'insert_after' does not take an 'end' anchor");
            }
            let replacement = require_lines(edit, label)?;
            let insert_at = match &edit.pos {
                Some(p) => {
                    let (line, hash) = parse_anchor(p)?;
                    verify_anchor(lines, hashes, line, &hash, file_path)?;
                    line // after 1-based `line` == 0-based index `line`
                }
                None => n, // EOF append
            };
            Ok(ResolvedEdit {
                insert_at,
                remove: None,
                replacement,
            })
        }
        HashEditOp::InsertBefore => {
            if edit.end.is_some() {
                anyhow::bail!("{label}: 'insert_before' does not take an 'end' anchor");
            }
            let replacement = require_lines(edit, label)?;
            let insert_at = match &edit.pos {
                Some(p) => {
                    let (line, hash) = parse_anchor(p)?;
                    verify_anchor(lines, hashes, line, &hash, file_path)?;
                    line - 1 // before 1-based `line` == 0-based index `line-1`
                }
                None => 0, // BOF prepend
            };
            Ok(ResolvedEdit {
                insert_at,
                remove: None,
                replacement,
            })
        }
    }
}

fn check_conflict(a: &ResolvedEdit, b: &ResolvedEdit, file_path: &str) -> Result<()> {
    if let (Some((alo, ahi)), Some((blo, bhi))) = (a.remove, b.remove)
        && alo < bhi
            && blo < ahi
    {
        anyhow::bail!(
            "Edits overlap in {file_path}: two edits modify the same line range. Split them into disjoint edits."
        );
    }
    if let Some((blo, bhi)) = b.remove
        && blo < a.insert_at
            && a.insert_at < bhi
    {
        anyhow::bail!("Edits conflict in {file_path}: one edit inserts inside the range another removes.");
    }
    if let Some((alo, ahi)) = a.remove
        && alo < b.insert_at
            && b.insert_at < ahi
    {
        anyhow::bail!("Edits conflict in {file_path}: one edit inserts inside the range another removes.");
    }
    Ok(())
}

/// Apply a batch of hash-anchored [`HashEdit`]s to `content` atomically, returning
/// the new file contents. All anchors are validated against the current content
/// before any change is made; overlapping edits are rejected.
pub fn apply_hash_edits(content: &str, file_path: &str, edits: &[HashEdit]) -> Result<String> {
    if edits.is_empty() {
        anyhow::bail!("'edits' array cannot be empty");
    }

    let lines: Vec<&str> = content.lines().collect();
    let n = lines.len();
    let hashes = hashline::compute_line_hashes(content);

    let mut resolved: Vec<ResolvedEdit> = Vec::with_capacity(edits.len());
    for (idx, edit) in edits.iter().enumerate() {
        let label = edit_label(idx, edits.len());
        resolved.push(resolve_edit(edit, &lines, &hashes, file_path, n, &label)?);
    }

    for a in 0..resolved.len() {
        for b in (a + 1)..resolved.len() {
            check_conflict(&resolved[a], &resolved[b], file_path)?;
        }
    }

    // Group insertions by target index (preserving array order per index) and
    // collect removal ranges.
    let mut insertions: BTreeMap<usize, Vec<Vec<String>>> = BTreeMap::new();
    let mut removed: Vec<(usize, usize)> = Vec::new();
    for r in &resolved {
        if !r.replacement.is_empty() {
            insertions.entry(r.insert_at).or_default().push(r.replacement.clone());
        }
        if let Some(range) = r.remove {
            removed.push(range);
        }
    }

    let is_removed = |i: usize| removed.iter().any(|&(lo, hi)| lo <= i && i < hi);

    let mut out_lines: Vec<String> = Vec::with_capacity(n);
    for (i, line) in lines.iter().enumerate() {
        if let Some(blocks) = insertions.get(&i) {
            for block in blocks {
                out_lines.extend(block.iter().cloned());
            }
        }
        if !is_removed(i) {
            out_lines.push(line.to_string());
        }
    }
    // Insertions anchored at EOF (index n) come after the last original line.
    if let Some(blocks) = insertions.get(&n) {
        for block in blocks {
            out_lines.extend(block.iter().cloned());
        }
    }

    // Rejoin with the file's dominant line ending, preserving its trailing-newline style.
    let eol = if content.contains("\r\n") { "\r\n" } else { "\n" };
    let ends_with_nl = content.ends_with('\n') || content.is_empty();
    let mut out = out_lines.join(eol);
    if !out_lines.is_empty() && ends_with_nl {
        out.push_str(eol);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_still_works() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let hunk = EditHunk {
            search_string: "let x = 1;".into(),
            replace_string: "let x = 2;".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn foo() {\n    let x = 2;\n}\n");
    }

    #[test]
    fn trailing_whitespace_fallback_matches() {
        // File has trailing spaces on line 2, but search_string doesn't.
        let content = "fn foo() {\n    let x = 1;   \n}\n";
        let hunk = EditHunk {
            search_string: "fn foo() {\n    let x = 1;\n}".into(),
            replace_string: "fn bar() {\n    let y = 2;\n}".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn bar() {\n    let y = 2;\n}\n");
    }

    #[test]
    fn extra_trailing_whitespace_in_search_is_ignored() {
        // Search has trailing spaces that aren't in the file.
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let hunk = EditHunk {
            search_string: "fn foo() {\n    let x = 1;   \n}".into(),
            replace_string: "fn bar() {\n    let y = 2;\n}".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn bar() {\n    let y = 2;\n}\n");
    }

    #[test]
    fn ambiguous_whitespace_match_fails() {
        // Two identical blocks — whitespace-insensitive match is ambiguous.
        let content = "let a = 1;\nlet b = 2;\nlet a = 1;\nlet b = 2;\n";
        let hunk = EditHunk {
            search_string: "let a = 1;\nlet b = 2;".into(),
            replace_string: "let c = 3;\nlet d = 4;".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]);
        assert!(result.is_err());
    }

    #[test]
    fn single_line_exact_substring_match() {
        // Single-line searches that are exact substrings still match (Tier 0).
        let content = "let x = 1;   \n";
        let hunk = EditHunk {
            search_string: "let x = 1;".into(),
            replace_string: "let x = 2;".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "let x = 2;   \n");
    }

    #[test]
    fn single_line_internal_whitespace_matches_via_canonical() {
        // Internal-whitespace differences no longer block single-line edits.
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let hunk = EditHunk {
            search_string: "let x   =   1;".into(),
            replace_string: "    let x = 2;".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn foo() {\n    let x = 2;\n}\n");
    }

    #[test]
    fn indentation_drift_multiline_matches() {
        // File uses 4-space indent; search uses 2-space indent.
        let content = "fn foo() {\n    let x = 1;\n    let y = 2;\n}\n";
        let hunk = EditHunk {
            search_string: "fn foo() {\n  let x = 1;\n  let y = 2;\n}".into(),
            replace_string: "fn bar() {\n    let x = 9;\n    let y = 9;\n}".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn bar() {\n    let x = 9;\n    let y = 9;\n}\n");
    }

    #[test]
    fn outer_blank_lines_in_search_are_ignored() {
        // A leading blank line in the search string is tolerated.
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let hunk = EditHunk {
            search_string: "\nfn foo() {\n    let x = 1;\n}".into(),
            replace_string: "fn bar() {\n    let y = 2;\n}".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn bar() {\n    let y = 2;\n}\n");
    }

    #[test]
    fn ambiguous_single_line_fails() {
        // Two identical lines → match is ambiguous → rejected (no silent edit).
        let content = "let a = 1;\nlet a = 1;\n";
        let hunk = EditHunk {
            search_string: "let a = 1;".into(),
            replace_string: "let a = 2;".into(),
        };
        let result = apply_hunks_to_str(content, "test.rs", &[hunk]);
        assert!(result.is_err());
    }

    #[test]
    fn canonical_match_preserves_file_line_ending() {
        // CRLF file with an LF/indentation-drifted search must not corrupt endings.
        let content = "fn foo() {\r\n    let x = 1;\r\n}\r\n";
        let hunk = EditHunk {
            search_string: "fn foo() {\n  let x = 1;\n}".into(),
            replace_string: "fn bar() {\n    let y = 2;\n}".into(),
        };
        let result = apply_hunks_to_str(content, "crlf.rs", &[hunk]).unwrap();
        assert_eq!(result, "fn bar() {\r\n    let y = 2;\r\n}\r\n");
    }

    #[test]
    fn hint_shows_numbered_region_with_markers() {
        let content = "fn foo() {\n    let x = 1;\n    let z = 0;\n}\n";
        // One line's indentation differs → partial match, expect a hint.
        let hint = nearest_match_hint(content, "fn foo() {\nlet x = 1;\n}");
        assert!(
            hint.contains("line 1"),
            "hint should reference line numbers: {hint}"
        );
        assert!(
            hint.contains("fn foo() {"),
            "hint should show file content: {hint}"
        );
        assert!(
            hint.contains("!="),
            "hint should mark a mismatched line: {hint}"
        );
    }

    #[test]
    fn hint_empty_when_no_similarity() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let hint = nearest_match_hint(content, "completely unrelated text here");
        assert_eq!(hint, String::new());
    }

    // ── Hashline tests ────────────────────────────────────────────────────────

    fn anchor_for(content: &str, line: usize) -> String {
        let hashes = super::hashline::compute_line_hashes(content);
        format!("{}#{}", line, hashes[line - 1])
    }

    #[test]
    fn hashline_replace_single_line() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let pos = anchor_for(content, 2);
        let edits = vec![HashEdit {
            op: HashEditOp::Replace,
            pos: Some(pos),
            end: None,
            lines: Some(vec!["    let x = 2;".into()]),
        }];
        let result = apply_hash_edits(content, "test.rs", &edits).unwrap();
        assert_eq!(result, "fn foo() {\n    let x = 2;\n}\n");
    }

    #[test]
    fn hashline_replace_multiline_range() {
        let content = "a\nb\nc\nd\n";
        let pos = anchor_for(content, 2);
        let end = anchor_for(content, 3);
        let edits = vec![HashEdit {
            op: HashEditOp::Replace,
            pos: Some(pos),
            end: Some(end),
            lines: Some(vec!["X".into(), "Y".into()]),
        }];
        let result = apply_hash_edits(content, "t.txt", &edits).unwrap();
        assert_eq!(result, "a\nX\nY\nd\n");
    }

    #[test]
    fn hashline_delete_range() {
        let content = "a\nb\nc\nd\n";
        let pos = anchor_for(content, 2);
        let end = anchor_for(content, 3);
        let edits = vec![HashEdit {
            op: HashEditOp::Delete,
            pos: Some(pos),
            end: Some(end),
            lines: None,
        }];
        let result = apply_hash_edits(content, "t.txt", &edits).unwrap();
        assert_eq!(result, "a\nd\n");
    }

    #[test]
    fn hashline_insert_after_and_before() {
        let content = "a\nb\nc\n";
        let after_a = anchor_for(content, 1);
        let before_c = anchor_for(content, 3);
        let edits = vec![
            HashEdit {
                op: HashEditOp::InsertAfter,
                pos: Some(after_a),
                end: None,
                lines: Some(vec!["A2".into()]),
            },
            HashEdit {
                op: HashEditOp::InsertBefore,
                pos: Some(before_c),
                end: None,
                lines: Some(vec!["C0".into()]),
            },
        ];
        let result = apply_hash_edits(content, "t.txt", &edits).unwrap();
        assert_eq!(result, "a\nA2\nb\nC0\nc\n");
    }

    #[test]
    fn hashline_eof_append_and_bof_prepend() {
        let content = "b\nc\n";
        let edits = vec![
            HashEdit {
                op: HashEditOp::InsertAfter,
                pos: None, // EOF append
                end: None,
                lines: Some(vec!["Z".into()]),
            },
            HashEdit {
                op: HashEditOp::InsertBefore,
                pos: None, // BOF prepend
                end: None,
                lines: Some(vec!["A".into()]),
            },
        ];
        let result = apply_hash_edits(content, "t.txt", &edits).unwrap();
        assert_eq!(result, "A\nb\nc\nZ\n");
    }

    #[test]
    fn hashline_multiple_disjoint_edits_in_one_call() {
        let content = "1\n2\n3\n4\n5\n";
        let edits = vec![
            HashEdit {
                op: HashEditOp::Replace,
                pos: Some(anchor_for(content, 1)),
                end: None,
                lines: Some(vec!["one!".into()]),
            },
            HashEdit {
                op: HashEditOp::Delete,
                pos: Some(anchor_for(content, 5)),
                end: None,
                lines: None,
            },
        ];
        let result = apply_hash_edits(content, "t.txt", &edits).unwrap();
        assert_eq!(result, "one!\n2\n3\n4\n");
    }

    #[test]
    fn hashline_rejects_bad_hash() {
        let content = "a\nb\nc\n";
        let edits = vec![HashEdit {
            op: HashEditOp::Replace,
            pos: Some("2#ff".into()), // wrong hash for line 2
            end: None,
            lines: Some(vec!["X".into()]),
        }];
        let err = apply_hash_edits(content, "t.txt", &edits).unwrap_err();
        assert!(err.to_string().contains("anchor mismatch"), "{err}");
    }

    #[test]
    fn hashline_rejects_line_out_of_range() {
        let content = "a\nb\n";
        let edits = vec![HashEdit {
            op: HashEditOp::Delete,
            pos: Some("9#00".into()),
            end: None,
            lines: None,
        }];
        let err = apply_hash_edits(content, "t.txt", &edits).unwrap_err();
        assert!(err.to_string().contains("beyond the end"), "{err}");
    }

    #[test]
    fn hashline_rejects_overlapping_edits() {
        let content = "a\nb\nc\nd\n";
        let edits = vec![
            HashEdit {
                op: HashEditOp::Replace,
                pos: Some(anchor_for(content, 1)),
                end: Some(anchor_for(content, 2)),
                lines: Some(vec!["X".into()]),
            },
            HashEdit {
                op: HashEditOp::Delete,
                pos: Some(anchor_for(content, 2)),
                end: None,
                lines: None,
            },
        ];
        let err = apply_hash_edits(content, "t.txt", &edits).unwrap_err();
        assert!(err.to_string().contains("overlap"), "{err}");
    }

    #[test]
    fn hashline_requires_lines_for_replace() {
        let content = "a\nb\n";
        let edits = vec![HashEdit {
            op: HashEditOp::Replace,
            pos: Some(anchor_for(content, 1)),
            end: None,
            lines: None,
        }];
        let err = apply_hash_edits(content, "t.txt", &edits).unwrap_err();
        assert!(err.to_string().contains("requires"), "{err}");
    }

    #[test]
    fn hashline_preserves_crlf() {
        let content = "a\r\nb\r\nc\r\n";
        let edits = vec![HashEdit {
            op: HashEditOp::Replace,
            pos: Some(anchor_for(content, 2)),
            end: None,
            lines: Some(vec!["B".into()]),
        }];
        let result = apply_hash_edits(content, "t.txt", &edits).unwrap();
        assert_eq!(result, "a\r\nB\r\nc\r\n");
    }

    #[test]
    fn hashline_empty_edits_rejected() {
        let err = apply_hash_edits("a\n", "t.txt", &[]).unwrap_err();
        assert!(err.to_string().contains("cannot be empty"), "{err}");
    }
}
