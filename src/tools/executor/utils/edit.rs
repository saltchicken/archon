use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::borrow::Cow;

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct EditHunk {
    /// The exact, unique block of text to search for.
    pub search_string: String,
    /// The replacement text to substitute in place of `search_string`.
    pub replace_string: String,
    /// Optional 1-based starting line hint to disambiguate when `search_string`
    /// appears multiple times in the file.
    #[serde(default, deserialize_with = "super::serde_helpers::opt_usize")]
    pub start_line: Option<usize>,
}

fn normalize_eol(s: &str, use_crlf: bool) -> String {
    let lf = s.replace("\r\n", "\n");
    if use_crlf {
        lf.replace('\n', "\r\n")
    } else {
        lf
    }
}

/// Computes 1-based line numbers for sorted byte offsets into `content`.
fn byte_offsets_to_lines(content: &str, offsets: &[usize]) -> Vec<usize> {
    let mut lines = Vec::with_capacity(offsets.len());
    let mut line_no = 1usize;
    let mut prev_pos = 0usize;
    for &off in offsets {
        let clamped = off.min(content.len());
        if clamped >= prev_pos {
            line_no += content[prev_pos..clamped]
                .bytes()
                .filter(|&b| b == b'\n')
                .count();
            prev_pos = clamped;
        } else {
            line_no = 1 + content[..clamped].bytes().filter(|&b| b == b'\n').count();
            prev_pos = clamped;
        }
        lines.push(line_no);
    }
    lines
}

fn format_line_list(lines: &[usize]) -> String {
    const MAX_SHOWN: usize = 8;
    let shown: Vec<String> = lines.iter().take(MAX_SHOWN).map(usize::to_string).collect();
    if lines.len() > MAX_SHOWN {
        format!(
            "{}, ... (+{} more)",
            shown.join(", "),
            lines.len() - MAX_SHOWN
        )
    } else {
        shown.join(", ")
    }
}

/// Safely disambiguates candidate indices using a 1-based `start_line` hint.
///
/// Selects a candidate ONLY when either:
/// 1. Exactly one candidate starts on `hint_line`, OR
/// 2. Exactly one candidate starts within ±5 lines of `hint_line` (tolerating
///    minor line shifts while rejecting adjacent duplicate lines).
fn disambiguate_by_start_line(
    candidate_lines: &[usize],
    start_line: Option<usize>,
) -> Option<usize> {
    let hint = start_line.filter(|&l| l >= 1)?;
    let exact: Vec<usize> = candidate_lines
        .iter()
        .enumerate()
        .filter_map(|(idx, &line)| (line == hint).then_some(idx))
        .collect();
    if let [idx] = exact.as_slice() {
        return Some(*idx);
    }

    let near: Vec<usize> = candidate_lines
        .iter()
        .enumerate()
        .filter_map(|(idx, &line)| (line.abs_diff(hint) <= 5).then_some(idx))
        .collect();
    if let [idx] = near.as_slice() {
        return Some(*idx);
    }
    None
}

/// Parses a single line-number prefix of the form `  42: code` or `  42- code`
/// (as emitted by ranged `read_file` and `search`), returning `(line_no, rest)`.
fn split_line_number_prefix(line: &str) -> Option<(usize, &str)> {
    let trimmed_start = line.trim_start_matches(' ');
    if line.len() - trimmed_start.len() > 6 {
        return None;
    }
    let digit_len = trimmed_start
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digit_len == 0 || digit_len > 6 {
        return None;
    }
    let num: usize = trimmed_start[..digit_len].parse().ok()?;
    if num == 0 {
        return None;
    }
    let after_digits = &trimmed_start[digit_len..];
    let sep = after_digits.as_bytes().first().copied()?;
    if !matches!(sep, b':' | b'-') {
        return None;
    }
    let after_sep = &after_digits[1..];
    if after_sep.is_empty() {
        Some((num, ""))
    } else if let Some(rest) = after_sep.strip_prefix(' ') {
        Some((num, rest))
    } else {
        None
    }
}

/// If *every* line in `block` carries a sequential 1-based line-number prefix
/// (`  42: ...` / `  42- ...`), strips the prefix and returns `(stripped, first_line_no)`.
fn strip_numbered_block(block: &str) -> Option<(String, usize)> {
    let raw_lines: Vec<&str> = block.split('\n').collect();
    if raw_lines.is_empty() {
        return None;
    }
    let mut out_lines = Vec::with_capacity(raw_lines.len());
    let mut first_num: Option<usize> = None;
    let mut expected_next: Option<usize> = None;
    let mut stripped_count = 0usize;

    for (idx, &raw) in raw_lines.iter().enumerate() {
        let clean = raw.trim_end_matches('\r');
        if idx + 1 == raw_lines.len() && clean.is_empty() && stripped_count > 0 {
            out_lines.push("");
            continue;
        }
        let (num, rest) = split_line_number_prefix(clean)?;
        if let Some(exp) = expected_next
            && num != exp
        {
            return None;
        }
        first_num.get_or_insert(num);
        expected_next = Some(num + 1);
        stripped_count += 1;
        out_lines.push(rest);
    }

    if stripped_count == 0 {
        return None;
    }
    Some((out_lines.join("\n"), first_num?))
}

fn leading_spaces_only(line: &str) -> Option<usize> {
    let ws_bytes = line
        .bytes()
        .take_while(|b| matches!(b, b' ' | b'\t'))
        .count();
    let ws = &line[..ws_bytes];
    if ws.contains('\t') {
        None
    } else {
        Some(ws.len())
    }
}

fn min_space_indent(text: &str) -> Option<usize> {
    let mut min_indent: Option<usize> = None;
    for line in text.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.trim().is_empty() {
            continue;
        }
        let spaces = leading_spaces_only(trimmed)?;
        min_indent = Some(min_indent.map_or(spaces, |m| m.min(spaces)));
    }
    min_indent
}

/// Preserves relative block indentation when `search` and `replace` share a
/// drifted base indentation relative to `matched_text` (e.g. file uses 8 spaces
/// while the model wrote both `search` and `replace` at 4 spaces or 0 spaces).
/// If `replace` already matches `matched_text`'s base indent, it is left untouched.
fn adjust_replacement_indent(matched_text: &str, search: &str, replace: &str) -> String {
    let (Some(file_min), Some(search_min), Some(replace_min)) = (
        min_space_indent(matched_text),
        min_space_indent(search),
        min_space_indent(replace),
    ) else {
        return replace.to_string();
    };

    if replace_min != search_min || file_min == search_min {
        return replace.to_string();
    }

    let raw_lines: Vec<&str> = replace.split('\n').collect();
    let adjusted: Vec<String> = raw_lines
        .into_iter()
        .map(|line| {
            let clean = line.trim_end_matches('\r');
            if clean.trim().is_empty() {
                clean.to_string()
            } else if file_min > search_min {
                let pad = " ".repeat(file_min - search_min);
                format!("{pad}{clean}")
            } else {
                let drop =
                    (search_min - file_min).min(clean.bytes().take_while(|&b| b == b' ').count());
                clean[drop..].to_string()
            }
        })
        .collect();
    adjusted.join("\n")
}

enum CanonicalSearchOutcome {
    Unique(usize, usize),
    Ambiguous(Vec<usize>),
    NotFound,
}

fn locate_hunk_span(
    content: &str,
    file_path: &str,
    hunk: &EditHunk,
    hunk_label: &str,
) -> Result<(usize, usize, String)> {
    let raw_search = hunk.search_string.as_str();
    let raw_replace = hunk.replace_string.as_str();
    if raw_search.is_empty() {
        bail!("{hunk_label}: search_string cannot be empty");
    }

    if let Some(res) = try_locate_hunk_span(
        content,
        file_path,
        raw_search,
        raw_replace,
        hunk.start_line,
        hunk_label,
    )? {
        return Ok(res);
    }

    if let Some((stripped_search, inferred_line)) = strip_numbered_block(raw_search)
        && !stripped_search.is_empty()
    {
        let stripped_replace = strip_numbered_block(raw_replace)
            .map(|(r, _)| r)
            .unwrap_or_else(|| raw_replace.to_string());
        let effective_line = hunk.start_line.or(Some(inferred_line));
        if let Some(res) = try_locate_hunk_span(
            content,
            file_path,
            &stripped_search,
            &stripped_replace,
            effective_line,
            hunk_label,
        )? {
            return Ok(res);
        }
    }

    let hint = nearest_match_hint(content, raw_search);
    bail!("{hunk_label}: search_string not found in {file_path}.{hint}")
}

fn try_locate_hunk_span(
    content: &str,
    file_path: &str,
    search: &str,
    replace: &str,
    start_line: Option<usize>,
    hunk_label: &str,
) -> Result<Option<(usize, usize, String)>> {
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

    match matches.as_slice() {
        [] => {}
        &[start] => {
            return Ok(Some((
                start,
                start + effective_search.len(),
                effective_replace.into_owned(),
            )));
        }
        many => {
            let match_lines = byte_offsets_to_lines(content, many);
            if let Some(chosen_idx) = disambiguate_by_start_line(&match_lines, start_line) {
                let start = many[chosen_idx];
                return Ok(Some((
                    start,
                    start + effective_search.len(),
                    effective_replace.into_owned(),
                )));
            }
            bail!(
                "{hunk_label}: search_string matched {} times in {file_path} (at lines {}). Include 1-2 surrounding lines to make it unique, or pass `start_line`.",
                many.len(),
                format_line_list(&match_lines)
            );
        }
    }

    // Tier 3: whitespace-insensitive line matching under `canonical_line`.
    match find_canonical_match(content, search, start_line) {
        CanonicalSearchOutcome::Unique(start, end) => {
            let matched_text = &content[start..end];
            let target_crlf = matched_text.contains("\r\n");
            let reindented = adjust_replacement_indent(matched_text, search, replace);
            return Ok(Some((start, end, normalize_eol(&reindented, target_crlf))));
        }
        CanonicalSearchOutcome::Ambiguous(cand_lines) => {
            bail!(
                "{hunk_label}: search_string matched {} times (under whitespace normalization) in {file_path} (at lines {}). Include more surrounding context or pass `start_line`.",
                cand_lines.len(),
                format_line_list(&cand_lines)
            );
        }
        CanonicalSearchOutcome::NotFound => {}
    }

    // Tier 4: non-blank canonical line sequence matching (tolerates added/omitted
    // blank lines inside multi-line hunks while preserving strict token matching).
    match find_nonblank_canonical_match(content, search, start_line) {
        CanonicalSearchOutcome::Unique(start, end) => {
            let matched_text = &content[start..end];
            let target_crlf = matched_text.contains("\r\n");
            let reindented = adjust_replacement_indent(matched_text, search, replace);
            return Ok(Some((start, end, normalize_eol(&reindented, target_crlf))));
        }
        CanonicalSearchOutcome::Ambiguous(cand_lines) => {
            bail!(
                "{hunk_label}: search_string matched {} times (ignoring blank-line differences) in {file_path} (at lines {}). Include more surrounding context or pass `start_line`.",
                cand_lines.len(),
                format_line_list(&cand_lines)
            );
        }
        CanonicalSearchOutcome::NotFound => {}
    }

    Ok(None)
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
fn find_canonical_match(
    content: &str,
    search: &str,
    start_line: Option<usize>,
) -> CanonicalSearchOutcome {
    let mut search_lines: Vec<String> = search.lines().map(canonical_line).collect();
    while search_lines.first().is_some_and(|l| l.is_empty()) {
        search_lines.remove(0);
    }
    while search_lines.last().is_some_and(|l| l.is_empty()) {
        search_lines.pop();
    }
    let window = search_lines.len();
    if window == 0 {
        return CanonicalSearchOutcome::NotFound;
    }

    let mut content_lines: Vec<(usize, usize, String)> = Vec::new();
    let mut offset = 0usize;
    for line in content.split_inclusive('\n') {
        let text = line.trim_end_matches(['\n', '\r']);
        content_lines.push((offset, text.len(), canonical_line(text)));
        offset += line.len();
    }

    if content_lines.len() < window {
        return CanonicalSearchOutcome::NotFound;
    }

    let mut candidates: Vec<usize> = Vec::new();
    for i in 0..=(content_lines.len() - window) {
        let all_match = (0..window).all(|j| content_lines[i + j].2 == search_lines[j]);
        if all_match {
            candidates.push(i);
        }
    }

    let chosen_line = match candidates.as_slice() {
        [] => return CanonicalSearchOutcome::NotFound,
        &[single] => single,
        many => {
            let one_based: Vec<usize> = many.iter().map(|&i| i + 1).collect();
            if let Some(chosen_idx) = disambiguate_by_start_line(&one_based, start_line) {
                many[chosen_idx]
            } else {
                return CanonicalSearchOutcome::Ambiguous(one_based);
            }
        }
    };

    let start_byte = content_lines[chosen_line].0;
    let end_line_idx = chosen_line + window - 1;
    let end_byte = content_lines[end_line_idx].0 + content_lines[end_line_idx].1;

    CanonicalSearchOutcome::Unique(start_byte, end_byte)
}

/// Fallback matcher that compares only non-empty canonical lines in sequence,
/// tolerating added or omitted blank lines inside multi-line hunks.
fn find_nonblank_canonical_match(
    content: &str,
    search: &str,
    start_line: Option<usize>,
) -> CanonicalSearchOutcome {
    let search_nonblank: Vec<String> = search
        .lines()
        .map(canonical_line)
        .filter(|l| !l.is_empty())
        .collect();
    let window = search_nonblank.len();
    if window < 2 {
        return CanonicalSearchOutcome::NotFound;
    }

    let mut nonblank_content: Vec<(usize, usize, usize, String)> = Vec::new();
    let mut offset = 0usize;
    for (line_idx, line) in content.split_inclusive('\n').enumerate() {
        let text = line.trim_end_matches(['\n', '\r']);
        let canon = canonical_line(text);
        if !canon.is_empty() {
            nonblank_content.push((offset, text.len(), line_idx, canon));
        }
        offset += line.len();
    }

    if nonblank_content.len() < window {
        return CanonicalSearchOutcome::NotFound;
    }

    let mut candidates: Vec<usize> = Vec::new();
    for i in 0..=(nonblank_content.len() - window) {
        let all_match = (0..window).all(|j| nonblank_content[i + j].3 == search_nonblank[j]);
        if all_match {
            candidates.push(i);
        }
    }

    let chosen = match candidates.as_slice() {
        [] => return CanonicalSearchOutcome::NotFound,
        &[single] => single,
        many => {
            let one_based: Vec<usize> = many.iter().map(|&i| nonblank_content[i].2 + 1).collect();
            if let Some(chosen_idx) = disambiguate_by_start_line(&one_based, start_line) {
                many[chosen_idx]
            } else {
                return CanonicalSearchOutcome::Ambiguous(one_based);
            }
        }
    };

    let start_byte = nonblank_content[chosen].0;
    let end_entry = &nonblank_content[chosen + window - 1];
    let end_byte = end_entry.0 + end_entry.1;
    CanonicalSearchOutcome::Unique(start_byte, end_byte)
}

/// Produces an actionable hint for the error message by locating the closest
/// line-based match and centering the snippet around the mismatched (`!=`)
/// lines rather than blindly truncating after line 8.
fn nearest_match_hint(content: &str, search: &str) -> String {
    let cleaned_search = strip_numbered_block(search)
        .map(|(s, _)| s)
        .unwrap_or_else(|| search.to_string());
    let mut search_lines: Vec<String> = cleaned_search.lines().map(canonical_line).collect();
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
    if raw_lines.is_empty() {
        return String::new();
    }

    let canon_lines: Vec<String> = raw_lines.iter().map(|l| canonical_line(l)).collect();
    let eff_window = window.min(raw_lines.len());

    let mut best_score = 0usize;
    let mut best_start = 0usize;
    for i in 0..=(raw_lines.len() - eff_window) {
        let score = (0..eff_window)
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

    const MAX_HINT_LINES: usize = 12;
    let (slice_start, slice_end) = if eff_window <= MAX_HINT_LINES {
        (0, eff_window)
    } else {
        let first_mismatch = (0..eff_window)
            .find(|&j| canon_lines[best_start + j] != search_lines[j])
            .unwrap_or(0);
        let start = first_mismatch
            .saturating_sub(2)
            .min(eff_window - MAX_HINT_LINES);
        (start, (start + MAX_HINT_LINES).min(eff_window))
    };

    let mut out = String::new();
    out.push_str(&format!(
        "\n  Closest region near line {} ({} of {} line(s) matched under whitespace normalization).\n",
        best_start + 1,
        best_score,
        window
    ));
    out.push_str("  File lines (copy the exact text, including indentation, and retry):\n");
    if slice_start > 0 {
        out.push_str(&format!(
            "      ... ({slice_start} matching line(s) above)\n"
        ));
    }
    for (j, expected) in search_lines
        .iter()
        .enumerate()
        .take(slice_end)
        .skip(slice_start)
    {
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
    if slice_end < eff_window {
        out.push_str(&format!(
            "      ... ({} more line(s) in window)\n",
            eff_window - slice_end
        ));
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
    let mut errors: Vec<String> = Vec::new();
    for (idx, hunk) in edits.iter().enumerate() {
        match locate_hunk_span(content, file_path, hunk, &label_for(idx)) {
            Ok((start, end, replacement)) => {
                for &(prev_idx, prev_start, prev_end, _) in &resolved {
                    if start < prev_end && prev_start < end {
                        errors.push(format!(
                            "{} and {} overlap in {file_path}. Edits must be disjoint.",
                            label_for(prev_idx),
                            label_for(idx)
                        ));
                    }
                }
                resolved.push((idx, start, end, replacement));
            }
            Err(e) => errors.push(e.to_string()),
        }
    }

    if !errors.is_empty() {
        let mut msg = errors.join("\n\n");
        if total > 1 && !resolved.is_empty() && errors.len() < total {
            msg.push_str(&format!(
                "\n\n(Note: {}/{total} hunk(s) matched cleanly, but no changes were written because edits are atomic. Fix the failing hunk(s) and retry.)",
                total - errors.len()
            ));
        }
        bail!("{msg}");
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

#[cfg(test)]
mod tests {
    use super::*;

    fn hunk(search: &str, replace: &str) -> EditHunk {
        EditHunk {
            search_string: search.into(),
            replace_string: replace.into(),
            start_line: None,
        }
    }

    #[test]
    fn exact_match_still_works() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let result =
            apply_hunks_to_str(content, "test.rs", &[hunk("let x = 1;", "let x = 2;")]).unwrap();
        assert_eq!(result, "fn foo() {\n    let x = 2;\n}\n");
    }

    #[test]
    fn trailing_whitespace_fallback_matches() {
        let content = "fn foo() {\n    let x = 1;   \n}\n";
        let result = apply_hunks_to_str(
            content,
            "test.rs",
            &[hunk(
                "fn foo() {\n    let x = 1;\n}",
                "fn bar() {\n    let y = 2;\n}",
            )],
        )
        .unwrap();
        assert_eq!(result, "fn bar() {\n    let y = 2;\n}\n");
    }

    #[test]
    fn extra_trailing_whitespace_in_search_is_ignored() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let result = apply_hunks_to_str(
            content,
            "test.rs",
            &[hunk(
                "fn foo() {\n    let x = 1;   \n}",
                "fn bar() {\n    let y = 2;\n}",
            )],
        )
        .unwrap();
        assert_eq!(result, "fn bar() {\n    let y = 2;\n}\n");
    }

    #[test]
    fn ambiguous_whitespace_match_fails() {
        let content = "let a = 1;\nlet b = 2;\nlet a = 1;\nlet b = 2;\n";
        let result = apply_hunks_to_str(
            content,
            "test.rs",
            &[hunk("let a = 1;\nlet b = 2;", "let c = 3;\nlet d = 4;")],
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("at lines 1, 3"),
            "should report match lines: {err}"
        );
    }

    #[test]
    fn single_line_exact_substring_match() {
        let content = "let x = 1;   \n";
        let result =
            apply_hunks_to_str(content, "test.rs", &[hunk("let x = 1;", "let x = 2;")]).unwrap();
        assert_eq!(result, "let x = 2;   \n");
    }

    #[test]
    fn single_line_internal_whitespace_matches_via_canonical() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let result = apply_hunks_to_str(
            content,
            "test.rs",
            &[hunk("let x   =   1;", "    let x = 2;")],
        )
        .unwrap();
        assert_eq!(result, "fn foo() {\n    let x = 2;\n}\n");
    }

    #[test]
    fn indentation_drift_multiline_matches() {
        let content = "fn foo() {\n    let x = 1;\n    let y = 2;\n}\n";
        let result = apply_hunks_to_str(
            content,
            "test.rs",
            &[hunk(
                "fn foo() {\n  let x = 1;\n  let y = 2;\n}",
                "fn bar() {\n    let x = 9;\n    let y = 9;\n}",
            )],
        )
        .unwrap();
        assert_eq!(result, "fn bar() {\n    let x = 9;\n    let y = 9;\n}\n");
    }

    #[test]
    fn outer_blank_lines_in_search_are_ignored() {
        let content = "fn foo() {\n    let x = 1;\n}\n";
        let result = apply_hunks_to_str(
            content,
            "test.rs",
            &[hunk(
                "\nfn foo() {\n    let x = 1;\n}",
                "fn bar() {\n    let y = 2;\n}",
            )],
        )
        .unwrap();
        assert_eq!(result, "fn bar() {\n    let y = 2;\n}\n");
    }

    #[test]
    fn ambiguous_single_line_fails() {
        let content = "let a = 1;\nlet a = 1;\n";
        let result = apply_hunks_to_str(content, "test.rs", &[hunk("let a = 1;", "let a = 2;")]);
        assert!(result.is_err());
    }

    #[test]
    fn canonical_match_preserves_file_line_ending() {
        let content = "fn foo() {\r\n    let x = 1;\r\n}\r\n";
        let result = apply_hunks_to_str(
            content,
            "crlf.rs",
            &[hunk(
                "fn foo() {\n  let x = 1;\n}",
                "fn bar() {\n    let y = 2;\n}",
            )],
        )
        .unwrap();
        assert_eq!(result, "fn bar() {\r\n    let y = 2;\r\n}\r\n");
    }

    #[test]
    fn hint_shows_numbered_region_with_markers() {
        let content = "fn foo() {\n    let x = 1;\n    let z = 0;\n}\n";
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

    #[test]
    fn hint_centers_on_late_mismatch_in_long_hunk() {
        let mut file_lines: Vec<String> =
            (1..=30).map(|i| format!("    let v_{i} = {i};")).collect();
        let mut search_lines = file_lines.clone();
        search_lines[24] = "    let v_25 = 999;".into(); // mismatch on line 25
        file_lines.push("}".into());
        let content = file_lines.join("\n");
        let search = search_lines.join("\n");

        let hint = nearest_match_hint(&content, &search);
        assert!(
            hint.contains("25 !=     let v_25 = 25;"),
            "hint should center on line 25 mismatch instead of truncating at line 8: {hint}"
        );
        assert!(hint.contains("matching line(s) above"), "{hint}");
    }

    #[test]
    fn start_line_disambiguates_duplicate_blocks_safely() {
        let content = "fn a() {\n    let x = 1;\n}\n\nfn b() {\n    let x = 1;\n}\n";
        let h = EditHunk {
            search_string: "let x = 1;".into(),
            replace_string: "let x = 99;".into(),
            start_line: Some(6),
        };
        let out = apply_hunks_to_str(content, "dup.rs", &[h]).unwrap();
        assert_eq!(
            out,
            "fn a() {\n    let x = 1;\n}\n\nfn b() {\n    let x = 99;\n}\n"
        );

        // Two adjacent identical lines with a drifted hint (line 20) remain ambiguous.
        let adj = "let a = 1;\nlet a = 1;\n";
        let bad = EditHunk {
            search_string: "let a = 1;".into(),
            replace_string: "let a = 2;".into(),
            start_line: Some(3),
        };
        assert!(apply_hunks_to_str(adj, "adj.rs", &[bad]).is_err());
    }

    #[test]
    fn canonical_match_auto_adjusts_shared_indentation_drift() {
        let content =
            "fn outer() {\n    if cond {\n        let a = 1;\n        let b = 2;\n    }\n}\n";
        // Model wrote both search and replace at 0 base indent instead of 4-space base indent.
        let h = hunk(
            "if cond {\n    let a = 1;\n    let b = 2;\n}",
            "if cond {\n    let a = 10;\n    let b = 20;\n}",
        );
        let out = apply_hunks_to_str(content, "indent.rs", &[h]).unwrap();
        assert_eq!(
            out,
            "fn outer() {\n    if cond {\n        let a = 10;\n        let b = 20;\n    }\n}\n"
        );
    }

    #[test]
    fn nonblank_sequence_fallback_handles_blank_line_drift() {
        let content = "fn one() {\n    a();\n\n    b();\n}\n";
        // Search omitted the internal blank line between `a();` and `b();`.
        let h = hunk(
            "fn one() {\n    a();\n    b();\n}",
            "fn one() {\n    a();\n    c();\n}",
        );
        let out = apply_hunks_to_str(content, "blank.rs", &[h]).unwrap();
        assert_eq!(out, "fn one() {\n    a();\n    c();\n}\n");
    }

    #[test]
    fn strips_copied_read_file_line_prefixes() {
        let content = "fn demo() {\n    let x = 1;\n    let y = 2;\n}\n";
        let h = hunk(
            "   2:     let x = 1;\n   3:     let y = 2;",
            "   2:     let x = 10;\n   3:     let y = 20;",
        );
        let out = apply_hunks_to_str(content, "prefixed.rs", &[h]).unwrap();
        assert_eq!(out, "fn demo() {\n    let x = 10;\n    let y = 20;\n}\n");
    }

    #[test]
    fn multi_hunk_validation_reports_all_failing_hunks_at_once() {
        let content = "let a = 1;\nlet b = 2;\nlet c = 3;\n";
        let edits = vec![
            hunk("let nope_1 = 0;", "let a = 10;"),
            hunk("let b = 2;", "let b = 20;"),
            hunk("let nope_3 = 0;", "let c = 30;"),
        ];
        let err = apply_hunks_to_str(content, "multi.rs", &edits)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Hunk 1/3:"), "missing hunk 1 error: {err}");
        assert!(err.contains("Hunk 3/3:"), "missing hunk 3 error: {err}");
        assert!(err.contains("1/3 hunk(s) matched cleanly"), "{err}");
    }
}
