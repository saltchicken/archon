use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::borrow::Cow;
use std::fmt::Write as _;

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct EditHunk {
    /// The exact, unique block of text to search for (or the opening anchor lines when `end_search_string` is set).
    pub search_string: String,
    /// Optional closing anchor text for range replacements: matches from the start of `search_string` through the end of the unique `end_search_string` after it, replacing the entire span with `replace_string`. Cannot be combined with `replace_all: true`.
    #[serde(default)]
    pub end_search_string: Option<String>,
    /// The replacement text to substitute in place of the matched span.
    pub replace_string: String,
    /// Optional 1-based starting line hint to disambiguate when `search_string`
    /// appears multiple times in the file.
    #[serde(default)]
    pub start_line: Option<usize>,
    /// When `true`, replaces every occurrence of `search_string` in the file instead of requiring a unique match. Cannot be combined with `end_search_string` or `start_line`.
    #[serde(default)]
    pub replace_all: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedEditSpan {
    pub hunk_idx: usize,
    pub old_start_line: usize,
    pub old_end_line: usize,
    pub new_start_line: usize,
    pub new_end_line: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyEditsResult {
    pub updated: String,
    pub spans: Vec<AppliedEditSpan>,
    pub hunk_count: usize,
    pub total_lines: usize,
}

fn format_line_range(start: usize, end: usize) -> String {
    if start == end {
        format!("L{start}")
    } else {
        format!("L{start}..{end}")
    }
}

fn format_span_change(span: &AppliedEditSpan) -> String {
    let old_range = format_line_range(span.old_start_line, span.old_end_line);
    match span.new_end_line {
        Some(new_end) => {
            let new_range = format_line_range(span.new_start_line, new_end);
            format!("{old_range} -> {new_range}")
        }
        None => format!("{old_range} -> deleted"),
    }
}

impl ApplyEditsResult {
    /// Formats a compact confirmation string including updated line ranges and
    /// total line count so subsequent edits stay synchronized without re-reading.
    pub fn format_summary(&self, path: &str) -> String {
        let mut hunk_parts = Vec::with_capacity(self.hunk_count);
        for hunk_idx in 0..self.hunk_count {
            let hunk_spans: Vec<&AppliedEditSpan> = self
                .spans
                .iter()
                .filter(|s| s.hunk_idx == hunk_idx)
                .collect();
            let desc = match hunk_spans.as_slice() {
                [single] => format_span_change(single),
                many => {
                    let lines: Vec<usize> = many.iter().map(|s| s.new_start_line).collect();
                    format!(
                        "{} replacements at lines {}",
                        many.len(),
                        format_line_list(&lines)
                    )
                }
            };
            if self.hunk_count == 1 {
                hunk_parts.push(desc);
            } else {
                hunk_parts.push(format!("hunk {}: {desc}", hunk_idx + 1));
            }
        }
        let detail = hunk_parts.join("; ");
        if self.hunk_count == 1 {
            format!(
                "Successfully edited {path} ({detail}; {} lines total)",
                self.total_lines
            )
        } else {
            format!(
                "Successfully applied {} edits to {path} ({detail}; {} lines total)",
                self.hunk_count, self.total_lines
            )
        }
    }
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
    let digit_len = trimmed_start.bytes().take_while(u8::is_ascii_digit).count();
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

struct AnchorMatch {
    start: usize,
    end: usize,
    used_canonical: bool,
    effective_search: String,
    stripped_prefix: bool,
}

fn try_locate_anchor_span(
    slice: &str,
    file_path: &str,
    search: &str,
    start_line: Option<usize>,
    hunk_label: &str,
    field_name: &str,
    line_offset: usize,
) -> Result<Option<(usize, usize, bool)>> {
    let mut matches: Vec<usize> = slice.match_indices(search).map(|(i, _)| i).collect();
    let mut effective_len = search.len();

    if matches.is_empty() && search.contains('\n') {
        let target_crlf = slice.contains("\r\n");
        let alt_search = normalize_eol(search, target_crlf);
        let alt_matches: Vec<usize> = slice.match_indices(&alt_search).map(|(i, _)| i).collect();
        if !alt_matches.is_empty() {
            matches = alt_matches;
            effective_len = alt_search.len();
        }
    }

    match matches.as_slice() {
        [] => {}
        &[start] => {
            return Ok(Some((start, start + effective_len, false)));
        }
        many => {
            let match_lines: Vec<usize> = byte_offsets_to_lines(slice, many)
                .into_iter()
                .map(|l| l + line_offset)
                .collect();
            if let Some(chosen_idx) = disambiguate_by_start_line(&match_lines, start_line) {
                let start = many[chosen_idx];
                return Ok(Some((start, start + effective_len, false)));
            }
            let disambig_hint = if field_name == "search_string" {
                "Include 1-2 surrounding lines to make it unique, or pass `start_line`."
            } else {
                "Include 1-2 surrounding lines in `end_search_string` to make the closing anchor unique."
            };
            bail!(
                "{hunk_label}: {field_name} matched {} times in {file_path} (at lines {}). {disambig_hint}",
                many.len(),
                format_line_list(&match_lines)
            );
        }
    }

    // Tier 3: whitespace-insensitive line matching under `canonical_line`.
    let local_start_line = start_line.and_then(|l| l.checked_sub(line_offset));
    match find_canonical_match(slice, search, local_start_line) {
        CanonicalSearchOutcome::Unique(start, end) => {
            return Ok(Some((start, end, true)));
        }
        CanonicalSearchOutcome::Ambiguous(cand_lines) => {
            let adjusted: Vec<usize> = cand_lines.into_iter().map(|l| l + line_offset).collect();
            bail!(
                "{hunk_label}: {field_name} matched {} times (under whitespace normalization) in {file_path} (at lines {}). Include more surrounding context.",
                adjusted.len(),
                format_line_list(&adjusted)
            );
        }
        CanonicalSearchOutcome::NotFound => {}
    }

    // Tier 4: non-blank canonical line sequence matching (tolerates added/omitted
    // blank lines inside multi-line hunks while preserving strict token matching).
    match find_nonblank_canonical_match(slice, search, local_start_line) {
        CanonicalSearchOutcome::Unique(start, end) => {
            return Ok(Some((start, end, true)));
        }
        CanonicalSearchOutcome::Ambiguous(cand_lines) => {
            let adjusted: Vec<usize> = cand_lines.into_iter().map(|l| l + line_offset).collect();
            bail!(
                "{hunk_label}: {field_name} matched {} times (ignoring blank-line differences) in {file_path} (at lines {}). Include more surrounding context.",
                adjusted.len(),
                format_line_list(&adjusted)
            );
        }
        CanonicalSearchOutcome::NotFound => {}
    }

    Ok(None)
}

fn locate_anchor(
    slice: &str,
    file_path: &str,
    raw_search: &str,
    start_line: Option<usize>,
    hunk_label: &str,
    field_name: &str,
    line_offset: usize,
) -> Result<AnchorMatch> {
    if raw_search.is_empty() {
        bail!("{hunk_label}: {field_name} cannot be empty");
    }

    if let Some((start, end, used_canonical)) = try_locate_anchor_span(
        slice,
        file_path,
        raw_search,
        start_line,
        hunk_label,
        field_name,
        line_offset,
    )? {
        return Ok(AnchorMatch {
            start,
            end,
            used_canonical,
            effective_search: raw_search.to_string(),
            stripped_prefix: false,
        });
    }

    if let Some((stripped_search, inferred_line)) = strip_numbered_block(raw_search)
        && !stripped_search.is_empty()
    {
        let effective_line = start_line.or(Some(inferred_line));
        if let Some((start, end, used_canonical)) = try_locate_anchor_span(
            slice,
            file_path,
            &stripped_search,
            effective_line,
            hunk_label,
            field_name,
            line_offset,
        )? {
            return Ok(AnchorMatch {
                start,
                end,
                used_canonical,
                effective_search: stripped_search,
                stripped_prefix: true,
            });
        }
    }

    let hint = nearest_match_hint_with_offset(slice, raw_search, line_offset);
    bail!("{hunk_label}: {field_name} not found in {file_path}.{hint}")
}

fn locate_replace_all_spans(
    content: &str,
    file_path: &str,
    hunk: &EditHunk,
    hunk_label: &str,
) -> Result<Vec<(usize, usize, String)>> {
    let raw_search = hunk.search_string.as_str();
    let raw_replace = hunk.replace_string.as_str();
    if raw_search.is_empty() {
        bail!("{hunk_label}: search_string cannot be empty");
    }

    let find_all = |search: &str, replace: &str| -> Vec<(usize, usize, String)> {
        let exact: Vec<usize> = content.match_indices(search).map(|(i, _)| i).collect();
        if !exact.is_empty() {
            return exact
                .into_iter()
                .map(|start| (start, start + search.len(), replace.to_string()))
                .collect();
        }
        if search.contains('\n') {
            let target_crlf = content.contains("\r\n");
            let alt_search = normalize_eol(search, target_crlf);
            let alt_matches: Vec<usize> =
                content.match_indices(&alt_search).map(|(i, _)| i).collect();
            if !alt_matches.is_empty() {
                let alt_replace = normalize_eol(replace, target_crlf);
                return alt_matches
                    .into_iter()
                    .map(|start| (start, start + alt_search.len(), alt_replace.clone()))
                    .collect();
            }
        }
        Vec::new()
    };

    let found = find_all(raw_search, raw_replace);
    if !found.is_empty() {
        return Ok(found);
    }

    if let Some((stripped_search, _)) = strip_numbered_block(raw_search)
        && !stripped_search.is_empty()
    {
        let stripped_replace =
            strip_numbered_block(raw_replace).map_or_else(|| raw_replace.to_string(), |(r, _)| r);
        let found = find_all(&stripped_search, &stripped_replace);
        if !found.is_empty() {
            return Ok(found);
        }
    }

    let hint = nearest_match_hint(content, raw_search);
    bail!("{hunk_label}: search_string not found in {file_path}.{hint}")
}

fn locate_hunk_spans(
    content: &str,
    file_path: &str,
    hunk: &EditHunk,
    hunk_label: &str,
) -> Result<Vec<(usize, usize, String)>> {
    if hunk.replace_all {
        if hunk.end_search_string.is_some() {
            bail!("{hunk_label}: replace_all cannot be combined with end_search_string");
        }
        if hunk.start_line.is_some() {
            bail!("{hunk_label}: replace_all cannot be combined with start_line");
        }
        return locate_replace_all_spans(content, file_path, hunk, hunk_label);
    }

    if let Some(raw_end) = hunk.end_search_string.as_deref() {
        let start_anchor = locate_anchor(
            content,
            file_path,
            &hunk.search_string,
            hunk.start_line,
            hunk_label,
            "search_string",
            0,
        )?;
        let tail = &content[start_anchor.end..];
        let tail_line_offset = content[..start_anchor.end]
            .bytes()
            .filter(|&b| b == b'\n')
            .count();
        let end_anchor = locate_anchor(
            tail,
            file_path,
            raw_end,
            None,
            hunk_label,
            "end_search_string",
            tail_line_offset,
        )?;

        let full_start = start_anchor.start;
        let full_end = start_anchor.end + end_anchor.end;
        let matched_text = &content[full_start..full_end];
        let target_crlf = matched_text.contains("\r\n");

        let eff_replace = if start_anchor.stripped_prefix {
            strip_numbered_block(&hunk.replace_string)
                .map_or_else(|| hunk.replace_string.clone(), |(r, _)| r)
        } else {
            hunk.replace_string.clone()
        };

        let final_replace = if start_anchor.used_canonical {
            let reindented = adjust_replacement_indent(
                matched_text,
                &start_anchor.effective_search,
                &eff_replace,
            );
            normalize_eol(&reindented, target_crlf)
        } else if target_crlf && eff_replace.contains('\n') {
            normalize_eol(&eff_replace, true)
        } else {
            eff_replace
        };

        return Ok(vec![(full_start, full_end, final_replace)]);
    }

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
        return Ok(vec![res]);
    }

    if let Some((stripped_search, inferred_line)) = strip_numbered_block(raw_search)
        && !stripped_search.is_empty()
    {
        let stripped_replace =
            strip_numbered_block(raw_replace).map_or_else(|| raw_replace.to_string(), |(r, _)| r);
        let effective_line = hunk.start_line.or(Some(inferred_line));
        if let Some(res) = try_locate_hunk_span(
            content,
            file_path,
            &stripped_search,
            &stripped_replace,
            effective_line,
            hunk_label,
        )? {
            return Ok(vec![res]);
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
    while search_lines.first().is_some_and(String::is_empty) {
        search_lines.remove(0);
    }
    while search_lines.last().is_some_and(String::is_empty) {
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
    nearest_match_hint_with_offset(content, search, 0)
}

fn nearest_match_hint_with_offset(content: &str, search: &str, line_offset: usize) -> String {
    let cleaned_search =
        strip_numbered_block(search).map_or_else(|| search.to_string(), |(s, _)| s);
    let mut search_lines: Vec<String> = cleaned_search.lines().map(canonical_line).collect();
    while search_lines.first().is_some_and(String::is_empty) {
        search_lines.remove(0);
    }
    while search_lines.last().is_some_and(String::is_empty) {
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
    let _ = write!(
        out,
        "\n  Closest region near line {} ({} of {} line(s) matched under whitespace normalization).\n",
        best_start + 1 + line_offset,
        best_score,
        window
    );
    out.push_str("  File lines (copy the exact text, including indentation, and retry):\n");
    if slice_start > 0 {
        let _ = writeln!(out, "      ... ({slice_start} matching line(s) above)");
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
        let _ = writeln!(
            out,
            "    {:>4} {} {}",
            idx + 1 + line_offset,
            marker,
            raw_lines[idx]
        );
    }
    if slice_end < eff_window {
        let _ = writeln!(
            out,
            "      ... ({} more line(s) in window)",
            eff_window - slice_end
        );
    }
    out
}

fn span_end_line(start_line: usize, text: &str) -> usize {
    let without_trailing = text.strip_suffix('\n').unwrap_or(text);
    start_line + without_trailing.bytes().filter(|&b| b == b'\n').count()
}

pub fn apply_hunks_detailed(
    content: &str,
    file_path: &str,
    edits: &[EditHunk],
) -> Result<ApplyEditsResult> {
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
    let mut succeeded_hunks = 0usize;
    for (idx, hunk) in edits.iter().enumerate() {
        match locate_hunk_spans(content, file_path, hunk, &label_for(idx)) {
            Ok(hunk_spans) => {
                let mut overlap_err: Option<String> = None;
                'outer: for &(start, end, _) in &hunk_spans {
                    for &(prev_idx, prev_start, prev_end, _) in &resolved {
                        if start < prev_end && prev_start < end {
                            overlap_err = Some(format!(
                                "{} and {} overlap in {file_path}. Edits must be disjoint.",
                                label_for(prev_idx),
                                label_for(idx)
                            ));
                            break 'outer;
                        }
                    }
                }
                if let Some(err) = overlap_err {
                    errors.push(err);
                } else {
                    succeeded_hunks += 1;
                    for (start, end, replacement) in hunk_spans {
                        resolved.push((idx, start, end, replacement));
                    }
                }
            }
            Err(e) => errors.push(e.to_string()),
        }
    }

    if !errors.is_empty() {
        let mut msg = errors.join("\n\n");
        if total > 1 && succeeded_hunks > 0 && succeeded_hunks < total {
            let _ = write!(
                msg,
                "\n\n(Note: {succeeded_hunks}/{total} hunk(s) matched cleanly, but no changes were written because edits are atomic. Fix the failing hunk(s) and retry.)"
            );
        }
        bail!("{msg}");
    }

    resolved.sort_by_key(|&(_, start, _, _)| start);

    let mut out = String::with_capacity(content.len());
    let mut cursor = 0usize;
    let mut old_line = 1usize;
    let mut new_line = 1usize;
    let mut spans = Vec::with_capacity(resolved.len());

    for (hunk_idx, start, end, replacement) in resolved {
        let unchanged = &content[cursor..start];
        let unchanged_newlines = unchanged.bytes().filter(|&b| b == b'\n').count();
        old_line += unchanged_newlines;
        new_line += unchanged_newlines;

        out.push_str(unchanged);

        let old_text = &content[start..end];
        let old_start_line = old_line;
        let old_end_line = span_end_line(old_start_line, old_text);

        let new_start_line = new_line;
        let new_end_line = if replacement.is_empty() && old_text.ends_with('\n') {
            None
        } else {
            Some(span_end_line(new_start_line, &replacement))
        };

        out.push_str(&replacement);
        old_line += old_text.bytes().filter(|&b| b == b'\n').count();
        new_line += replacement.bytes().filter(|&b| b == b'\n').count();
        cursor = end;

        spans.push(AppliedEditSpan {
            hunk_idx,
            old_start_line,
            old_end_line,
            new_start_line,
            new_end_line,
        });
    }
    out.push_str(&content[cursor..]);

    let total_lines = if out.is_empty() {
        0
    } else {
        out.lines().count()
    };
    Ok(ApplyEditsResult {
        updated: out,
        spans,
        hunk_count: total,
        total_lines,
    })
}

pub fn apply_hunks_to_str(content: &str, file_path: &str, edits: &[EditHunk]) -> Result<String> {
    apply_hunks_detailed(content, file_path, edits).map(|res| res.updated)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn hunk(search: &str, replace: &str) -> EditHunk {
        EditHunk {
            search_string: search.into(),
            end_search_string: None,
            replace_string: replace.into(),
            start_line: None,
            replace_all: false,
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
            ..Default::default()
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
            ..Default::default()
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

    /*
    #[test]
    fn end_search_string_replaces_anchor_span_and_reports_lines() {
        let content = concat!(
            "fn header() {}\n\n",
            "fn big_fn() {\n",
            "    let a = 1;\n",
            "    let b = 2;\n",
            "    let c = 3;\n",
            "    println!(\"{}\", a + b + c);\n",
            "} // end big_fn\n\n",
            "fn footer() {}\n",
        );
        let h = EditHunk {
            search_string: "fn big_fn() {".into(),
            end_search_string: Some("} // end big_fn".into()),
            replace_string: "fn big_fn() {\n    println!(\"6\");\n}".into(),
            ..Default::default()
        };
        let res = apply_hunks_detailed(content, "span.rs", &[h]).unwrap();
        assert_eq!(
            res.updated,
            "fn header() {}\n\nfn big_fn() {\n    println!(\"6\");\n}\n\nfn footer() {}\n"
        );
        assert_eq!(
            res.format_summary("span.rs"),
            "Successfully edited span.rs (L3..8 -> L3..5; 7 lines total)"
        );
    }

    #[test]
    fn end_search_string_rejects_ambiguous_closing_anchor_with_file_lines() {
        let content = concat!(
            "fn first() {\n",
            "    body();\n",
            "}\n",
            "fn second() {\n",
            "    body();\n",
            "}\n",
        );
        let h = EditHunk {
            search_string: "fn first() {".into(),
            end_search_string: Some("}".into()),
            replace_string: "fn first() {}".into(),
            ..Default::default()
        };
        let err = apply_hunks_detailed(content, "ambig.rs", &[h])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("end_search_string matched 2 times") && err.contains("at lines 3, 6"),
            "{err}"
        );
    }

    #[test]
    fn replace_all_replaces_every_occurrence_and_validates_conflicts() {
        let content =
            "let old_name = 1;\nlet x = old_name + old_name;\nprintln!(\"{old_name}\");\n";
        let h = EditHunk {
            search_string: "old_name".into(),
            replace_string: "new_name".into(),
            replace_all: true,
            ..Default::default()
        };
        let res = apply_hunks_detailed(content, "rename.rs", &[h]).unwrap();
        assert_eq!(
            res.updated,
            "let new_name = 1;\nlet x = new_name + new_name;\nprintln!(\"{new_name}\");\n"
        );
        assert_eq!(
            res.format_summary("rename.rs"),
            "Successfully edited rename.rs (4 replacements at lines 1, 2, 2, 3; 3 lines total)"
        );

        let conflict_end = EditHunk {
            search_string: "old_name".into(),
            end_search_string: Some(";".into()),
            replace_string: "new_name".into(),
            replace_all: true,
            ..Default::default()
        };
        assert!(
            apply_hunks_detailed(content, "rename.rs", &[conflict_end])
                .unwrap_err()
                .to_string()
                .contains("cannot be combined with end_search_string")
        );

        let conflict_line = EditHunk {
            search_string: "old_name".into(),
            replace_string: "new_name".into(),
            start_line: Some(1),
            replace_all: true,
            ..Default::default()
        };
        assert!(
            apply_hunks_detailed(content, "rename.rs", &[conflict_line])
                .unwrap_err()
                .to_string()
                .contains("cannot be combined with start_line")
        );
    }

    #[test]
    fn detailed_summary_tracks_shifted_line_numbers_and_deletions_across_hunks() {
        let content = "line1\nline2\nline3\nline4\n";
        let edits = vec![
            hunk("line2", "line2a\nline2b\nline2c"),
            hunk("line4", "LINE4"),
        ];
        let res = apply_hunks_detailed(content, "shift.rs", &edits).unwrap();
        assert_eq!(
            res.format_summary("shift.rs"),
            "Successfully applied 2 edits to shift.rs (hunk 1: L2 -> L2..4; hunk 2: L4 -> L6; 6 lines total)"
        );

        let del = apply_hunks_detailed(content, "del.rs", &[hunk("line2\n", "")]).unwrap();
        assert_eq!(
            del.format_summary("del.rs"),
            "Successfully edited del.rs (L2 -> deleted; 3 lines total)"
        );
    }
    */
}
