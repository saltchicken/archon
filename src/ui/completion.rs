//! Cursor-aware prompt completion engine, fuzzy matcher, and signature help.
//!
//! Pure, UI-independent state computation driven by `(lines, cursor_row, cursor_col)`
//! and read-only session context (`Config`, attachments, videos, pinned pages,
//! background tasks, workspace root).

use super::command_spec::{ArgKind, ArgSpec, COMMAND_SPECS, CommandSpec, SlashCommand};
use crate::{
    attachments::ImageAttachment,
    audio_registry::AudioAttachment,
    config::Config,
    engine::BackgroundTaskSnapshot,
    file_registry::FileAttachment,
    session::PinnedPage,
    skills::{self, SkillArgType, SkillDefinition},
    tools::{
        self, ALL_TOOL_NAMES, LOAD_TOOLS_NAME, ToolArgSpec, canonical_tool_name, tool_arg_specs,
        tool_param_hint, tool_short_summary, tool_subactions,
    },
    video_registry::VideoAttachment,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Semantic input mode derived from line 0 of the prompt buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum PromptMode {
    #[default]
    Normal,
    Command,
    ToolLocal,
    ToolContext,
    Skill,
    ShellLocal,
    ShellContext,
}

/// Visual kind badge displayed beside each completion candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CandidateKind {
    Command,
    Subcommand,
    Tool,
    ToolCtx,
    ToolAction,
    Skill,
    MultiStepSkill,
    Arg,
    Choice,
    Path,
    Dir,
    Group,
    Image,
    Video,
    Audio,
    Model,
    Job,
    PinnedPage,
}

impl CandidateKind {
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Command => "cmd",
            Self::Subcommand => "sub",
            Self::Tool => "tool",
            Self::ToolCtx => "+ctx",
            Self::ToolAction => "act",
            Self::Skill => "skill",
            Self::MultiStepSkill => "flow",
            Self::Arg => "arg",
            Self::Choice => "val",
            Self::Path => "file",
            Self::Dir => "dir",
            Self::Group => "grp",
            Self::Image => "img",
            Self::Video => "vid",
            Self::Audio => "aud",
            Self::Model => "mdl",
            Self::Job => "job",
            Self::PinnedPage => "pin",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CompletionCandidate {
    /// Display text in the left column of the completion popover.
    pub label: String,
    /// Exact replacement text inserted over `[replace_start_col..replace_end_col]`.
    pub insert_text: String,
    /// Whether accepting this candidate appends a trailing space (false for `key=`, `dir/`, etc.).
    pub append_space: bool,
    pub kind: CandidateKind,
    pub description: String,
    /// Optional right-aligned hotkey hint (e.g. `^S`, `^B`).
    pub shortcut: Option<String>,
    /// Optional detail string shown in the popover's bottom border when selected.
    pub detail: Option<String>,
    /// Character indices inside `label` that matched the fuzzy query.
    pub match_indices: Vec<usize>,
    pub score: i32,
    /// True only for safe, non-destructive 0-arg commands where pressing Enter
    /// on a highlighted candidate executes immediately.
    pub submit_on_enter: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SignatureParam {
    pub text: String,
    pub active: bool,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SignatureHelp {
    pub header: String,
    pub mode_tag: Option<String>,
    pub params: Vec<SignatureParam>,
    pub active_doc: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub(super) struct CompletionSnapshot {
    pub mode: PromptMode,
    pub title: String,
    pub replace_row: usize,
    pub replace_start_col: usize,
    pub replace_end_col: usize,
    pub candidates: Vec<CompletionCandidate>,
    pub signature: Option<SignatureHelp>,
}

/// Read-only session data passed into [`compute_completion`].
pub(super) struct CompletionContext<'a> {
    pub config: &'a Config,
    pub attachments: &'a [ImageAttachment],
    pub video_attachments: &'a [VideoAttachment],
    pub audio_attachments: &'a [AudioAttachment],
    pub file_attachments: &'a [FileAttachment],
    pub pinned_pages: &'a [PinnedPage],
    pub background_tasks: &'a [BackgroundTaskSnapshot],
    pub prompt_history: &'a [String],
    pub workspace_root: &'a Path,
}

/// Computes a small recency boost (`0..=36`) for a leading trigger (`label`,
/// e.g. `"/state"`, `":git"`, `"::git"`, `"@review"`) based on `prompt_history`.
///
/// The boost is large enough to surface recently used items on empty/tie queries
/// while staying well below exact/prefix fuzzy match scores (`300+`).
fn recency_boost(label: &str, history: &[String]) -> i32 {
    const MAX_SCAN: usize = 64;
    let want_bare_tool = label.strip_prefix("::").or_else(|| label.strip_prefix(':'));

    for (age, entry) in history.iter().rev().take(MAX_SCAN).enumerate() {
        let Some(first_tok) = entry.split_whitespace().next() else {
            continue;
        };
        let matched = if first_tok.eq_ignore_ascii_case(label) {
            true
        } else if let Some(tool_name) = want_bare_tool {
            // Treat `:git`, `::git`, and `:git:status` as recent uses of `git`.
            let entry_tool = first_tok
                .strip_prefix("::")
                .or_else(|| first_tok.strip_prefix(':'))
                .map(|r| r.split_once(':').map_or(r, |(base, _)| base));
            entry_tool.is_some_and(|t| t.eq_ignore_ascii_case(tool_name))
        } else {
            false
        };
        if matched {
            return 36 - ((age as i32) / 2).min(30);
        }
    }
    0
}

/// Fish-style inline history autosuggestion: when composing a single non-empty
/// line with the cursor at the end of the line, returns the trailing suffix of
/// the most recent matching single-line entry from `prompt_history`.
pub(super) fn history_ghost_suffix(
    lines: &[String],
    cursor_row: usize,
    cursor_col: usize,
    history: &[String],
) -> Option<String> {
    if lines.len() != 1 || cursor_row != 0 {
        return None;
    }
    let line = &lines[0];
    if line.is_empty() || cursor_col != line.chars().count() {
        return None;
    }
    for entry in history.iter().rev() {
        if entry.contains('\n') {
            continue;
        }
        if let Some(suffix) = entry.strip_prefix(line.as_str())
            && !suffix.is_empty()
        {
            return Some(suffix.to_string());
        }
    }
    None
}

/// Extracts the leading whitespace plus next word from a ghost suffix (for
/// Fish-style word-by-word acceptance via `Alt+→` / `Alt+F`).
pub(super) fn next_ghost_word(ghost: &str) -> &str {
    let mut seen_non_ws = false;
    for (idx, ch) in ghost.char_indices() {
        if ch.is_whitespace() {
            if seen_non_ws {
                return &ghost[..idx];
            }
        } else {
            seen_non_ws = true;
        }
    }
    ghost
}

/// Subsequence fuzzy matcher (case-insensitive) returning `(score, matched_char_indices)`.
///
/// An empty query matches any target with score `0` and empty indices.
pub(super) fn fuzzy_match(query: &str, target: &str) -> Option<(i32, Vec<usize>)> {
    if query.is_empty() {
        return Some((0, Vec::new()));
    }
    let q_chars: Vec<char> = query.chars().flat_map(char::to_lowercase).collect();
    let t_chars: Vec<char> = target.chars().collect();
    let t_lower: Vec<char> = t_chars
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();

    if q_chars.len() > t_lower.len() {
        return None;
    }

    // Check exact / prefix match first for optimal highlight indices.
    if t_lower.starts_with(&q_chars) {
        let indices: Vec<usize> = (0..q_chars.len()).collect();
        let exact_bonus = if t_lower.len() == q_chars.len() {
            1000
        } else {
            0
        };
        let score = 300 + exact_bonus + (q_chars.len() as i32 * 25) - (t_lower.len() as i32);
        return Some((score, indices));
    }

    // Greedy subsequence scan preferring word boundaries when looking ahead.
    let mut indices = Vec::with_capacity(q_chars.len());
    let mut score: i32 = 0;
    let mut t_idx = 0usize;
    let mut prev_match: Option<usize> = None;

    for &qc in &q_chars {
        // Look for earliest match, or a word-boundary match if the remaining query still fits.
        let mut found: Option<usize> = None;
        let mut boundary_found: Option<usize> = None;
        let mut i = t_idx;
        while i < t_lower.len() {
            if t_lower[i] == qc {
                if found.is_none() {
                    found = Some(i);
                }
                let is_boundary = i == 0
                    || matches!(
                        t_chars[i - 1],
                        '_' | '-' | '/' | ':' | '.' | ' ' | '@' | '#'
                    );
                if is_boundary {
                    boundary_found = Some(i);
                    break;
                }
            }
            i += 1;
        }

        // Prefer boundary match if picking it still allows matching the rest of `q_chars`.
        let chosen = match (found, boundary_found) {
            (Some(f), Some(b)) if b != f => {
                let remaining = &q_chars[indices.len() + 1..];
                if subsequence_exists(remaining, &t_lower[b + 1..]) {
                    b
                } else {
                    f
                }
            }
            (Some(f), _) => f,
            (None, _) => return None,
        };

        let is_boundary = chosen == 0
            || matches!(
                t_chars[chosen - 1],
                '_' | '-' | '/' | ':' | '.' | ' ' | '@' | '#'
            );
        if is_boundary {
            score += 40;
        }
        if prev_match.is_some_and(|p| p + 1 == chosen) {
            score += 25;
        } else if let Some(p) = prev_match {
            score -= (chosen - p) as i32;
        } else {
            score -= (chosen as i32) * 2;
        }

        indices.push(chosen);
        prev_match = Some(chosen);
        t_idx = chosen + 1;
    }

    score -= t_lower.len() as i32;
    Some((score, indices))
}

fn subsequence_exists(needle: &[char], haystack: &[char]) -> bool {
    let mut hi = 0usize;
    for &nc in needle {
        let mut matched = false;
        while hi < haystack.len() {
            let hc = haystack[hi];
            hi += 1;
            if hc == nc {
                matched = true;
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    true
}

fn offset_indices(indices: Vec<usize>, offset: usize) -> Vec<usize> {
    indices.into_iter().map(|i| i + offset).collect()
}

/// Converts a char index on `s` into a valid UTF-8 byte offset.
pub(super) fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

/// Extracts the whitespace-delimited token spanning `cursor_col` on `line`,
/// returning `(start_char_col, end_char_col, token_str, token_before_cursor)`.
fn token_at_cursor(line: &str, cursor_col: usize) -> (usize, usize, &str, &str) {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let len_chars = chars.len();
    let cur = cursor_col.min(len_chars);

    let mut start = cur;
    while start > 0 && !chars[start - 1].1.is_whitespace() {
        start -= 1;
    }

    let mut end = cur;
    while end < len_chars && !chars[end].1.is_whitespace() {
        end += 1;
    }

    let start_byte = if start < len_chars {
        chars[start].0
    } else {
        line.len()
    };
    let cur_byte = if cur < len_chars {
        chars[cur].0
    } else {
        line.len()
    };
    let end_byte = if end < len_chars {
        chars[end].0
    } else {
        line.len()
    };

    (
        start,
        end,
        &line[start_byte..end_byte],
        &line[start_byte..cur_byte],
    )
}

/// Detects the prompt's semantic mode from line 0.
pub(super) fn detect_prompt_mode(lines: &[String]) -> PromptMode {
    let first = lines.first().map_or("", |l| l.trim_start());
    if first.starts_with("!!") {
        return PromptMode::ShellContext;
    }
    if first.starts_with('!') {
        return PromptMode::ShellLocal;
    }
    if !first.starts_with(":::") {
        if let Some(rest) = first.strip_prefix("::") {
            if rest.is_empty()
                || rest
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            {
                return PromptMode::ToolContext;
            }
        } else if let Some(rest) = first.strip_prefix(':')
            && (rest.is_empty()
                || rest
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_'))
        {
            return PromptMode::ToolLocal;
        }
    }
    if !first.starts_with("//")
        && let Some(rest) = first.strip_prefix('/')
        && (rest.is_empty()
            || rest
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_'))
    {
        return PromptMode::Command;
    }
    if let Some(rest) = first.strip_prefix('@')
        && (rest.is_empty()
            || rest
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-')))
    {
        return PromptMode::Skill;
    }
    PromptMode::Normal
}

/// Computes the active completion snapshot (mode, candidates, replacement span,
/// and optional signature help) for the given prompt buffer and cursor position.
pub(super) fn compute_completion(
    lines: &[String],
    cursor_row: usize,
    cursor_col: usize,
    ctx: &CompletionContext<'_>,
) -> CompletionSnapshot {
    let mode = detect_prompt_mode(lines);
    let current_line = lines.get(cursor_row).map_or("", String::as_str);
    let (tok_start, tok_end, _full_tok, tok_before_cursor) =
        token_at_cursor(current_line, cursor_col);

    // Inline media mentions (`i#...` or `v#...`) work anywhere in any line/mode
    // when at least one session image or video exists.
    if let Some(media_snap) =
        try_inline_media_completion(mode, cursor_row, tok_start, tok_end, tok_before_cursor, ctx)
    {
        return media_snap;
    }

    // For multi-line prompts where cursor is below line 0, keep the signature
    // bar from line 0 (e.g. active skill or command) without triggering root popup.
    if cursor_row > 0 {
        let first_line = lines.first().map_or("", String::as_str);
        let signature = compute_line0_signature(mode, first_line, first_line.chars().count(), ctx);
        return CompletionSnapshot {
            mode,
            replace_row: cursor_row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            signature,
            ..Default::default()
        };
    }

    match mode {
        PromptMode::Normal => CompletionSnapshot {
            mode,
            replace_row: cursor_row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            ..Default::default()
        },
        PromptMode::ShellLocal | PromptMode::ShellContext => {
            let sig = shell_signature(mode);
            CompletionSnapshot {
                mode,
                replace_row: cursor_row,
                replace_start_col: tok_start,
                replace_end_col: tok_end,
                signature: Some(sig),
                ..Default::default()
            }
        }
        PromptMode::Command => compute_command_completion(
            current_line,
            cursor_col,
            tok_start,
            tok_end,
            tok_before_cursor,
            ctx,
        ),
        PromptMode::ToolLocal | PromptMode::ToolContext => compute_tool_completion(
            mode,
            current_line,
            cursor_col,
            tok_start,
            tok_end,
            tok_before_cursor,
            ctx,
        ),
        PromptMode::Skill => compute_skill_completion(
            current_line,
            cursor_col,
            tok_start,
            tok_end,
            tok_before_cursor,
            ctx,
        ),
    }
}

fn compute_line0_signature(
    mode: PromptMode,
    line0: &str,
    cursor_col: usize,
    ctx: &CompletionContext<'_>,
) -> Option<SignatureHelp> {
    let (tok_start, tok_end, _, tok_before) = token_at_cursor(line0, cursor_col);
    match mode {
        PromptMode::Normal => None,
        PromptMode::ShellLocal | PromptMode::ShellContext => Some(shell_signature(mode)),
        PromptMode::Command => {
            compute_command_completion(line0, cursor_col, tok_start, tok_end, tok_before, ctx)
                .signature
        }
        PromptMode::ToolLocal | PromptMode::ToolContext => {
            compute_tool_completion(mode, line0, cursor_col, tok_start, tok_end, tok_before, ctx)
                .signature
        }
        PromptMode::Skill => {
            compute_skill_completion(line0, cursor_col, tok_start, tok_end, tok_before, ctx)
                .signature
        }
    }
}

fn shell_signature(mode: PromptMode) -> SignatureHelp {
    let is_ctx = mode == PromptMode::ShellContext;
    SignatureHelp {
        header: if is_ctx { "!!".into() } else { "!".into() },
        mode_tag: Some(if is_ctx { "+CTX" } else { "local" }.into()),
        params: vec![SignatureParam {
            text: "<shell command>".into(),
            active: true,
            required: true,
        }],
        active_doc: Some(
            if is_ctx {
                "Runs in workspace root & adds output to context"
            } else {
                "Runs in workspace root (local only; use !! to add to context)"
            }
            .into(),
        ),
    }
}

fn try_inline_media_completion(
    mode: PromptMode,
    row: usize,
    tok_start: usize,
    tok_end: usize,
    tok_before: &str,
    ctx: &CompletionContext<'_>,
) -> Option<CompletionSnapshot> {
    // Video handle `v#...`
    if let Some(rest) = tok_before
        .strip_prefix("v#")
        .or_else(|| tok_before.strip_prefix("V#"))
    {
        if ctx.video_attachments.is_empty() {
            return None;
        }
        let mut candidates = Vec::new();
        for v in ctx.video_attachments {
            let label = format!("v#{}", v.id);
            let id_str = v.id.to_string();
            let matched = fuzzy_match(rest, &id_str)
                .map(|(sc, idx)| (sc + 50, offset_indices(idx, 2)))
                .or_else(|| fuzzy_match(rest, &v.name).map(|(sc, _)| (sc, Vec::new())));
            let Some((score, match_indices)) = matched else {
                continue;
            };
            let meta = v.meta.format_compact();
            let queued = if v.queued_for_prompt { " [queued]" } else { "" };
            let desc = if meta.is_empty() {
                format!("{}{queued}", v.name)
            } else {
                format!("{} ({meta}){queued}", v.name)
            };
            let detail = (!v.path.as_os_str().is_empty()).then(|| v.path.display().to_string());
            candidates.push(CompletionCandidate {
                label: label.clone(),
                insert_text: label,
                append_space: true,
                kind: CandidateKind::Video,
                description: desc,
                shortcut: None,
                detail,
                match_indices,
                score,
                submit_on_enter: false,
            });
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return Some(CompletionSnapshot {
            mode,
            title: "Session Videos".into(),
            replace_row: row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        });
    }

    // Audio handle `a#...` (symmetric with `i#...` and `v#...`)
    if let Some(rest) = tok_before
        .strip_prefix("a#")
        .or_else(|| tok_before.strip_prefix("A#"))
    {
        if ctx.audio_attachments.is_empty() {
            return None;
        }
        let mut candidates = Vec::new();
        for a in ctx.audio_attachments {
            let label = format!("a#{}", a.id);
            let id_str = a.id.to_string();
            let matched = fuzzy_match(rest, &id_str)
                .map(|(sc, idx)| (sc + 50, offset_indices(idx, 2)))
                .or_else(|| fuzzy_match(rest, &a.name).map(|(sc, _)| (sc, Vec::new())));
            let Some((score, match_indices)) = matched else {
                continue;
            };
            let meta = a.meta.format_compact();
            let queued = if a.queued_for_prompt { " [queued]" } else { "" };
            let desc = if meta.is_empty() {
                format!("{}{queued}", a.name)
            } else {
                format!("{} ({meta}){queued}", a.name)
            };
            let detail = (!a.path.as_os_str().is_empty()).then(|| a.path.display().to_string());
            candidates.push(CompletionCandidate {
                label: label.clone(),
                insert_text: label,
                append_space: true,
                kind: CandidateKind::Audio,
                description: desc,
                shortcut: None,
                detail,
                match_indices,
                score,
                submit_on_enter: false,
            });
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return Some(CompletionSnapshot {
            mode,
            title: "Session Audio".into(),
            replace_row: row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        });
    }

    // Image handle `i#...` (symmetric with `v#...`; bare `#` stays free for issues/tasks/markdown)
    if let Some(rest) = tok_before
        .strip_prefix("i#")
        .or_else(|| tok_before.strip_prefix("I#"))
    {
        if ctx.attachments.is_empty() {
            return None;
        }
        let mut candidates = Vec::new();
        for img in ctx.attachments {
            let label = format!("i#{}", img.id);
            let id_str = img.id.to_string();
            let matched = fuzzy_match(rest, &id_str)
                .map(|(sc, idx)| (sc + 50, offset_indices(idx, 2)))
                .or_else(|| fuzzy_match(rest, &img.name).map(|(sc, _)| (sc, Vec::new())));
            let Some((score, match_indices)) = matched else {
                continue;
            };
            let (w, h) = img.dimensions;
            let dims = if w > 0 && h > 0 {
                format!(" ({w}×{h})")
            } else {
                String::new()
            };
            let queued = if img.queued_for_prompt {
                " [queued]"
            } else {
                ""
            };
            candidates.push(CompletionCandidate {
                label: label.clone(),
                insert_text: label,
                append_space: true,
                kind: CandidateKind::Image,
                description: format!("{}{dims}{queued}", img.name),
                shortcut: None,
                detail: Some(format!("{} · {} KB", img.path.display(), img.size_kb)),
                match_indices,
                score,
                submit_on_enter: false,
            });
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return Some(CompletionSnapshot {
            mode,
            title: "Session Images".into(),
            replace_row: row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        });
    }

    // Attached file handle `f#...`
    if let Some(rest) = tok_before
        .strip_prefix("f#")
        .or_else(|| tok_before.strip_prefix("F#"))
    {
        let files: Vec<&FileAttachment> =
            ctx.file_attachments.iter().filter(|f| !f.is_dir).collect();
        if files.is_empty() {
            return None;
        }
        let mut candidates = Vec::new();
        for f in files {
            let label = format!("f#{}", f.id);
            let id_str = f.id.to_string();
            let matched = fuzzy_match(rest, &id_str)
                .map(|(sc, idx)| (sc + 50, offset_indices(idx, 2)))
                .or_else(|| fuzzy_match(rest, &f.name).map(|(sc, _)| (sc, Vec::new())));
            let Some((score, match_indices)) = matched else {
                continue;
            };
            let mode_tag = if f.inline_pinned {
                " [inline]"
            } else {
                " [ref]"
            };
            let meta = f.format_compact_meta();
            candidates.push(CompletionCandidate {
                label: label.clone(),
                insert_text: label,
                append_space: true,
                kind: CandidateKind::Path,
                description: format!("{} ({meta}){mode_tag}", f.name),
                shortcut: None,
                detail: Some(f.path.display().to_string()),
                match_indices,
                score,
                submit_on_enter: false,
            });
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return Some(CompletionSnapshot {
            mode,
            title: "Attached Files".into(),
            replace_row: row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        });
    }

    // Attached directory handle `d#...`
    if let Some(rest) = tok_before
        .strip_prefix("d#")
        .or_else(|| tok_before.strip_prefix("D#"))
    {
        let dirs: Vec<&FileAttachment> = ctx.file_attachments.iter().filter(|f| f.is_dir).collect();
        if dirs.is_empty() {
            return None;
        }
        let mut candidates = Vec::new();
        for d in dirs {
            let label = format!("d#{}", d.id);
            let id_str = d.id.to_string();
            let matched = fuzzy_match(rest, &id_str)
                .map(|(sc, idx)| (sc + 50, offset_indices(idx, 2)))
                .or_else(|| fuzzy_match(rest, &d.name).map(|(sc, _)| (sc, Vec::new())));
            let Some((score, match_indices)) = matched else {
                continue;
            };
            candidates.push(CompletionCandidate {
                label: label.clone(),
                insert_text: label,
                append_space: true,
                kind: CandidateKind::Dir,
                description: format!("{}/ [dir]", d.name),
                shortcut: None,
                detail: Some(d.path.display().to_string()),
                match_indices,
                score,
                submit_on_enter: false,
            });
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return Some(CompletionSnapshot {
            mode,
            title: "Attached Directories".into(),
            replace_row: row,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        });
    }

    None
}

/// Splits the prefix of `line` strictly before `tok_start` into whitespace tokens.
fn prior_tokens(line: &str, tok_start: usize) -> Vec<&str> {
    let prefix = &line[..char_to_byte_idx(line, tok_start)];
    prefix.split_whitespace().collect()
}

// ─── `/` App Commands ────────────────────────────────────────────────────────

fn compute_command_completion(
    line: &str,
    _cursor_col: usize,
    tok_start: usize,
    tok_end: usize,
    tok_before: &str,
    ctx: &CompletionContext<'_>,
) -> CompletionSnapshot {
    let prior = prior_tokens(line, tok_start);

    // Token 0: completing the `/command` trigger itself.
    if prior.is_empty() {
        let query = tok_before.strip_prefix('/').unwrap_or(tok_before);
        let mut candidates = Vec::new();
        for spec in COMMAND_SPECS {
            if let Some((score, indices)) = fuzzy_match(query, spec.name) {
                let label = format!("/{}", spec.name);
                let boost = recency_boost(&label, ctx.prompt_history);
                candidates.push(CompletionCandidate {
                    label: label.clone(),
                    insert_text: label,
                    append_space: !spec.subcommands.is_empty() || !spec.args.is_empty(),
                    kind: CandidateKind::Command,
                    description: spec.summary.to_string(),
                    shortcut: spec.shortcut.map(str::to_string),
                    detail: Some(spec.usage.to_string()),
                    match_indices: offset_indices(indices, 1),
                    score: score + boost,
                    submit_on_enter: spec.submit_on_enter,
                });
            }
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return CompletionSnapshot {
            mode: PromptMode::Command,
            title: "Commands".into(),
            replace_row: 0,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        };
    }

    // Token 1+: completing subcommands / arguments for a known slash command.
    let cmd_name = prior[0].strip_prefix('/').unwrap_or(prior[0]);
    let Some(spec) = SlashCommand::spec_by_name(cmd_name) else {
        return CompletionSnapshot {
            mode: PromptMode::Command,
            replace_row: 0,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            ..Default::default()
        };
    };

    let arg_tokens = &prior[1..];
    let (signature, candidates, title) = complete_command_args(spec, arg_tokens, tok_before, ctx);

    CompletionSnapshot {
        mode: PromptMode::Command,
        title,
        replace_row: 0,
        replace_start_col: tok_start,
        replace_end_col: tok_end,
        candidates,
        signature: Some(signature),
    }
}

fn complete_command_args(
    spec: &CommandSpec,
    arg_tokens: &[&str],
    query: &str,
    ctx: &CompletionContext<'_>,
) -> (SignatureHelp, Vec<CompletionCandidate>, String) {
    // Check if first arg already matched a declared subcommand.
    if let Some(&first_arg) = arg_tokens.first()
        && let Some(sub) = spec
            .subcommands
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(first_arg))
    {
        let sub_arg_idx = arg_tokens.len().saturating_sub(1);
        let active_spec = resolve_arg_spec(sub.args, sub_arg_idx);
        let sig = SignatureHelp {
            header: format!("/{} {}", spec.name, sub.name),
            mode_tag: Some("cmd".into()),
            params: sub
                .args
                .iter()
                .enumerate()
                .map(|(i, a)| SignatureParam {
                    text: a.usage_token(),
                    active: active_spec.is_some_and(|act| std::ptr::eq(act, a)) || i == sub_arg_idx,
                    required: a.required,
                })
                .collect(),
            active_doc: active_spec
                .map(|a| a.description.to_string())
                .or_else(|| Some(sub.summary.to_string())),
        };
        let (candidates, title) = match active_spec {
            Some(a) => candidates_for_arg_kind(a.kind, query, ctx, spec.command),
            None => (Vec::new(), "Arguments".into()),
        };
        return (sig, candidates, title);
    }

    // At arg position 0: offer subcommands (if any) plus positional args.
    let mut candidates = Vec::new();
    let mut title = format!("/{} Arguments", spec.name);

    if arg_tokens.is_empty() && !spec.subcommands.is_empty() {
        title = format!("/{} Subcommands", spec.name);
        for sub in spec.subcommands {
            if let Some((score, indices)) = fuzzy_match(query, sub.name) {
                candidates.push(CompletionCandidate {
                    label: sub.name.to_string(),
                    insert_text: sub.name.to_string(),
                    append_space: !sub.args.is_empty(),
                    kind: CandidateKind::Subcommand,
                    description: sub.summary.to_string(),
                    shortcut: None,
                    detail: Some(spec.usage.to_string()),
                    match_indices: indices,
                    score: score + 20,
                    submit_on_enter: false,
                });
            }
        }
    }

    let arg_idx = arg_tokens.len();
    let active_spec = resolve_arg_spec(spec.args, arg_idx);
    if let Some(a) = active_spec {
        let (arg_cands, arg_title) = candidates_for_arg_kind(a.kind, query, ctx, spec.command);
        if candidates.is_empty() && !arg_cands.is_empty() {
            title = arg_title;
        }
        candidates.extend(arg_cands);
    }

    candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));

    // Build signature help showing subcommands or positional args.
    let mut params = Vec::new();
    if !spec.subcommands.is_empty() && arg_tokens.is_empty() {
        let sub_list = spec
            .subcommands
            .iter()
            .map(|s| s.name)
            .collect::<Vec<_>>()
            .join("|");
        params.push(SignatureParam {
            text: format!("[{sub_list}]"),
            active: true,
            required: false,
        });
    }
    for (i, a) in spec.args.iter().enumerate() {
        params.push(SignatureParam {
            text: a.usage_token(),
            active: active_spec.is_some_and(|act| std::ptr::eq(act, a))
                && (spec.subcommands.is_empty() || !arg_tokens.is_empty() || i > 0),
            required: a.required,
        });
    }

    let active_doc = active_spec
        .map(|a| a.description.to_string())
        .or_else(|| Some(spec.summary.to_string()));

    let sig = SignatureHelp {
        header: format!("/{}", spec.name),
        mode_tag: Some("cmd".into()),
        params,
        active_doc,
    };
    (sig, candidates, title)
}

fn resolve_arg_spec(args: &[ArgSpec], idx: usize) -> Option<&ArgSpec> {
    if let Some(a) = args.get(idx) {
        return Some(a);
    }
    args.last().filter(|a| a.repeatable)
}

fn candidates_for_arg_kind(
    kind: ArgKind,
    query: &str,
    ctx: &CompletionContext<'_>,
    cmd: SlashCommand,
) -> (Vec<CompletionCandidate>, String) {
    match kind {
        ArgKind::Choices(choices) => {
            let mut out = Vec::new();
            for &choice in choices {
                if let Some((score, indices)) = fuzzy_match(query, choice) {
                    out.push(CompletionCandidate {
                        label: choice.to_string(),
                        insert_text: choice.to_string(),
                        append_space: true,
                        kind: CandidateKind::Choice,
                        description: String::new(),
                        shortcut: None,
                        detail: None,
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Choices".into())
        }
        ArgKind::Path { dirs_only } => {
            let mut out = complete_fs_paths(query, ctx.workspace_root, dirs_only, None);
            if cmd == SlashCommand::Plan
                && let Some((score, indices)) = fuzzy_match(query, "clipboard")
            {
                out.push(CompletionCandidate {
                    label: "clipboard".into(),
                    insert_text: "clipboard".into(),
                    append_space: true,
                    kind: CandidateKind::Choice,
                    description: "Import Markdown tasks from system clipboard".into(),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score: score + 10,
                    submit_on_enter: false,
                });
            }
            (
                out,
                if dirs_only {
                    "Directories".into()
                } else {
                    "Paths".into()
                },
            )
        }
        ArgKind::Skill => {
            let q = query.strip_prefix('@').unwrap_or(query);
            let out = complete_skills(q, ctx.config, ctx.prompt_history);
            (out, "Skills".into())
        }
        ArgKind::SignedToolOrGroup => {
            let out = complete_signed_tools_and_groups(query, ctx.config, false);
            (out, "Tools & Groups".into())
        }
        ArgKind::SignedKnowledgeTool => {
            let out = complete_signed_tools_and_groups(query, ctx.config, true);
            (out, "Knowledge Bindings".into())
        }
        ArgKind::ModelPreset => {
            let mut out = Vec::new();
            for preset in &ctx.config.models {
                if let Some((score, indices)) = fuzzy_match(query, &preset.name) {
                    out.push(CompletionCandidate {
                        label: preset.name.clone(),
                        insert_text: preset.name.clone(),
                        append_space: false,
                        kind: CandidateKind::Model,
                        description: format!("{}k ctx", preset.context / 1024),
                        shortcut: None,
                        detail: preset.api_model.clone(),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Models".into())
        }
        ArgKind::BackgroundJob => {
            let mut out = Vec::new();
            if let Some((score, indices)) = fuzzy_match(query, "all") {
                out.push(CompletionCandidate {
                    label: "all".into(),
                    insert_text: "all".into(),
                    append_space: false,
                    kind: CandidateKind::Choice,
                    description: "Cancel all running background jobs".into(),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
            for task in ctx.background_tasks {
                if let Some((score, indices)) = fuzzy_match(query, &task.id) {
                    out.push(CompletionCandidate {
                        label: task.id.clone(),
                        insert_text: task.id.clone(),
                        append_space: false,
                        kind: CandidateKind::Job,
                        description: format!(
                            "{} — {} ({}s)",
                            task.tool_name, task.label, task.elapsed_secs
                        ),
                        shortcut: None,
                        detail: Some(task.status.clone()),
                        match_indices: indices,
                        score: score + 20,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Background Jobs".into())
        }
        ArgKind::PinnedPage => {
            let mut out = Vec::new();
            if let Some((score, indices)) = fuzzy_match(query, "all") {
                out.push(CompletionCandidate {
                    label: "all".into(),
                    insert_text: "all".into(),
                    append_space: false,
                    kind: CandidateKind::Choice,
                    description: "Remove all pinned pages".into(),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
            for page in ctx.pinned_pages {
                let matched = fuzzy_match(query, &page.id)
                    .map(|(sc, idx)| (sc + 30, idx))
                    .or_else(|| fuzzy_match(query, &page.title).map(|(sc, _)| (sc, Vec::new())))
                    .or_else(|| fuzzy_match(query, &page.url).map(|(sc, _)| (sc, Vec::new())));
                if let Some((score, indices)) = matched {
                    out.push(CompletionCandidate {
                        label: page.id.clone(),
                        insert_text: page.id.clone(),
                        append_space: false,
                        kind: CandidateKind::PinnedPage,
                        description: page.title.clone(),
                        shortcut: None,
                        detail: Some(page.url.clone()),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Pinned Pages".into())
        }
        ArgKind::VideoHandle => {
            let q = query
                .strip_prefix("v#")
                .or_else(|| query.strip_prefix("V#"))
                .unwrap_or(query);
            let mut out = Vec::new();
            for v in ctx.video_attachments {
                let label = format!("v#{}", v.id);
                let id_str = v.id.to_string();
                let matched = fuzzy_match(q, &id_str)
                    .map(|(sc, idx)| (sc + 30, offset_indices(idx, 2)))
                    .or_else(|| fuzzy_match(q, &v.name).map(|(sc, _)| (sc, Vec::new())));
                if let Some((score, indices)) = matched {
                    let meta = v.meta.format_compact();
                    let desc = if meta.is_empty() {
                        v.name.clone()
                    } else {
                        format!("{} ({meta})", v.name)
                    };
                    out.push(CompletionCandidate {
                        label: label.clone(),
                        insert_text: label,
                        append_space: false,
                        kind: CandidateKind::Video,
                        description: desc,
                        shortcut: None,
                        detail: (!v.path.as_os_str().is_empty())
                            .then(|| v.path.display().to_string()),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Session Videos".into())
        }
        ArgKind::AudioHandle => {
            let q = query
                .strip_prefix("a#")
                .or_else(|| query.strip_prefix("A#"))
                .unwrap_or(query);
            let mut out = Vec::new();
            for a in ctx.audio_attachments {
                let label = format!("a#{}", a.id);
                let id_str = a.id.to_string();
                let matched = fuzzy_match(q, &id_str)
                    .map(|(sc, idx)| (sc + 30, offset_indices(idx, 2)))
                    .or_else(|| fuzzy_match(q, &a.name).map(|(sc, _)| (sc, Vec::new())));
                if let Some((score, indices)) = matched {
                    let meta = a.meta.format_compact();
                    let desc = if meta.is_empty() {
                        a.name.clone()
                    } else {
                        format!("{} ({meta})", a.name)
                    };
                    out.push(CompletionCandidate {
                        label: label.clone(),
                        insert_text: label,
                        append_space: false,
                        kind: CandidateKind::Audio,
                        description: desc,
                        shortcut: None,
                        detail: (!a.path.as_os_str().is_empty())
                            .then(|| a.path.display().to_string()),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Session Audio".into())
        }
        ArgKind::MediaHandle => {
            let mut out = Vec::new();
            for img in ctx.attachments {
                let label = format!("i#{}", img.id);
                let matched = fuzzy_match(query, &label)
                    .map(|(sc, idx)| (sc + 30, idx))
                    .or_else(|| fuzzy_match(query, &img.name).map(|(sc, _)| (sc, Vec::new())));
                if let Some((score, indices)) = matched {
                    let (w, h) = img.dimensions;
                    let desc = if w > 0 && h > 0 {
                        format!("{} ({w}x{h})", img.name)
                    } else {
                        img.name.clone()
                    };
                    out.push(CompletionCandidate {
                        label: label.clone(),
                        insert_text: label,
                        append_space: true,
                        kind: CandidateKind::Image,
                        description: desc,
                        shortcut: None,
                        detail: (!img.path.as_os_str().is_empty())
                            .then(|| img.path.display().to_string()),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            for v in ctx.video_attachments {
                let label = format!("v#{}", v.id);
                let matched = fuzzy_match(query, &label)
                    .map(|(sc, idx)| (sc + 30, idx))
                    .or_else(|| fuzzy_match(query, &v.name).map(|(sc, _)| (sc, Vec::new())));
                if let Some((score, indices)) = matched {
                    let meta = v.meta.format_compact();
                    let desc = if meta.is_empty() {
                        v.name.clone()
                    } else {
                        format!("{} ({meta})", v.name)
                    };
                    out.push(CompletionCandidate {
                        label: label.clone(),
                        insert_text: label,
                        append_space: true,
                        kind: CandidateKind::Video,
                        description: desc,
                        shortcut: None,
                        detail: (!v.path.as_os_str().is_empty())
                            .then(|| v.path.display().to_string()),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            for a in ctx.audio_attachments {
                let label = format!("a#{}", a.id);
                let matched = fuzzy_match(query, &label)
                    .map(|(sc, idx)| (sc + 30, idx))
                    .or_else(|| fuzzy_match(query, &a.name).map(|(sc, _)| (sc, Vec::new())));
                if let Some((score, indices)) = matched {
                    let meta = a.meta.format_compact();
                    let desc = if meta.is_empty() {
                        a.name.clone()
                    } else {
                        format!("{} ({meta})", a.name)
                    };
                    out.push(CompletionCandidate {
                        label: label.clone(),
                        insert_text: label,
                        append_space: true,
                        kind: CandidateKind::Audio,
                        description: desc,
                        shortcut: None,
                        detail: (!a.path.as_os_str().is_empty())
                            .then(|| a.path.display().to_string()),
                        match_indices: indices,
                        score,
                        submit_on_enter: false,
                    });
                }
            }
            (out, "Session Media".into())
        }
        ArgKind::FreeText => (Vec::new(), String::new()),
    }
}

fn complete_signed_tools_and_groups(
    query: &str,
    config: &Config,
    knowledge_mode: bool,
) -> Vec<CompletionCandidate> {
    let (sign, rest) = if let Some(r) = query.strip_prefix('+') {
        ("+", r)
    } else if let Some(r) = query.strip_prefix('-') {
        ("-", r)
    } else if query.is_empty() {
        // When empty, offer `+` prefix suggestions so the user sees signed syntax immediately.
        ("+", "")
    } else {
        return Vec::new();
    };

    let mut out = Vec::new();
    let sign_offset = sign.chars().count();

    if knowledge_mode && let Some((score, indices)) = fuzzy_match(rest, "archon") {
        let label = format!("{sign}archon");
        out.push(CompletionCandidate {
            label: label.clone(),
            insert_text: label,
            append_space: true,
            kind: CandidateKind::Group,
            description: "General Archon cross-tool working knowledge".into(),
            shortcut: None,
            detail: None,
            match_indices: offset_indices(indices, sign_offset),
            score: score + 25,
            submit_on_enter: false,
        });
    }

    if !knowledge_mode {
        for group in tools::all_group_names(&config.tool_groups) {
            let group_tok = format!("@{group}");
            let matched = if let Some(gq) = rest.strip_prefix('@') {
                fuzzy_match(gq, &group)
                    .map(|(sc, idx)| (sc + 30, offset_indices(idx, sign_offset + 1)))
            } else {
                fuzzy_match(rest, &group_tok)
                    .map(|(sc, idx)| (sc, offset_indices(idx, sign_offset)))
            };
            if let Some((score, indices)) = matched {
                let label = format!("{sign}{group_tok}");
                out.push(CompletionCandidate {
                    label: label.clone(),
                    insert_text: label,
                    append_space: true,
                    kind: CandidateKind::Group,
                    description: format!("Tool group @{group}"),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
        }
    }

    for &tool in ALL_TOOL_NAMES {
        if let Some((score, indices)) = fuzzy_match(rest, tool) {
            let label = format!("{sign}{tool}");
            out.push(CompletionCandidate {
                label: label.clone(),
                insert_text: label,
                append_space: true,
                kind: CandidateKind::Tool,
                description: tool_short_summary(tool).to_string(),
                shortcut: None,
                detail: None,
                match_indices: offset_indices(indices, sign_offset),
                score,
                submit_on_enter: false,
            });
        }
    }

    out
}

// ─── `:` / `::` Manual Tools ─────────────────────────────────────────────────

fn compute_tool_completion(
    mode: PromptMode,
    line: &str,
    _cursor_col: usize,
    tok_start: usize,
    tok_end: usize,
    tok_before: &str,
    ctx: &CompletionContext<'_>,
) -> CompletionSnapshot {
    let include_ctx = mode == PromptMode::ToolContext;
    let prefix_mark = if include_ctx { "::" } else { ":" };
    let prefix_chars = prefix_mark.chars().count();
    let kind = if include_ctx {
        CandidateKind::ToolCtx
    } else {
        CandidateKind::Tool
    };
    let prior = prior_tokens(line, tok_start);

    // Token 0: completing `:tool` or `:tool:subaction`.
    if prior.is_empty() {
        let rest = tok_before.strip_prefix(prefix_mark).unwrap_or(tok_before);

        // `:tool:subaction` syntax
        if let Some((tool_part, sub_part)) = rest.split_once(':') {
            let mut candidates = Vec::new();
            if let Some(canonical) = canonical_tool_name(tool_part) {
                let label_prefix = format!("{prefix_mark}{canonical}:");
                let offset = label_prefix.chars().count();
                for &act in tool_subactions(canonical) {
                    if let Some((score, indices)) = fuzzy_match(sub_part, act) {
                        let label = format!("{label_prefix}{act}");
                        candidates.push(CompletionCandidate {
                            label: label.clone(),
                            insert_text: label,
                            append_space: true,
                            kind: CandidateKind::ToolAction,
                            description: tool_short_summary(canonical).to_string(),
                            shortcut: None,
                            detail: Some(format!(
                                "{prefix_mark}{canonical}:{act} {}",
                                tool_param_hint(canonical)
                            )),
                            match_indices: offset_indices(indices, offset),
                            score,
                            submit_on_enter: false,
                        });
                    }
                }
            }
            candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
            return CompletionSnapshot {
                mode,
                title: format!(
                    "Tool Actions ({})",
                    if include_ctx { "+CTX" } else { "local" }
                ),
                replace_row: 0,
                replace_start_col: tok_start,
                replace_end_col: tok_end,
                candidates,
                signature: None,
            };
        }

        // `:tool` fuzzy search
        let mut candidates = Vec::new();
        for &name in std::iter::once(&LOAD_TOOLS_NAME).chain(ALL_TOOL_NAMES.iter()) {
            if let Some((score, indices)) = fuzzy_match(rest, name) {
                let label = format!("{prefix_mark}{name}");
                let boost = recency_boost(&label, ctx.prompt_history);
                candidates.push(CompletionCandidate {
                    label: label.clone(),
                    insert_text: label,
                    append_space: true,
                    kind,
                    description: tool_short_summary(name).to_string(),
                    shortcut: None,
                    detail: Some(format!("{prefix_mark}{name} {}", tool_param_hint(name))),
                    match_indices: offset_indices(indices, prefix_chars),
                    score: score + boost,
                    submit_on_enter: false,
                });
            }
        }
        candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
        return CompletionSnapshot {
            mode,
            title: if include_ctx {
                "Tools (+CTX)".into()
            } else {
                "Tools (local)".into()
            },
            replace_row: 0,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        };
    }

    // Token 1+: completing subactions, `key=`, `key=value`, or `load_tools` targets.
    let head = prior[0].strip_prefix(prefix_mark).unwrap_or(prior[0]);
    let (base_name, colon_action) = match head.split_once(':') {
        Some((n, a)) => (n, Some(a).filter(|s| !s.is_empty())),
        None => (head, None),
    };
    let Some(canonical) = canonical_tool_name(base_name) else {
        return CompletionSnapshot {
            mode,
            replace_row: 0,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            ..Default::default()
        };
    };

    let arg_tokens = &prior[1..];
    let specs = tool_arg_specs(canonical);
    let subactions = tool_subactions(canonical);

    // Collect already-supplied named keys & whether an action has already been given.
    let mut used_keys: HashSet<String> = HashSet::new();
    let mut has_action = colon_action.is_some();
    for &tok in arg_tokens {
        if let Some((k, _)) = tok.split_once('=') {
            used_keys.insert(k.to_ascii_lowercase());
            if k.eq_ignore_ascii_case("action") {
                has_action = true;
            }
        } else if subactions.iter().any(|&a| a.eq_ignore_ascii_case(tok)) {
            has_action = true;
            used_keys.insert("action".into());
        }
    }

    let mut candidates = Vec::new();
    let mut title = format!(":{canonical} Arguments");
    let mut active_key: Option<String> = None;

    // Special case: `load_tools` takes tool names and `@groups` directly as positional args.
    if canonical == LOAD_TOOLS_NAME && !tok_before.contains('=') {
        title = "Tools & Groups".into();
        for group in tools::all_group_names(&ctx.config.tool_groups) {
            let label = format!("@{group}");
            let matched = if let Some(gq) = tok_before.strip_prefix('@') {
                fuzzy_match(gq, &group).map(|(sc, idx)| (sc + 20, offset_indices(idx, 1)))
            } else {
                fuzzy_match(tok_before, &label)
            };
            if let Some((score, indices)) = matched {
                candidates.push(CompletionCandidate {
                    label: label.clone(),
                    insert_text: label,
                    append_space: true,
                    kind: CandidateKind::Group,
                    description: format!("Tool group @{group}"),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
        }
        for &t in ALL_TOOL_NAMES {
            if let Some((score, indices)) = fuzzy_match(tok_before, t) {
                candidates.push(CompletionCandidate {
                    label: t.to_string(),
                    insert_text: t.to_string(),
                    append_space: true,
                    kind: CandidateKind::Tool,
                    description: tool_short_summary(t).to_string(),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
        }
    } else if let Some((k, v_query)) = tok_before.split_once('=') {
        // Completing value after `key=`
        active_key = Some(k.to_ascii_lowercase());
        if let Some(arg_spec) = specs.iter().find(|s| s.name.eq_ignore_ascii_case(k)) {
            title = format!("{canonical} · {}=", arg_spec.name);
            candidates = complete_typed_value(
                &arg_spec.name,
                &arg_spec.arg_type,
                &arg_spec.choices,
                arg_spec.is_path,
                v_query,
                ctx.workspace_root,
            );
        }
    } else {
        // Subactions first if not yet supplied.
        if !has_action && !subactions.is_empty() {
            title = format!("{prefix_mark}{canonical} Actions");
            for &act in subactions {
                if let Some((score, indices)) = fuzzy_match(tok_before, act) {
                    candidates.push(CompletionCandidate {
                        label: act.to_string(),
                        insert_text: act.to_string(),
                        append_space: true,
                        kind: CandidateKind::ToolAction,
                        description: format!("{canonical} subaction"),
                        shortcut: None,
                        detail: Some(format!(
                            "{prefix_mark}{canonical} {act} {}",
                            tool_param_hint(canonical)
                        )),
                        match_indices: indices,
                        score: score + 60,
                        submit_on_enter: false,
                    });
                }
            }
        }

        // Named `key=` arguments from JSON Schema.
        for arg_spec in specs {
            if arg_spec.name == "action" && has_action {
                continue;
            }
            if used_keys.contains(&arg_spec.name.to_ascii_lowercase()) {
                continue;
            }
            if let Some((score, indices)) = fuzzy_match(tok_before, &arg_spec.name) {
                let label = format!("{}=", arg_spec.name);
                let req_bonus = if arg_spec.required { 30 } else { 0 };
                let type_tag = if !arg_spec.choices.is_empty() {
                    arg_spec.choices.join("|")
                } else {
                    arg_spec.arg_type.clone()
                };
                let desc = if arg_spec.description.is_empty() {
                    type_tag
                } else {
                    format!("[{type_tag}] {}", arg_spec.description)
                };
                candidates.push(CompletionCandidate {
                    label: label.clone(),
                    insert_text: label,
                    append_space: false,
                    kind: CandidateKind::Arg,
                    description: desc,
                    shortcut: None,
                    detail: Some(arg_spec.usage_token()),
                    match_indices: indices,
                    score: score + req_bonus,
                    submit_on_enter: false,
                });
            }
        }
    }

    candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));

    let signature = build_tool_signature(
        prefix_mark,
        canonical,
        colon_action,
        include_ctx,
        specs,
        active_key.as_deref(),
        !has_action,
    );

    CompletionSnapshot {
        mode,
        title,
        replace_row: 0,
        replace_start_col: tok_start,
        replace_end_col: tok_end,
        candidates,
        signature: Some(signature),
    }
}

fn build_tool_signature(
    prefix_mark: &str,
    canonical: &str,
    colon_action: Option<&str>,
    include_ctx: bool,
    specs: &[ToolArgSpec],
    active_key: Option<&str>,
    action_active: bool,
) -> SignatureHelp {
    let header = match colon_action {
        Some(act) => format!("{prefix_mark}{canonical}:{act}"),
        None => format!("{prefix_mark}{canonical}"),
    };
    let mode_tag = Some(if include_ctx { "+CTX" } else { "local" }.into());

    let mut params = Vec::new();
    let mut active_doc = None;

    for s in specs.iter().take(7) {
        if colon_action.is_some() && s.name == "action" {
            continue;
        }
        let is_active = match active_key {
            Some(k) => s.name.eq_ignore_ascii_case(k),
            None => action_active && s.name == "action",
        };
        if is_active && !s.description.is_empty() {
            active_doc = Some(s.description.clone());
        }
        params.push(SignatureParam {
            text: s.usage_token(),
            active: is_active,
            required: s.required,
        });
    }
    if specs.len() > 7 {
        params.push(SignatureParam {
            text: format!("(+{} more)", specs.len() - 7),
            active: false,
            required: false,
        });
    }

    if active_doc.is_none() {
        active_doc = Some(tool_short_summary(canonical).to_string());
    }

    SignatureHelp {
        header,
        mode_tag,
        params,
        active_doc,
    }
}

// ─── `@` Skills ──────────────────────────────────────────────────────────────

fn complete_skills(query: &str, config: &Config, history: &[String]) -> Vec<CompletionCandidate> {
    let mut out = Vec::new();
    for skill in &config.skills {
        if skill.is_abstract {
            continue;
        }
        let trigger = skill.trigger();
        let matched = fuzzy_match(query, trigger)
            .map(|(sc, idx)| (sc + 20, offset_indices(idx, 1)))
            .or_else(|| {
                (skill.name != trigger)
                    .then(|| fuzzy_match(query, &skill.name).map(|(sc, _)| (sc, Vec::new())))
                    .flatten()
            });
        let Some((score, indices)) = matched else {
            continue;
        };
        let label = format!("@{trigger}");
        let boost = recency_boost(&label, history);
        let kind = if skill.is_multi_step() {
            CandidateKind::MultiStepSkill
        } else {
            CandidateKind::Skill
        };
        let detail = build_skill_detail(skill);
        out.push(CompletionCandidate {
            label: label.clone(),
            insert_text: label,
            append_space: true,
            kind,
            description: skill.description.clone(),
            shortcut: skill.model.clone(),
            detail,
            match_indices: indices,
            score: score + boost,
            submit_on_enter: false,
        });
    }
    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
    out
}

fn build_skill_detail(skill: &SkillDefinition) -> Option<String> {
    let mut parts = Vec::new();
    if skill.is_multi_step() {
        let chain = skill
            .steps
            .iter()
            .map(|s| s.label.as_str())
            .collect::<Vec<_>>()
            .join(" → ");
        parts.push(format!("steps: {chain}"));
    }
    let args = skill.args_usage_hint();
    if !args.is_empty() {
        parts.push(format!("args: {args}"));
    }
    (!parts.is_empty()).then(|| parts.join("  ·  "))
}

fn compute_skill_completion(
    line: &str,
    _cursor_col: usize,
    tok_start: usize,
    tok_end: usize,
    tok_before: &str,
    ctx: &CompletionContext<'_>,
) -> CompletionSnapshot {
    let prior = prior_tokens(line, tok_start);

    // Token 0: completing `@skill` trigger.
    if prior.is_empty() {
        let query = tok_before.strip_prefix('@').unwrap_or(tok_before);
        let candidates = complete_skills(query, ctx.config, ctx.prompt_history);
        return CompletionSnapshot {
            mode: PromptMode::Skill,
            title: "Skills".into(),
            replace_row: 0,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            candidates,
            signature: None,
        };
    }

    // Token 1+: skill arguments (`key=value`) + signature help.
    let skill_tok = prior[0].strip_prefix('@').unwrap_or(prior[0]);
    let Some(skill) = skills::find_skill(ctx.config, skill_tok) else {
        return CompletionSnapshot {
            mode: PromptMode::Skill,
            replace_row: 0,
            replace_start_col: tok_start,
            replace_end_col: tok_end,
            ..Default::default()
        };
    };

    let mut used_keys: HashSet<String> = HashSet::new();
    for &tok in &prior[1..] {
        if let Some((k, _)) = tok.split_once('=') {
            used_keys.insert(k.to_ascii_lowercase());
        }
    }

    let mut candidates = Vec::new();
    let mut title = format!("@{} Arguments", skill.trigger());
    let mut active_key: Option<String> = None;

    if let Some((k, v_query)) = tok_before.split_once('=') {
        active_key = Some(k.to_ascii_lowercase());
        if let Some(arg_def) = skill.args.iter().find(|a| a.name.eq_ignore_ascii_case(k)) {
            title = format!("@{} · {}=", skill.trigger(), arg_def.name);
            let is_path = arg_def.arg_type == SkillArgType::Path;
            candidates = complete_typed_value(
                &arg_def.name,
                arg_def.arg_type.as_str(),
                &arg_def.choices,
                is_path,
                v_query,
                ctx.workspace_root,
            );
        }
    } else if !skill.args.is_empty() {
        // Offer remaining declared `key=` args when cursor is empty or matches a key name.
        // Once the user types regular prompt words that don't match any key, candidates
        // naturally empties and the popover collapses to the 1-line signature bar.
        for arg_def in &skill.args {
            if used_keys.contains(&arg_def.name.to_ascii_lowercase()) {
                continue;
            }
            if let Some((score, indices)) = fuzzy_match(tok_before, &arg_def.name) {
                let label = format!("{}=", arg_def.name);
                let req_bonus = if arg_def.required { 30 } else { 0 };
                let desc = if arg_def.description.is_empty() {
                    arg_def.usage_token()
                } else {
                    arg_def.description.clone()
                };
                candidates.push(CompletionCandidate {
                    label: label.clone(),
                    insert_text: label,
                    append_space: false,
                    kind: CandidateKind::Arg,
                    description: desc,
                    shortcut: None,
                    detail: Some(arg_def.usage_token()),
                    match_indices: indices,
                    score: score + req_bonus,
                    submit_on_enter: false,
                });
            }
        }
    }

    candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));

    // Build Skill signature help.
    let mut params = Vec::new();
    let mut active_doc = None;
    for arg_def in &skill.args {
        let is_active = active_key
            .as_deref()
            .is_some_and(|k| arg_def.name.eq_ignore_ascii_case(k));
        if is_active && !arg_def.description.is_empty() {
            active_doc = Some(arg_def.description.clone());
        }
        params.push(SignatureParam {
            text: arg_def.usage_token(),
            active: is_active,
            required: arg_def.required,
        });
    }
    params.push(SignatureParam {
        text: "[+<prompt>]".into(),
        active: active_key.is_none() && candidates.is_empty(),
        required: false,
    });

    if active_doc.is_none() {
        if skill.is_multi_step() {
            let chain = skill
                .steps
                .iter()
                .map(|s| s.label.as_str())
                .collect::<Vec<_>>()
                .join(" → ");
            active_doc = Some(chain);
        } else if !skill.description.is_empty() {
            active_doc = Some(skill.description.clone());
        }
    }

    let mode_tag = if skill.is_multi_step() {
        Some(format!("{} steps", skill.steps.len()))
    } else {
        Some("skill".into())
    };

    CompletionSnapshot {
        mode: PromptMode::Skill,
        title,
        replace_row: 0,
        replace_start_col: tok_start,
        replace_end_col: tok_end,
        candidates,
        signature: Some(SignatureHelp {
            header: format!("@{}", skill.trigger()),
            mode_tag,
            params,
            active_doc,
        }),
    }
}

// ─── Shared Value & Filesystem Path Completion ───────────────────────────────

fn complete_typed_value(
    key: &str,
    arg_type: &str,
    choices: &[String],
    is_path: bool,
    val_query: &str,
    workspace_root: &Path,
) -> Vec<CompletionCandidate> {
    let prefix = format!("{key}=");
    let prefix_offset = prefix.chars().count();

    if !choices.is_empty() {
        let mut out = Vec::new();
        for choice in choices {
            if let Some((score, indices)) = fuzzy_match(val_query, choice) {
                out.push(CompletionCandidate {
                    label: choice.clone(),
                    insert_text: format!("{prefix}{choice}"),
                    append_space: true,
                    kind: CandidateKind::Choice,
                    description: format!("{key}={choice}"),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
        }
        return out;
    }

    if arg_type == "bool" || arg_type == "boolean" {
        let mut out = Vec::new();
        for b in ["true", "false"] {
            if let Some((score, indices)) = fuzzy_match(val_query, b) {
                out.push(CompletionCandidate {
                    label: b.to_string(),
                    insert_text: format!("{prefix}{b}"),
                    append_space: true,
                    kind: CandidateKind::Choice,
                    description: format!("{key}={b}"),
                    shortcut: None,
                    detail: None,
                    match_indices: indices,
                    score,
                    submit_on_enter: false,
                });
            }
        }
        return out;
    }

    if is_path {
        let _ = prefix_offset;
        return complete_fs_paths(val_query, workspace_root, false, Some(&prefix));
    }

    Vec::new()
}

/// Bounded filesystem path completion relative to `workspace_root` (with `~` support).
fn complete_fs_paths(
    raw_query: &str,
    workspace_root: &Path,
    dirs_only: bool,
    insert_prefix: Option<&str>,
) -> Vec<CompletionCandidate> {
    const MAX_READ_ENTRIES: usize = 200;

    let (dir_display_prefix, file_query) = match raw_query.rfind('/') {
        Some(idx) => (&raw_query[..=idx], &raw_query[idx + 1..]),
        None => ("", raw_query),
    };

    let search_dir: PathBuf = if dir_display_prefix.is_empty() {
        workspace_root.to_path_buf()
    } else if dir_display_prefix == "~/" {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_root.to_path_buf())
    } else if let Some(after_tilde) = dir_display_prefix.strip_prefix("~/") {
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(after_tilde))
            .unwrap_or_else(|| workspace_root.join(dir_display_prefix))
    } else if Path::new(dir_display_prefix).is_absolute() {
        PathBuf::from(dir_display_prefix)
    } else {
        workspace_root.join(dir_display_prefix)
    };

    let Ok(read_dir) = std::fs::read_dir(&search_dir) else {
        return Vec::new();
    };

    let show_hidden = file_query.starts_with('.');
    let mut out = Vec::new();

    for entry in read_dir.take(MAX_READ_ENTRIES).flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !show_hidden && name.starts_with('.') {
            continue;
        }
        let is_dir = entry.file_type().is_ok_and(|ft| ft.is_dir());
        if dirs_only && !is_dir {
            continue;
        }
        let Some((score, indices)) = fuzzy_match(file_query, name) else {
            continue;
        };
        let display_name = if is_dir {
            format!("{dir_display_prefix}{name}/")
        } else {
            format!("{dir_display_prefix}{name}")
        };
        let insert_text = match insert_prefix {
            Some(p) => format!("{p}{display_name}"),
            None => display_name.clone(),
        };
        let prefix_chars = dir_display_prefix.chars().count();
        out.push(CompletionCandidate {
            label: display_name,
            insert_text,
            append_space: !is_dir,
            kind: if is_dir {
                CandidateKind::Dir
            } else {
                CandidateKind::Path
            },
            description: if is_dir {
                "directory".into()
            } else {
                "file".into()
            },
            shortcut: None,
            detail: None,
            match_indices: offset_indices(indices, prefix_chars),
            score: score + if is_dir { 15 } else { 0 },
            submit_on_enter: false,
        });
    }

    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::{
        attachments::ImageKind,
        skills::{SkillArgDef, SkillStep},
        video_registry::{VideoKind, VideoMetadata},
    };

    fn dummy_ctx<'a>(config: &'a Config, ws: &'a Path) -> CompletionContext<'a> {
        CompletionContext {
            config,
            attachments: &[],
            video_attachments: &[],
            audio_attachments: &[],
            file_attachments: &[],
            pinned_pages: &[],
            background_tasks: &[],
            prompt_history: &[],
            workspace_root: ws,
        }
    }

    #[test]
    fn fuzzy_match_scores_prefix_and_word_boundaries() {
        let (s_prefix, i_prefix) = fuzzy_match("st", "state").unwrap();
        let (s_sub, i_sub) = fuzzy_match("st", "reset").unwrap();
        assert!(s_prefix > s_sub, "prefix should beat non-prefix");
        assert_eq!(i_prefix, vec![0, 1]);
        assert_eq!(i_sub, vec![2, 4]);

        let (_, i_aa) = fuzzy_match("aa", "auto_approve_all").unwrap();
        assert_eq!(i_aa, vec![0, 5], "word boundary 'a' at index 5 preferred");
        assert!(fuzzy_match("xyz", "state").is_none());
    }

    #[test]
    fn detect_prompt_mode_handles_all_sigils_and_ignores_emoticons() {
        assert_eq!(detect_prompt_mode(&["/state".into()]), PromptMode::Command);
        assert_eq!(detect_prompt_mode(&["/".into()]), PromptMode::Command);
        assert_eq!(
            detect_prompt_mode(&["// comment".into()]),
            PromptMode::Normal
        );
        assert_eq!(detect_prompt_mode(&[":".into()]), PromptMode::ToolLocal);
        assert_eq!(detect_prompt_mode(&[":git".into()]), PromptMode::ToolLocal);
        assert_eq!(detect_prompt_mode(&["::".into()]), PromptMode::ToolContext);
        assert_eq!(
            detect_prompt_mode(&["::read_file".into()]),
            PromptMode::ToolContext
        );
        assert_eq!(detect_prompt_mode(&[":::".into()]), PromptMode::Normal);
        assert_eq!(detect_prompt_mode(&[":) hello".into()]), PromptMode::Normal);
        assert_eq!(detect_prompt_mode(&["@review".into()]), PromptMode::Skill);
        assert_eq!(detect_prompt_mode(&["!ls".into()]), PromptMode::ShellLocal);
        assert_eq!(
            detect_prompt_mode(&["!!git status".into()]),
            PromptMode::ShellContext
        );
        assert_eq!(
            detect_prompt_mode(&["# Heading".into()]),
            PromptMode::Normal
        );
    }

    #[test]
    fn slash_command_fuzzy_and_subcommand_completion() {
        let cfg = Config::default();
        let tmp = tempfile::tempdir().unwrap();
        let ctx = dummy_ctx(&cfg, tmp.path());

        let snap = compute_completion(&["/aa".into()], 0, 3, &ctx);
        assert_eq!(snap.mode, PromptMode::Command);
        assert_eq!(snap.candidates[0].label, "/auto_approve_all");

        let sub = compute_completion(&["/state ".into()], 0, 7, &ctx);
        let labels: Vec<&str> = sub.candidates.iter().map(|c| c.label.as_str()).collect();
        assert!(labels.contains(&"config"));
        assert!(labels.contains(&"tools"));
        assert!(labels.contains(&"pinned"));
        assert!(labels.contains(&"images"));
        assert!(sub.signature.is_some());
    }

    #[test]
    fn colon_tool_completion_handles_tools_subactions_and_schema_args() {
        let cfg = Config::default();
        let tmp = tempfile::tempdir().unwrap();
        let ctx = dummy_ctx(&cfg, tmp.path());

        // Root `:` lists tools.
        let root = compute_completion(&[":know".into()], 0, 5, &ctx);
        assert_eq!(root.mode, PromptMode::ToolLocal);
        assert!(root.candidates.iter().any(|c| c.label == ":knowledge"));

        // `::` marks +CTX.
        let ctx_root = compute_completion(&["::git".into()], 0, 5, &ctx);
        assert_eq!(ctx_root.mode, PromptMode::ToolContext);
        assert_eq!(ctx_root.candidates[0].label, "::git");
        assert_eq!(ctx_root.candidates[0].kind, CandidateKind::ToolCtx);

        // Colon subaction `:knowledge:qu`
        let sub_colon = compute_completion(&[":knowledge:qu".into()], 0, 13, &ctx);
        assert_eq!(sub_colon.candidates[0].label, ":knowledge:query");

        // Space subaction `:knowledge `
        let sub_space = compute_completion(&[":knowledge ".into()], 0, 11, &ctx);
        assert!(sub_space.candidates.iter().any(|c| c.label == "query"));
        assert!(sub_space.signature.is_some());

        // Enum value completion `:knowledge query kind=`
        let kind_vals = compute_completion(&[":knowledge query kind=".into()], 0, 22, &ctx);
        let labels: Vec<&str> = kind_vals
            .candidates
            .iter()
            .map(|c| c.label.as_str())
            .collect();
        assert!(labels.contains(&"note"), "{labels:?}");
        assert!(labels.contains(&"lesson"), "{labels:?}");
        assert!(labels.contains(&"doc"), "{labels:?}");
    }

    #[test]
    fn skill_completion_offers_triggers_typed_args_and_collapses_on_prose() {
        let mut cfg = Config::default();
        cfg.skills.push(SkillDefinition {
            name: "deploy".into(),
            description: "Deploy release".into(),
            command: "deploy".into(),
            args: vec![SkillArgDef {
                name: "env".into(),
                arg_type: SkillArgType::Enum,
                required: true,
                default: None,
                choices: vec!["staging".into(), "prod".into()],
                description: "Target environment".into(),
            }],
            steps: vec![
                SkillStep {
                    label: "build".into(),
                    skill: "coder".into(),
                    model: None,
                    gate_model: None,
                    context: crate::skills::StepContext::Shared,
                    args: String::new(),
                    gate: crate::skills::Gate::Always,
                    loop_to: None,
                },
                SkillStep {
                    label: "verify".into(),
                    skill: "review".into(),
                    model: None,
                    gate_model: None,
                    context: crate::skills::StepContext::Shared,
                    args: String::new(),
                    gate: crate::skills::Gate::Always,
                    loop_to: None,
                },
            ],
            ..Default::default()
        });
        let tmp = tempfile::tempdir().unwrap();
        let ctx = dummy_ctx(&cfg, tmp.path());

        let trig = compute_completion(&["@dep".into()], 0, 4, &ctx);
        assert_eq!(trig.candidates[0].label, "@deploy");
        assert_eq!(trig.candidates[0].kind, CandidateKind::MultiStepSkill);
        assert!(
            trig.candidates[0]
                .detail
                .as_deref()
                .is_some_and(|d| d.contains("build → verify"))
        );

        let args = compute_completion(&["@deploy ".into()], 0, 8, &ctx);
        assert_eq!(args.candidates[0].label, "env=");

        let vals = compute_completion(&["@deploy env=st".into()], 0, 14, &ctx);
        assert_eq!(vals.candidates[0].label, "staging");
        assert_eq!(vals.candidates[0].insert_text, "env=staging");

        // Free prose collapses candidates while preserving signature help.
        let prose = compute_completion(&["@deploy env=prod ship it".into()], 0, 24, &ctx);
        assert!(prose.candidates.is_empty());
        assert!(prose.signature.is_some());
    }

    #[test]
    fn inline_media_completion_works_mid_sentence_and_ignores_markdown_headings() {
        let cfg = Config::default();
        let tmp = tempfile::tempdir().unwrap();
        let imgs = vec![ImageAttachment {
            id: 1,
            path: PathBuf::from("/tmp/a.png"),
            name: "a.png".into(),
            kind: ImageKind::Paste,
            mime: "image/png".into(),
            dimensions: (1200, 1600),
            size_kb: 42,
            parent_id: None,
            is_external: false,
            content_hash: "abc".into(),
            queued_for_prompt: true,
            sent: false,
            pinned: false,
        }];
        let vids = vec![VideoAttachment {
            id: 2,
            path: PathBuf::from("/tmp/clip.mp4"),
            name: "clip.mp4".into(),
            kind: VideoKind::Attached,
            parent_id: None,
            meta: VideoMetadata {
                width: Some(1920),
                height: Some(1080),
                fps: Some(24.0),
                duration: Some(4.0),
                ..Default::default()
            },
            queued_for_prompt: false,
            sent: false,
        }];
        let audios = vec![AudioAttachment {
            id: 3,
            path: PathBuf::from("/tmp/track.flac"),
            name: "track.flac".into(),
            kind: crate::audio_registry::AudioKind::Attached,
            parent_id: None,
            meta: crate::audio_registry::AudioMetadata {
                duration: Some(15.0),
                sample_rate: Some(48_000),
                channels: Some(2),
                codec: Some("flac".into()),
                bit_rate: None,
            },
            queued_for_prompt: false,
            sent: false,
        }];
        let files = vec![
            FileAttachment {
                id: 1,
                path: PathBuf::from("/tmp/notes.md"),
                name: "notes.md".into(),
                is_dir: false,
                size_bytes: 512,
                line_count: Some(12),
                is_binary: false,
                inline_pinned: false,
                pinned_at: String::new(),
            },
            FileAttachment {
                id: 1,
                path: PathBuf::from("/tmp/docs"),
                name: "docs".into(),
                is_dir: true,
                size_bytes: 0,
                line_count: None,
                is_binary: false,
                inline_pinned: false,
                pinned_at: String::new(),
            },
        ];
        let ctx = CompletionContext {
            config: &cfg,
            attachments: &imgs,
            video_attachments: &vids,
            audio_attachments: &audios,
            file_attachments: &files,
            pinned_pages: &[],
            background_tasks: &[],
            prompt_history: &[],
            workspace_root: tmp.path(),
        };

        let img_snap = compute_completion(&["Compare i#".into()], 0, 10, &ctx);
        assert_eq!(img_snap.candidates.len(), 1);
        assert_eq!(img_snap.candidates[0].label, "i#1");
        assert_eq!(img_snap.replace_start_col, 8);

        let vid_snap = compute_completion(&["Trim v#".into()], 0, 7, &ctx);
        assert_eq!(vid_snap.candidates.len(), 1);
        assert_eq!(vid_snap.candidates[0].label, "v#2");
        assert_eq!(vid_snap.replace_start_col, 5);

        let aud_snap = compute_completion(&["Cover a#".into()], 0, 8, &ctx);
        assert_eq!(aud_snap.candidates.len(), 1);
        assert_eq!(aud_snap.candidates[0].label, "a#3");
        assert_eq!(aud_snap.replace_start_col, 6);

        let file_snap = compute_completion(&["Read f#".into()], 0, 7, &ctx);
        assert_eq!(file_snap.candidates.len(), 1);
        assert_eq!(file_snap.candidates[0].label, "f#1");
        assert_eq!(file_snap.replace_start_col, 5);

        let dir_snap = compute_completion(&["Search d#".into()], 0, 9, &ctx);
        assert_eq!(dir_snap.candidates.len(), 1);
        assert_eq!(dir_snap.candidates[0].label, "d#1");
        assert_eq!(dir_snap.replace_start_col, 7);

        // Bare `#1` and `#heading` do NOT trigger image completion (hard cutover to `i#`).
        assert!(
            compute_completion(&["Fix #1".into()], 0, 6, &ctx)
                .candidates
                .is_empty()
        );
        assert!(
            compute_completion(&["#heading".into()], 0, 8, &ctx)
                .candidates
                .is_empty()
        );
    }

    #[test]
    fn cd_completes_directories_only() {
        let cfg = Config::default();
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir(tmp.path().join("alpha")).unwrap();
        std::fs::write(tmp.path().join("alpha.txt"), "hi").unwrap();
        let ctx = dummy_ctx(&cfg, tmp.path());

        let snap = compute_completion(&["/cd al".into()], 0, 6, &ctx);
        assert_eq!(snap.candidates.len(), 1);
        assert_eq!(snap.candidates[0].label, "alpha/");
        assert!(!snap.candidates[0].append_space);
    }

    #[test]
    fn recency_weighted_ranking_promotes_recent_commands_and_tools() {
        let cfg = Config::default();
        let tmp = tempfile::tempdir().unwrap();
        let history = vec![
            "/videos".into(),
            ":git status".into(),
            "/tools +cargo".into(),
        ];
        let ctx = CompletionContext {
            config: &cfg,
            attachments: &[],
            video_attachments: &[],
            audio_attachments: &[],
            file_attachments: &[],
            pinned_pages: &[],
            background_tasks: &[],
            prompt_history: &history,
            workspace_root: tmp.path(),
        };

        // Empty `/` query floats most-recently used `/tools` to #1 and `/videos` to #2.
        let cmds = compute_completion(&["/".into()], 0, 1, &ctx);
        assert_eq!(cmds.candidates[0].label, "/tools");
        assert_eq!(cmds.candidates[1].label, "/videos");

        // Empty `:` query floats recently used `:git` to #1 (and `::git` too).
        let tools = compute_completion(&[":".into()], 0, 1, &ctx);
        assert_eq!(tools.candidates[0].label, ":git");
        let ctx_tools = compute_completion(&["::".into()], 0, 2, &ctx);
        assert_eq!(ctx_tools.candidates[0].label, "::git");
    }

    #[test]
    fn history_ghost_suffix_and_word_step_work_like_fish() {
        let history = vec![
            "explain how rust traits work".into(),
            "multiline\nprompt".into(),
            "explain how tokio runtime schedules tasks".into(),
        ];

        // Most recent single-line match wins when cursor is at end-of-line.
        let ghost = history_ghost_suffix(&["explain how ".into()], 0, 12, &history);
        assert_eq!(ghost.as_deref(), Some("tokio runtime schedules tasks"));

        // Cursor not at end-of-line suppresses ghost.
        assert_eq!(
            history_ghost_suffix(&["explain how ".into()], 0, 5, &history),
            None
        );

        // Multi-line entries are skipped.
        assert_eq!(
            history_ghost_suffix(&["multi".into()], 0, 5, &history),
            None
        );

        // Word-by-word extraction.
        assert_eq!(next_ghost_word("tokio runtime schedules"), "tokio");
        assert_eq!(next_ghost_word(" runtime schedules"), " runtime");
        assert_eq!(next_ghost_word("single"), "single");
    }
}
