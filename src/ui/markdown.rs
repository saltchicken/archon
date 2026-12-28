use super::{LinkTarget, theme};
use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use textwrap::core::display_width;

/// A clickable link region on a single rendered line within a markdown block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LineLink {
    /// 0-based line index within the rendered block.
    pub line_idx: usize,
    /// Display-width column range `[start, end)` on that line.
    pub x_range: std::ops::Range<usize>,
    pub target: LinkTarget,
}

/// Kind of local media file eligible for inline TUI preview rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InlineMediaKind {
    Image,
    Video,
}

/// A local raster image or video reference detected on a rendered markdown line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LineMedia {
    /// 0-based line index within the rendered block (anchored to the last
    /// wrapped line of the path occurrence so wrapped paths are neither split
    /// nor duplicated).
    pub line_idx: usize,
    /// Raw path string extracted from the text (may be relative or `~/...`).
    pub raw_path: String,
    /// Whether this reference is a raster image or a video contact-sheet target.
    pub kind: InlineMediaKind,
}

/// Rendered markdown lines paired with their cached clickable URL/video link
/// regions and detected local inline media references.
#[derive(Default, Clone)]
pub(crate) struct RenderedMarkdown {
    pub(super) lines: Vec<Line<'static>>,
    pub(super) links: Vec<LineLink>,
    pub(super) media: Vec<LineMedia>,
}

impl RenderedMarkdown {
    pub(super) fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

#[derive(Clone, Debug)]
struct StyledSegment {
    span: Span<'static>,
    link: Option<LinkTarget>,
    media: Option<(InlineMediaKind, String)>,
}

impl StyledSegment {
    fn plain(span: Span<'static>) -> Self {
        Self {
            span,
            link: None,
            media: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ColAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone)]
enum ListMarker {
    Bullet {
        depth: usize,
    },
    Ordered {
        number: String,
        delim: char,
        depth: usize,
    },
    Task {
        checked: bool,
        depth: usize,
        ordered: Option<(String, char)>,
    },
}

enum WrappedLine {
    CodeFence(String),
    CodeLine(String),
    TableBorder(String),
    TableRow(Vec<StyledSegment>),
    Header {
        level: usize,
        spans: Vec<StyledSegment>,
    },
    ListItem {
        indent: usize,
        marker: ListMarker,
        spans: Vec<StyledSegment>,
    },
    ListContinuation {
        indent: usize,
        spans: Vec<StyledSegment>,
    },
    Blockquote {
        indent: usize,
        depth: usize,
        content: Box<WrappedLine>,
    },
    Plain(Vec<StyledSegment>),
}

enum ParsedListKind {
    Bullet,
    Ordered {
        number: String,
        delim: char,
    },
    Task {
        checked: bool,
        ordered: Option<(String, char)>,
    },
}

fn is_table_line(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') || (t.ends_with('|') && t.contains('|'))
}

fn parse_table_cells(line: &str) -> Vec<String> {
    let s = line.trim();
    let s = s.strip_prefix('|').unwrap_or(s);
    let s = s.strip_suffix('|').unwrap_or(s);

    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'|') {
            cur.push(chars.next().unwrap_or('|'));
        } else if c == '|' {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

fn parse_separator_row(cells: &[String]) -> Option<Vec<ColAlign>> {
    if cells.is_empty() {
        return None;
    }
    cells
        .iter()
        .map(|cell| {
            let t = cell.trim();
            let core = t.trim_matches(':');
            if core.is_empty() || !core.chars().all(|c| c == '-') {
                return None;
            }
            Some(match (t.starts_with(':'), t.ends_with(':')) {
                (true, true) => ColAlign::Center,
                (false, true) => ColAlign::Right,
                _ => ColAlign::Left,
            })
        })
        .collect()
}

#[derive(Clone, Debug)]
enum InlineTokenKind {
    Text(String),
    Code(String),
    Delim {
        ch: char,
        count: usize,
        orig_count: usize,
        can_open: bool,
        can_close: bool,
    },
}

#[derive(Clone, Debug)]
struct InlineToken {
    kind: InlineTokenKind,
    modifiers: Modifier,
}

fn find_closing_backticks(s: &str, tick_count: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run_start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            if i - run_start == tick_count {
                return Some(run_start);
            }
        } else {
            i += 1;
        }
    }
    None
}

fn is_markdown_punct(c: char) -> bool {
    c.is_ascii_punctuation() || (!c.is_alphanumeric() && !c.is_whitespace())
}

fn tokenize_inline_markdown(text: &str) -> Vec<InlineToken> {
    let bytes = text.as_bytes();
    let protected_links: Vec<(usize, usize)> = find_link_ranges(text)
        .into_iter()
        .map(|(s, e, _)| (s, e))
        .collect();
    let mut pos = 0usize;
    let mut text_start = 0usize;
    let mut tokens = Vec::new();

    let flush_text = |tokens: &mut Vec<InlineToken>, start: usize, end: usize| {
        if start < end {
            tokens.push(InlineToken {
                kind: InlineTokenKind::Text(text[start..end].to_string()),
                modifiers: Modifier::empty(),
            });
        }
    };

    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'\\'
            && pos + 1 < bytes.len()
            && matches!(bytes[pos + 1], b'*' | b'_' | b'~' | b'`' | b'\\')
        {
            flush_text(&mut tokens, text_start, pos);
            tokens.push(InlineToken {
                kind: InlineTokenKind::Text(text[pos + 1..pos + 2].to_string()),
                modifiers: Modifier::empty(),
            });
            pos += 2;
            text_start = pos;
            continue;
        }

        if b == b'`' {
            let mut tick_count = 0usize;
            while pos + tick_count < bytes.len() && bytes[pos + tick_count] == b'`' {
                tick_count += 1;
            }
            let after_open = pos + tick_count;
            if let Some(rel_close) = find_closing_backticks(&text[after_open..], tick_count) {
                flush_text(&mut tokens, text_start, pos);
                let raw_inner = &text[after_open..after_open + rel_close];
                let inner = if raw_inner.len() >= 2
                    && raw_inner.starts_with(' ')
                    && raw_inner.ends_with(' ')
                    && raw_inner.bytes().any(|b| b != b' ')
                {
                    &raw_inner[1..raw_inner.len() - 1]
                } else {
                    raw_inner
                };
                let end_pos = after_open + rel_close + tick_count;
                tokens.push(InlineToken {
                    kind: InlineTokenKind::Code(inner.to_string()),
                    modifiers: Modifier::empty(),
                });
                pos = end_pos;
                text_start = pos;
            } else {
                pos = after_open;
            }
            continue;
        }

        if matches!(b, b'*' | b'_' | b'~') {
            if protected_links.iter().any(|&(s, e)| pos > s && pos < e) {
                pos += 1;
                continue;
            }
            flush_text(&mut tokens, text_start, pos);
            let ch = b as char;
            let mut count = 0usize;
            while pos + count < bytes.len() && bytes[pos + count] == b {
                count += 1;
            }
            let end_pos = pos + count;
            let prev_char = text[..pos].chars().next_back();
            let next_char = text[end_pos..].chars().next();

            let prev_ws = prev_char.is_none_or(char::is_whitespace);
            let next_ws = next_char.is_none_or(char::is_whitespace);
            let prev_punct = prev_char.is_some_and(is_markdown_punct);
            let next_punct = next_char.is_some_and(is_markdown_punct);

            let left_flanking = !next_ws && (!next_punct || prev_ws || prev_punct);
            let right_flanking = !prev_ws && (!prev_punct || next_ws || next_punct);

            let is_glob_slash =
                ch == '*' && prev_char == Some('/') && matches!(next_char, Some('/' | '.'));

            let (can_open, can_close) = if is_glob_slash {
                (false, false)
            } else {
                match ch {
                    '*' => (left_flanking, right_flanking),
                    '_' => (
                        left_flanking && (!right_flanking || prev_punct),
                        right_flanking && (!left_flanking || next_punct),
                    ),
                    '~' => (left_flanking && count == 2, right_flanking && count == 2),
                    _ => (false, false),
                }
            };

            tokens.push(InlineToken {
                kind: InlineTokenKind::Delim {
                    ch,
                    count,
                    orig_count: count,
                    can_open,
                    can_close,
                },
                modifiers: Modifier::empty(),
            });
            pos = end_pos;
            text_start = pos;
            continue;
        }

        pos += text[pos..].chars().next().map_or(1, char::len_utf8);
    }

    flush_text(&mut tokens, text_start, text.len());
    tokens
}

fn push_merged_span(target: &mut Vec<Span<'static>>, text: &str, style: Style) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = target.last_mut()
        && last.style == style
    {
        last.content.to_mut().push_str(text);
    } else {
        target.push(Span::styled(text.to_string(), style));
    }
}

fn push_merged_segment(
    target: &mut Vec<StyledSegment>,
    text: &str,
    style: Style,
    link: Option<&LinkTarget>,
    media: Option<(InlineMediaKind, &str)>,
) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = target.last_mut()
        && last.span.style == style
        && last.link.as_ref() == link
        && last.media.as_ref().map(|(k, p)| (*k, p.as_str())) == media
    {
        last.span.content.to_mut().push_str(text);
    } else {
        target.push(StyledSegment {
            span: Span::styled(text.to_string(), style),
            link: link.cloned(),
            media: media.map(|(k, p)| (k, p.to_string())),
        });
    }
}

/// The kind of reference detected in inline text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LinkKind {
    Url,
    Image,
    Video,
    Audio,
}

/// True if `t` looks like a local media file reference ending in one of `exts`
/// (case-insensitive ASCII) with a real alphanumeric filename stem and no globs.
fn is_media_ref(t: &str, exts: &[&str]) -> bool {
    let Some(&ext) = exts.iter().find(|&&ext| {
        t.len() > ext.len()
            && t.as_bytes()[t.len() - ext.len()..].eq_ignore_ascii_case(ext.as_bytes())
    }) else {
        return false;
    };
    let stem = &t[..t.len() - ext.len()];
    let filename_stem = stem.rsplit('/').next().unwrap_or(stem);
    !stem.contains('*') && filename_stem.chars().any(char::is_alphanumeric)
}

/// True if `t` looks like a local raster image file reference (a path or bare
/// filename ending in a known raster image extension with a real filename stem).
fn is_image_ref(t: &str) -> bool {
    const EXTS: [&str; 6] = [".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"];
    is_media_ref(t, &EXTS)
}

/// True if `t` looks like a local video file reference (a path or bare filename
/// ending in a known video extension with a real filename stem).
fn is_video_ref(t: &str) -> bool {
    const EXTS: [&str; 5] = [".mp4", ".mov", ".webm", ".m4v", ".mkv"];
    is_media_ref(t, &EXTS)
}

/// True if `t` looks like a local audio file reference (a path or bare filename
/// ending in a known audio extension with a real filename stem).
fn is_audio_ref(t: &str) -> bool {
    const EXTS: [&str; 7] = [".flac", ".mp3", ".opus", ".wav", ".ogg", ".m4a", ".aac"];
    is_media_ref(t, &EXTS)
}

/// Find the earliest occurrence of `needle` inside `haystack` where the byte
/// immediately preceding the match (if any) satisfies `boundary_ok`.
fn find_with_boundary<F>(haystack: &str, needle: &str, boundary_ok: F) -> Option<usize>
where
    F: Fn(char) -> bool,
{
    let mut search_from = 0usize;
    while let Some(rel) = haystack[search_from..].find(needle) {
        let pos = search_from + rel;
        let ok = pos == 0
            || haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(&boundary_ok);
        if ok {
            return Some(pos);
        }
        search_from = pos + needle.len();
    }
    None
}

/// Locate an embedded URL (`http://`, `https://`, or `www.`) inside a single
/// whitespace-delimited token, returning its byte range relative to the token.
/// Picks the earliest matching scheme, trims unmatched trailing punctuation,
/// and requires a plausible host after the scheme/prefix.
fn find_url_in_token(token: &str) -> Option<(usize, usize)> {
    let lower = token.to_ascii_lowercase();
    let http_cand =
        find_with_boundary(&lower, "http://", |c| !c.is_alphanumeric()).map(|p| (p, 7usize, false));
    let https_cand = find_with_boundary(&lower, "https://", |c| !c.is_alphanumeric())
        .map(|p| (p, 8usize, false));
    let www_cand = find_with_boundary(&lower, "www.", |c| {
        !c.is_alphanumeric() && c != '.' && c != '_'
    })
    .map(|p| (p, 4usize, true));

    let (scheme_pos, prefix_len, is_www) = [http_cand, https_cand, www_cand]
        .into_iter()
        .flatten()
        .min_by_key(|&(pos, _, _)| pos)?;

    let mut end = token.len();
    while end > scheme_pos {
        let last = token.as_bytes()[end - 1];
        let strip = match last {
            b'"' | b'\'' | b'`' | b';' | b',' | b':' | b'!' | b'?' | b'}' | b'.' | b'*' | b'~' => {
                true
            }
            b')' => {
                let slice = &token[scheme_pos..end];
                slice.bytes().filter(|&b| b == b')').count()
                    > slice.bytes().filter(|&b| b == b'(').count()
            }
            b']' => {
                let slice = &token[scheme_pos..end];
                slice.bytes().filter(|&b| b == b']').count()
                    > slice.bytes().filter(|&b| b == b'[').count()
            }
            _ => false,
        };
        if !strip {
            break;
        }
        end -= 1;
    }

    if end <= scheme_pos + prefix_len {
        return None;
    }
    let host_and_rest = &token[scheme_pos + prefix_len..end];
    if !host_and_rest
        .chars()
        .next()
        .is_some_and(|c| c.is_alphanumeric() || c == '[')
    {
        return None;
    }
    if is_www {
        let host = host_and_rest
            .split(['/', '?', '#'])
            .next()
            .unwrap_or(host_and_rest);
        if !host.contains('.') || host.ends_with('.') {
            return None;
        }
    }
    Some((scheme_pos, end))
}

/// Locate a local media file reference matching `pred` inside a single
/// whitespace-delimited token, trimming markdown link prefixes (`[label](path)`),
/// surrounding quotes, brackets, emphasis delimiters, and trailing sentence
/// punctuation so the returned range is the clean path.
fn find_media_in_token(token: &str, pred: impl Fn(&str) -> bool) -> Option<(usize, usize)> {
    // Handle inline markdown image/link syntax such as `![alt](shot.png)`,
    // `[clip](a/b.mp4)`, or the tail token of `[watch video](a/b.mp4)`.
    let mut start = if let Some(idx) = token.find("](") {
        idx + 2
    } else {
        0
    };

    while start < token.len() {
        let rest = &token.as_bytes()[start..];
        // Consume `~~` strikethrough markers, but preserve a leading `~/` home-dir prefix.
        if rest.starts_with(b"~~") {
            start += 2;
        } else if rest.starts_with(b"~/") {
            break;
        } else if matches!(
            rest[0],
            b'"' | b'\'' | b'`' | b'(' | b'[' | b'{' | b'*' | b'~'
        ) {
            start += 1;
        } else {
            break;
        }
    }

    let mut end = token.len();
    while end > start
        && matches!(
            token.as_bytes()[end - 1],
            b'"' | b'\''
                | b'`'
                | b'.'
                | b','
                | b';'
                | b':'
                | b'!'
                | b'?'
                | b')'
                | b']'
                | b'}'
                | b'*'
                | b'~'
        )
    {
        end -= 1;
    }

    (end > start && pred(&token[start..end])).then_some((start, end))
}

/// Find clickable references (URLs, local image refs, and local video file
/// refs) in inline text, returning sorted non-overlapping `(start, end, kind)`
/// byte ranges. Runs on prose and inline code spans (never on fenced code
/// blocks, diffs, or raw tool parameter lines).
fn find_link_ranges(text: &str) -> Vec<(usize, usize, LinkKind)> {
    let mut tokens: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for (i, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if i > start {
                tokens.push((start, i));
            }
            start = i + ch.len_utf8();
        }
    }
    if start < text.len() {
        tokens.push((start, text.len()));
    }

    let mut ranges = Vec::new();
    for (s, e) in tokens {
        let token = &text[s..e];
        if let Some((rel_s, rel_e)) = find_url_in_token(token) {
            ranges.push((s + rel_s, s + rel_e, LinkKind::Url));
        } else if let Some((rel_s, rel_e)) = find_media_in_token(token, is_image_ref) {
            ranges.push((s + rel_s, s + rel_e, LinkKind::Image));
        } else if let Some((rel_s, rel_e)) = find_media_in_token(token, is_video_ref) {
            ranges.push((s + rel_s, s + rel_e, LinkKind::Video));
        } else if let Some((rel_s, rel_e)) = find_media_in_token(token, is_audio_ref) {
            ranges.push((s + rel_s, s + rel_e, LinkKind::Audio));
        }
    }
    ranges
}

/// Extract all local raster image path candidates from prose lines of `text`,
/// skipping fenced code blocks, diff hunks, and `Parameters:` blocks.
pub(super) fn extract_image_refs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut in_params = false;
    let mut in_diff_hunk = false;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if let Some((f_ch, f_len)) = fence {
            if is_closing_fence(raw_line, f_ch, f_len) {
                fence = None;
            }
            continue;
        }
        if let Some((f_ch, f_len, _)) = parse_opening_fence(raw_line) {
            fence = Some((f_ch, f_len));
            in_params = false;
            in_diff_hunk = false;
            continue;
        }
        if is_diff_hunk_header(raw_line) {
            in_diff_hunk = true;
            in_params = false;
            continue;
        }
        if in_diff_hunk {
            if is_diff_body_line(raw_line) {
                continue;
            }
            in_diff_hunk = false;
        }
        if trimmed.is_empty() {
            in_params = false;
            continue;
        }
        if trimmed == "Parameters:" {
            in_params = true;
            continue;
        }
        if in_params {
            continue;
        }
        for (s, e, kind) in find_link_ranges(raw_line) {
            if kind == LinkKind::Image {
                out.push(raw_line[s..e].to_string());
            }
        }
    }
    out
}

/// Re-style URL and local video substrings in an already-built span sequence
/// and attach clickable [`LinkTarget`]s (for URLs and local video files) or
/// embedded image paths (for local raster images) to each matching segment so
/// targets survive line wrapping.
fn restyle_links(spans: Vec<Span<'static>>) -> Vec<StyledSegment> {
    let full: String = spans.iter().map(|s| s.content.as_ref()).collect();
    let ranges = find_link_ranges(&full);
    if ranges.is_empty() {
        return spans.into_iter().map(StyledSegment::plain).collect();
    }

    let mut out: Vec<StyledSegment> = Vec::new();
    let mut offset = 0usize;
    for span in spans {
        let len = span.content.len();
        let span_start = offset;
        let span_end = offset + len;
        offset = span_end;

        let overlapping: Vec<(usize, usize, LinkKind, &str)> = ranges
            .iter()
            .filter(|(s, e, _)| *s < span_end && *e > span_start)
            .map(|(s, e, k)| ((*s).max(span_start), (*e).min(span_end), *k, &full[*s..*e]))
            .collect();

        if overlapping.is_empty() {
            push_merged_segment(&mut out, span.content.as_ref(), span.style, None, None);
            continue;
        }

        let mut cursor = span_start;
        for (s, e, kind, full_target) in overlapping {
            if s > cursor {
                push_merged_segment(&mut out, &full[cursor..s], span.style, None, None);
            }
            match kind {
                LinkKind::Url => {
                    let link_style = span
                        .style
                        .fg(theme::HYPERLINK)
                        .add_modifier(Modifier::UNDERLINED);
                    let target = LinkTarget::Url(full_target.to_string());
                    push_merged_segment(&mut out, &full[s..e], link_style, Some(&target), None);
                }
                LinkKind::Video => {
                    // Local video files remain clickable links that open in the OS
                    // default handler (e.g. mpv) AND schedule an inline contact-sheet
                    // frame-grid preview beneath the line.
                    let link_style = span
                        .style
                        .fg(theme::HYPERLINK)
                        .add_modifier(Modifier::UNDERLINED);
                    let target = LinkTarget::LocalFile(full_target.to_string());
                    push_merged_segment(
                        &mut out,
                        &full[s..e],
                        link_style,
                        Some(&target),
                        Some((InlineMediaKind::Video, full_target)),
                    );
                }
                LinkKind::Audio => {
                    // Local audio files are clickable links that open in the OS
                    // default audio handler without emitting an inline visual grid.
                    let link_style = span
                        .style
                        .fg(theme::HYPERLINK)
                        .add_modifier(Modifier::UNDERLINED);
                    let target = LinkTarget::LocalFile(full_target.to_string());
                    push_merged_segment(&mut out, &full[s..e], link_style, Some(&target), None);
                }
                LinkKind::Image => {
                    // Local raster images are embedded inline in the conversation
                    // window rather than treated as clickable external-viewer links.
                    push_merged_segment(
                        &mut out,
                        &full[s..e],
                        span.style,
                        None,
                        Some((InlineMediaKind::Image, full_target)),
                    );
                }
            }
            cursor = e;
        }
        if cursor < span_end {
            push_merged_segment(&mut out, &full[cursor..span_end], span.style, None, None);
        }
    }
    out
}

fn parse_inline_spans(text: &str, base_style: Style) -> Vec<StyledSegment> {
    let mut tokens = tokenize_inline_markdown(text);

    let mut closer_idx = 0usize;
    while closer_idx < tokens.len() {
        let (ch, closer_count, closer_orig, closer_can_open, closer_can_close) =
            match tokens[closer_idx].kind {
                InlineTokenKind::Delim {
                    ch,
                    count,
                    orig_count,
                    can_open,
                    can_close,
                } if can_close && count > 0 => (ch, count, orig_count, can_open, can_close),
                _ => {
                    closer_idx += 1;
                    continue;
                }
            };

        let mut found_opener = None;
        for opener_idx in (0..closer_idx).rev() {
            if let InlineTokenKind::Delim {
                ch: o_ch,
                count: o_count,
                orig_count: o_orig,
                can_open: o_can_open,
                can_close: o_can_close,
            } = tokens[opener_idx].kind
            {
                if o_ch != ch || !o_can_open || o_count == 0 {
                    continue;
                }
                if ch == '~' {
                    if o_count >= 2 && closer_count >= 2 {
                        found_opener = Some(opener_idx);
                        break;
                    }
                    continue;
                }
                if ((o_can_open && o_can_close) || (closer_can_open && closer_can_close))
                    && (o_orig + closer_orig) % 3 == 0
                    && !(o_orig % 3 == 0 && closer_orig % 3 == 0)
                {
                    continue;
                }
                found_opener = Some(opener_idx);
                break;
            }
        }

        let Some(opener_idx) = found_opener else {
            closer_idx += 1;
            continue;
        };

        let o_count = match tokens[opener_idx].kind {
            InlineTokenKind::Delim { count, .. } => count,
            _ => unreachable!(),
        };

        let (use_delims, modifier) = if ch == '~' {
            (2, Modifier::CROSSED_OUT)
        } else if o_count >= 2 && closer_count >= 2 {
            (2, Modifier::BOLD)
        } else {
            (1, Modifier::ITALIC)
        };

        if let InlineTokenKind::Delim { count, .. } = &mut tokens[opener_idx].kind {
            *count -= use_delims;
        }
        if let InlineTokenKind::Delim { count, .. } = &mut tokens[closer_idx].kind {
            *count -= use_delims;
        }

        for token in &mut tokens[(opener_idx + 1)..closer_idx] {
            token.modifiers.insert(modifier);
            if let InlineTokenKind::Delim { can_open, .. } = &mut token.kind {
                *can_open = false;
            }
        }
    }

    let mut spans = Vec::new();
    for token in tokens {
        let style = base_style.add_modifier(token.modifiers);
        match token.kind {
            InlineTokenKind::Text(s) => push_merged_span(&mut spans, &s, style),
            InlineTokenKind::Code(s) => {
                push_merged_span(&mut spans, &s, style.fg(theme::MD_INLINE_CODE))
            }
            InlineTokenKind::Delim { ch, count, .. } if count > 0 => {
                push_merged_span(&mut spans, &ch.to_string().repeat(count), style);
            }
            InlineTokenKind::Delim { .. } => {}
        }
    }

    // Re-style detected links (URLs / image references) and attach full link
    // targets so wrapped lines preserve complete URLs and paths.
    restyle_links(spans)
}

pub(super) fn spans_display_width(spans: &[Span<'_>]) -> usize {
    spans
        .iter()
        .map(|s| display_width(s.content.as_ref()))
        .sum()
}

fn segments_display_width(segments: &[StyledSegment]) -> usize {
    segments
        .iter()
        .map(|s| display_width(s.span.content.as_ref()))
        .sum()
}

fn wrap_styled_segments(
    segments: Vec<StyledSegment>,
    width: usize,
    break_words: bool,
) -> Vec<Vec<StyledSegment>> {
    if segments.is_empty() || segments.iter().all(|s| s.span.content.is_empty()) {
        return vec![Vec::new()];
    }

    let mut pieces: Vec<(bool, Vec<StyledSegment>)> = Vec::new();
    let push_piece = |pieces: &mut Vec<(bool, Vec<StyledSegment>)>,
                      is_space: bool,
                      seg: &str,
                      style: Style,
                      link: Option<&LinkTarget>,
                      media: Option<(InlineMediaKind, &str)>| {
        if let Some((last_space, last_vec)) = pieces.last_mut()
            && *last_space == is_space
        {
            push_merged_segment(last_vec, seg, style, link, media);
        } else {
            let mut v = Vec::new();
            push_merged_segment(&mut v, seg, style, link, media);
            pieces.push((is_space, v));
        }
    };

    for segment in segments {
        let s = segment.span.content.as_ref();
        let style = segment.span.style;
        let link = segment.link.as_ref();
        let media = segment.media.as_ref().map(|(k, p)| (*k, p.as_str()));
        let mut start = 0usize;
        let mut cur_is_space: Option<bool> = None;

        for (idx, ch) in s.char_indices() {
            let is_space = ch == ' ';
            if let Some(prev_space) = cur_is_space {
                if prev_space != is_space {
                    push_piece(&mut pieces, prev_space, &s[start..idx], style, link, media);
                    start = idx;
                    cur_is_space = Some(is_space);
                }
            } else {
                cur_is_space = Some(is_space);
            }
        }

        if let Some(prev_space) = cur_is_space {
            push_piece(&mut pieces, prev_space, &s[start..], style, link, media);
        }
    }

    let max_width = width.max(1);
    let mut lines: Vec<Vec<StyledSegment>> = Vec::new();
    let mut cur_line: Vec<StyledSegment> = Vec::new();
    let mut cur_width = 0usize;
    let mut pending_space: Vec<StyledSegment> = Vec::new();

    for (is_space, piece_segs) in pieces {
        if is_space {
            if lines.is_empty() && cur_line.is_empty() {
                for sp in piece_segs {
                    let mut taken = String::new();
                    for ch in sp.span.content.chars() {
                        let mut buf = [0u8; 4];
                        let cw = display_width(ch.encode_utf8(&mut buf));
                        if cur_width + cw > max_width {
                            break;
                        }
                        taken.push(ch);
                        cur_width += cw;
                    }
                    push_merged_segment(
                        &mut cur_line,
                        &taken,
                        sp.span.style,
                        sp.link.as_ref(),
                        sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                    );
                }
            } else if !cur_line.is_empty() {
                for sp in piece_segs {
                    push_merged_segment(
                        &mut pending_space,
                        &sp.span.content,
                        sp.span.style,
                        sp.link.as_ref(),
                        sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                    );
                }
            }
            continue;
        }

        let word_width = segments_display_width(&piece_segs);
        let space_width = segments_display_width(&pending_space);

        if cur_width > 0 && cur_width + space_width + word_width <= max_width {
            for sp in pending_space.drain(..) {
                push_merged_segment(
                    &mut cur_line,
                    &sp.span.content,
                    sp.span.style,
                    sp.link.as_ref(),
                    sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                );
            }
            for sp in piece_segs {
                push_merged_segment(
                    &mut cur_line,
                    &sp.span.content,
                    sp.span.style,
                    sp.link.as_ref(),
                    sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                );
            }
            cur_width += space_width + word_width;
            continue;
        }

        pending_space.clear();
        if cur_width > 0 {
            lines.push(std::mem::take(&mut cur_line));
            cur_width = 0;
        }

        if word_width <= max_width || !break_words {
            for sp in piece_segs {
                push_merged_segment(
                    &mut cur_line,
                    &sp.span.content,
                    sp.span.style,
                    sp.link.as_ref(),
                    sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                );
            }
            cur_width = word_width;
        } else {
            for sp in piece_segs {
                let mut chunk = String::new();
                for ch in sp.span.content.chars() {
                    let mut buf = [0u8; 4];
                    let cw = display_width(ch.encode_utf8(&mut buf));
                    if cur_width + cw > max_width && cur_width > 0 {
                        push_merged_segment(
                            &mut cur_line,
                            &chunk,
                            sp.span.style,
                            sp.link.as_ref(),
                            sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                        );
                        chunk.clear();
                        lines.push(std::mem::take(&mut cur_line));
                        cur_width = 0;
                    }
                    chunk.push(ch);
                    cur_width += cw;
                }
                push_merged_segment(
                    &mut cur_line,
                    &chunk,
                    sp.span.style,
                    sp.link.as_ref(),
                    sp.media.as_ref().map(|(k, p)| (*k, p.as_str())),
                );
            }
        }
    }

    if !cur_line.is_empty() || lines.is_empty() {
        lines.push(cur_line);
    }
    lines
}

fn wrap_markdown_line(
    line: &str,
    base_style: Style,
    options: &textwrap::Options<'_>,
) -> Vec<Vec<StyledSegment>> {
    if line.is_empty() {
        vec![Vec::new()]
    } else {
        wrap_styled_segments(
            parse_inline_spans(line, base_style),
            options.width,
            options.break_words,
        )
    }
}

fn wrap_raw_line(
    line: &str,
    style: Style,
    options: &textwrap::Options<'_>,
) -> Vec<Vec<StyledSegment>> {
    if line.is_empty() {
        vec![Vec::new()]
    } else {
        wrap_styled_segments(
            vec![StyledSegment::plain(Span::styled(line.to_string(), style))],
            options.width,
            options.break_words,
        )
    }
}

fn draw_table_border(col_widths: &[usize], left: char, mid: char, right: char) -> String {
    let segments: Vec<String> = col_widths.iter().map(|&w| "─".repeat(w + 2)).collect();
    format!("{left}{}{right}", segments.join(&mid.to_string()))
}

fn format_markdown_table(raw_lines: &[String], available_width: usize) -> Option<Vec<WrappedLine>> {
    if raw_lines.len() < 2 {
        return None;
    }

    let parsed_rows: Vec<Vec<String>> = raw_lines.iter().map(|l| parse_table_cells(l)).collect();
    let mut aligns = parse_separator_row(&parsed_rows[1])?;
    let num_cols = parsed_rows.iter().map(Vec::len).max().filter(|&n| n > 0)?;
    aligns.resize(num_cols, ColAlign::Left);

    let row_style = |r_idx: usize| {
        if r_idx == 0 {
            Style::default()
                .fg(theme::MD_TABLE_HEADER)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        }
    };

    let styled_rows: Vec<Vec<Vec<StyledSegment>>> = parsed_rows
        .iter()
        .enumerate()
        .map(|(r_idx, row)| {
            if r_idx == 1 {
                return Vec::new();
            }
            let cell_style = row_style(r_idx);
            (0..num_cols)
                .map(|c_idx| {
                    let text = row.get(c_idx).map_or("", String::as_str);
                    parse_inline_spans(text, cell_style)
                })
                .collect()
        })
        .collect();

    let mut col_widths = vec![1usize; num_cols];
    for row in &styled_rows {
        for (c_idx, cell_spans) in row.iter().enumerate() {
            col_widths[c_idx] = col_widths[c_idx].max(segments_display_width(cell_spans));
        }
    }

    let overhead = 3 * num_cols + 1;
    if col_widths.iter().sum::<usize>() + overhead > available_width
        && available_width > overhead + num_cols
    {
        let target_sum = available_width - overhead;
        while col_widths.iter().sum::<usize>() > target_sum {
            let Some((max_idx, &max_val)) = col_widths.iter().enumerate().max_by_key(|&(_, &w)| w)
            else {
                break;
            };
            if max_val <= 3 {
                break;
            }
            col_widths[max_idx] -= 1;
        }
    }

    let border_style = Style::default().fg(theme::MD_TABLE_BORDER);
    let mut out = vec![WrappedLine::TableBorder(draw_table_border(
        &col_widths,
        '┌',
        '┬',
        '┐',
    ))];
    for (r_idx, row) in styled_rows.into_iter().enumerate() {
        if r_idx == 1 {
            out.push(WrappedLine::TableBorder(draw_table_border(
                &col_widths,
                '├',
                '┼',
                '┤',
            )));
            continue;
        }

        let cell_style = row_style(r_idx);

        let wrapped_cells: Vec<Vec<Vec<StyledSegment>>> = row
            .into_iter()
            .enumerate()
            .map(|(c_idx, cell_spans)| {
                wrap_styled_segments(cell_spans, col_widths[c_idx].max(1), true)
            })
            .collect();
        let max_sublines = wrapped_cells.iter().map(Vec::len).max().unwrap_or(1);

        for sub in 0..max_sublines {
            let mut spans = vec![StyledSegment::plain(Span::raw("  "))];
            for c_idx in 0..num_cols {
                spans.push(StyledSegment::plain(Span::styled("│", border_style)));
                let part = wrapped_cells[c_idx].get(sub);
                let part_width = part.map_or(0, |s| segments_display_width(s));
                let pad = col_widths[c_idx].saturating_sub(part_width);
                let (left_pad, right_pad) = match aligns[c_idx] {
                    ColAlign::Left => (1, 1 + pad),
                    ColAlign::Right => (1 + pad, 1),
                    ColAlign::Center => (1 + pad / 2, 1 + pad - pad / 2),
                };
                spans.push(StyledSegment::plain(Span::styled(
                    " ".repeat(left_pad),
                    cell_style,
                )));
                if let Some(part_spans) = part {
                    spans.extend(part_spans.iter().cloned());
                }
                spans.push(StyledSegment::plain(Span::styled(
                    " ".repeat(right_pad),
                    cell_style,
                )));
            }
            spans.push(StyledSegment::plain(Span::styled("│", border_style)));
            out.push(WrappedLine::TableRow(spans));
        }
    }

    out.push(WrappedLine::TableBorder(draw_table_border(
        &col_widths,
        '└',
        '┴',
        '┘',
    )));
    Some(out)
}

fn flush_table_buffer(
    table_buf: &mut Vec<String>,
    out: &mut Vec<WrappedLine>,
    options: &textwrap::Options<'_>,
    list_levels: &mut Vec<(usize, usize)>,
) {
    if table_buf.is_empty() {
        return;
    }
    if let Some(formatted) = format_markdown_table(table_buf, options.width) {
        list_levels.clear();
        out.extend(formatted);
    } else {
        list_levels.clear();
        for raw in table_buf.iter() {
            for part in wrap_markdown_line(raw, Style::default(), options) {
                out.push(WrappedLine::Plain(part));
            }
        }
    }
    table_buf.clear();
}

fn is_thematic_break(trimmed: &str) -> bool {
    let mut non_ws = trimmed.chars().filter(|c| !c.is_whitespace());
    let Some(first @ ('-' | '*' | '_')) = non_ws.next() else {
        return false;
    };
    let count = 1 + non_ws.filter(|&c| c == first).count();
    count >= 3 && trimmed.chars().all(|c| c == first || c.is_whitespace())
}

fn parse_task_prefix(content: &str) -> Option<(bool, &str)> {
    let bytes = content.as_bytes();
    if bytes.len() < 3 || bytes[0] != b'[' || bytes[2] != b']' {
        return None;
    }
    let checked = match bytes[1] {
        b' ' => false,
        b'x' | b'X' => true,
        _ => return None,
    };
    let rest = &content[3..];
    if rest.is_empty() {
        Some((checked, ""))
    } else if rest.starts_with(' ') {
        Some((checked, rest.trim_start_matches(' ')))
    } else {
        None
    }
}

fn parse_list_item(line: &str) -> Option<(usize, ParsedListKind, &str)> {
    let raw_indent = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[raw_indent..];
    if rest.is_empty() || is_thematic_break(rest) {
        return None;
    }

    let bytes = rest.as_bytes();
    if matches!(bytes[0], b'-' | b'*' | b'+') && bytes.get(1) == Some(&b' ') {
        let content = rest[1..].trim_start_matches(' ');
        if let Some((checked, task_text)) = parse_task_prefix(content) {
            return Some((
                raw_indent,
                ParsedListKind::Task {
                    checked,
                    ordered: None,
                },
                task_text,
            ));
        }
        return Some((raw_indent, ParsedListKind::Bullet, content));
    }

    let digit_count = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if (1..=9).contains(&digit_count)
        && let Some(&delim @ (b'.' | b')')) = bytes.get(digit_count)
        && bytes.get(digit_count + 1) == Some(&b' ')
    {
        let number = rest[..digit_count].to_string();
        let delim = delim as char;
        let content = rest[digit_count + 1..].trim_start_matches(' ');
        if let Some((checked, task_text)) = parse_task_prefix(content) {
            return Some((
                raw_indent,
                ParsedListKind::Task {
                    checked,
                    ordered: Some((number, delim)),
                },
                task_text,
            ));
        }
        return Some((
            raw_indent,
            ParsedListKind::Ordered { number, delim },
            content,
        ));
    }

    None
}

fn list_marker_width(marker: &ListMarker) -> usize {
    match marker {
        ListMarker::Bullet { .. } => 2,
        ListMarker::Ordered { number, .. } => number.len() + 2,
        ListMarker::Task { ordered, .. } => ordered.as_ref().map_or(0, |(n, _)| n.len() + 2) + 2,
    }
}

fn is_diff_hunk_header(line: &str) -> bool {
    line.starts_with("@@ ") && line[3..].contains(" @@")
}

fn is_diff_body_line(line: &str) -> bool {
    !line.is_empty()
        && line.starts_with([' ', '+', '-', '\\'])
        && !line.starts_with("--- ")
        && !line.starts_with("+++ ")
}

fn parse_blockquote(line: &str) -> Option<(usize, usize, &str)> {
    let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
    let mut rest = &line[leading_spaces..];
    let mut depth = 0usize;

    while let Some(after_gt) = rest.strip_prefix('>') {
        depth += 1;
        let one_space = after_gt.strip_prefix(' ').unwrap_or(after_gt);
        let trimmed = after_gt.trim_start_matches(' ');
        rest = if trimmed.starts_with('>') {
            trimmed
        } else {
            one_space
        };
    }

    (depth > 0).then_some((leading_spaces, depth, rest))
}

fn wrap_list_item_lines(
    raw_indent: usize,
    kind: ParsedListKind,
    item_text: &str,
    base_style: Style,
    list_levels: &mut Vec<(usize, usize)>,
    avail_width: usize,
    break_words: bool,
) -> Vec<(usize, Option<ListMarker>, Vec<StyledSegment>)> {
    while list_levels
        .last()
        .is_some_and(|&(top_indent, _)| top_indent > raw_indent)
    {
        list_levels.pop();
    }
    let depth = if let Some(&(top_indent, _)) = list_levels.last() {
        if raw_indent > top_indent {
            list_levels.len()
        } else {
            list_levels.len().saturating_sub(1)
        }
    } else {
        0
    };

    let marker = match kind {
        ParsedListKind::Bullet => ListMarker::Bullet { depth },
        ParsedListKind::Ordered { number, delim } => ListMarker::Ordered {
            number,
            delim,
            depth,
        },
        ParsedListKind::Task { checked, ordered } => ListMarker::Task {
            checked,
            depth,
            ordered,
        },
    };

    let max_indent = avail_width.saturating_sub(8);
    let visual_indent = (depth * 2).min(max_indent);
    let marker_width = list_marker_width(&marker);
    let hanging_indent = (visual_indent + marker_width).min(avail_width.saturating_sub(1));

    if list_levels
        .last()
        .is_none_or(|&(top_indent, _)| raw_indent > top_indent)
    {
        list_levels.push((raw_indent, hanging_indent));
    } else if let Some(top) = list_levels.last_mut() {
        top.1 = hanging_indent;
    }

    let text_width = avail_width.saturating_sub(hanging_indent).max(1);
    let item_opts = textwrap::Options::new(text_width).break_words(break_words);
    let mut wrapped = wrap_markdown_line(item_text, base_style, &item_opts).into_iter();
    let mut result = Vec::new();
    if let Some(first) = wrapped.next() {
        result.push((visual_indent, Some(marker), first));
    }
    for cont in wrapped {
        result.push((hanging_indent, None, cont));
    }
    result
}

fn header_text_style(level: usize) -> Style {
    match level {
        1 => Style::default()
            .fg(theme::MD_H1)
            .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
        2 => Style::default()
            .fg(theme::MD_H2)
            .add_modifier(Modifier::BOLD),
        3 => Style::default()
            .fg(theme::MD_H3)
            .add_modifier(Modifier::BOLD),
        _ => Style::default()
            .fg(theme::MD_H4)
            .add_modifier(Modifier::BOLD | Modifier::ITALIC),
    }
}

fn parse_opening_fence(line: &str) -> Option<(char, usize, &str)> {
    let trimmed = line.trim_start();
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.bytes().take_while(|&b| b == first as u8).count();
    if count < 3 {
        return None;
    }
    let rest = &trimmed[count..];
    if first == '`' && rest.contains('`') {
        return None;
    }
    Some((first, count, rest.trim()))
}

fn is_closing_fence(line: &str, fence_char: char, min_len: usize) -> bool {
    let trimmed = line.trim_start();
    let count = trimmed
        .bytes()
        .take_while(|&b| b == fence_char as u8)
        .count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

#[derive(Clone)]
struct MarkdownParserState {
    table_buf: Vec<String>,
    list_levels: Vec<(usize, usize)>,
    quote_list_levels: Vec<(usize, usize)>,
    last_quote_depth: Option<usize>,
    code_fence: Option<(char, usize)>,
    in_diff_hunk: bool,
    in_params_block: bool,
    in_code_block: bool,
    code_fence_width: usize,
    /// Whether to emit the clickable copy badge (󰆏) on opening code fences.
    /// On by default (interactive TUI); the headless CLI turns it off since the
    /// glyph has no handler there.
    show_copy_badge: bool,
}

impl Default for MarkdownParserState {
    fn default() -> Self {
        Self {
            table_buf: Vec::new(),
            list_levels: Vec::new(),
            quote_list_levels: Vec::new(),
            last_quote_depth: None,
            code_fence: None,
            in_diff_hunk: false,
            in_params_block: false,
            in_code_block: false,
            code_fence_width: 7,
            show_copy_badge: true,
        }
    }
}

fn parse_content_block_lines(
    line: &str,
    base_style: Style,
    list_levels: &mut Vec<(usize, usize)>,
    in_params_block: Option<&mut bool>,
    options: &textwrap::Options<'_>,
) -> Vec<WrappedLine> {
    if let Some((level, hdr_content)) = parse_markdown_header(line) {
        list_levels.clear();
        if let Some(p) = in_params_block {
            *p = false;
        }
        let hdr_opts = textwrap::Options::new(options.width.saturating_sub(6).max(1))
            .break_words(options.break_words);
        return wrap_markdown_line(hdr_content, header_text_style(level), &hdr_opts)
            .into_iter()
            .map(|spans| WrappedLine::Header { level, spans })
            .collect();
    }

    if let Some((raw_indent, kind, item_text)) = parse_list_item(line) {
        if let Some(p) = in_params_block {
            *p = false;
        }
        return wrap_list_item_lines(
            raw_indent,
            kind,
            item_text,
            base_style,
            list_levels,
            options.width,
            options.break_words,
        )
        .into_iter()
        .map(|(indent, maybe_marker, spans)| match maybe_marker {
            Some(marker) => WrappedLine::ListItem {
                indent,
                marker,
                spans,
            },
            None => WrappedLine::ListContinuation { indent, spans },
        })
        .collect();
    }

    if line.trim().is_empty() {
        if let Some(p) = in_params_block {
            *p = false;
        }
        return vec![WrappedLine::Plain(Vec::new())];
    }

    let trimmed = line.trim_start();
    let is_top_level = in_params_block.is_some();
    if let Some(in_params) = in_params_block {
        if trimmed == "Parameters:" {
            *in_params = true;
        }
        if *in_params {
            list_levels.clear();
            let style = if trimmed == "Parameters:" {
                Style::default()
                    .fg(theme::MD_TOOL_PARAM)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme::MD_TOOL_PARAM)
            };
            return wrap_raw_line(line, style, options)
                .into_iter()
                .map(WrappedLine::Plain)
                .collect();
        }
    }

    let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
    while list_levels
        .last()
        .is_some_and(|&(raw_indent, _)| raw_indent >= leading_spaces)
    {
        list_levels.pop();
    }
    if let Some(&(_, hanging_indent)) = list_levels.last() {
        let text_width = options.width.saturating_sub(hanging_indent).max(1);
        let cont_opts = textwrap::Options::new(text_width).break_words(options.break_words);
        return wrap_markdown_line(trimmed, base_style, &cont_opts)
            .into_iter()
            .map(|spans| WrappedLine::ListContinuation {
                indent: hanging_indent,
                spans,
            })
            .collect();
    }

    if is_top_level && trimmed.starts_with("⚙ ") {
        let style = Style::default()
            .fg(theme::MD_TOOL_PARAM)
            .add_modifier(Modifier::ITALIC);
        return wrap_raw_line(line, style, options)
            .into_iter()
            .map(WrappedLine::Plain)
            .collect();
    }

    wrap_markdown_line(line, base_style, options)
        .into_iter()
        .map(WrappedLine::Plain)
        .collect()
}

fn style_content_line(item: &WrappedLine) -> Vec<StyledSegment> {
    match item {
        WrappedLine::Header { level, spans } => style_markdown_header_inner(*level, spans),
        WrappedLine::ListItem {
            indent,
            marker,
            spans: item_spans,
        } => {
            let mut spans = Vec::new();
            if *indent > 0 {
                spans.push(StyledSegment::plain(Span::raw(" ".repeat(*indent))));
            }
            spans.extend(
                style_list_marker(marker)
                    .into_iter()
                    .map(StyledSegment::plain),
            );
            spans.extend(item_spans.iter().cloned());
            spans
        }
        WrappedLine::ListContinuation {
            indent,
            spans: cont_spans,
        } => {
            let mut spans = Vec::new();
            if *indent > 0 {
                spans.push(StyledSegment::plain(Span::raw(" ".repeat(*indent))));
            }
            spans.extend(cont_spans.iter().cloned());
            spans
        }
        WrappedLine::Plain(line_spans) => line_spans.clone(),
        _ => Vec::new(),
    }
}

impl MarkdownParserState {
    fn feed_line(
        &mut self,
        line: &str,
        options: &textwrap::Options<'_>,
        out: &mut Vec<WrappedLine>,
    ) {
        let quote_style = Style::default()
            .fg(theme::MD_QUOTE_TEXT)
            .add_modifier(Modifier::ITALIC);

        if let Some((fence_char, fence_len)) = self.code_fence {
            if is_closing_fence(line, fence_char, fence_len) {
                self.code_fence = None;
                out.push(WrappedLine::CodeFence(String::new()));
            } else {
                out.push(WrappedLine::CodeLine(line.to_string()));
            }
            return;
        }

        if let Some((fence_char, fence_len, lang)) = parse_opening_fence(line) {
            self.flush(options, out);
            self.quote_list_levels.clear();
            self.last_quote_depth = None;
            self.in_diff_hunk = false;
            self.in_params_block = false;
            self.code_fence = Some((fence_char, fence_len));
            out.push(WrappedLine::CodeFence(lang.to_string()));
            return;
        }

        if is_diff_hunk_header(line) {
            self.flush(options, out);
            self.list_levels.clear();
            self.quote_list_levels.clear();
            self.last_quote_depth = None;
            self.in_params_block = false;
            self.in_diff_hunk = true;
            for part in wrap_raw_line(line, Style::default(), options) {
                out.push(WrappedLine::Plain(part));
            }
            return;
        }

        if self.in_diff_hunk {
            if is_diff_body_line(line) {
                for part in wrap_raw_line(line, Style::default(), options) {
                    out.push(WrappedLine::Plain(part));
                }
                return;
            }
            self.in_diff_hunk = false;
        }

        if !line.trim_start().starts_with('>') && is_table_line(line) {
            self.quote_list_levels.clear();
            self.last_quote_depth = None;
            self.in_params_block = false;
            self.table_buf.push(line.to_string());
            return;
        }

        self.flush(options, out);

        if let Some((leading_spaces, depth, quote_text)) = parse_blockquote(line) {
            self.in_params_block = false;
            while self
                .list_levels
                .last()
                .is_some_and(|&(raw_indent, _)| raw_indent >= leading_spaces)
            {
                self.list_levels.pop();
            }
            let base_indent = self
                .list_levels
                .last()
                .map_or(0, |&(_, hanging_indent)| hanging_indent);
            if self.last_quote_depth != Some(depth) {
                self.quote_list_levels.clear();
                self.last_quote_depth = Some(depth);
            }

            let inner_width = options.width.saturating_sub(base_indent + depth * 2).max(1);
            let q_opts = textwrap::Options::new(inner_width).break_words(options.break_words);
            for content in parse_content_block_lines(
                quote_text,
                quote_style,
                &mut self.quote_list_levels,
                None,
                &q_opts,
            ) {
                out.push(WrappedLine::Blockquote {
                    indent: base_indent,
                    depth,
                    content: Box::new(content),
                });
            }
            return;
        }

        self.quote_list_levels.clear();
        self.last_quote_depth = None;

        out.extend(parse_content_block_lines(
            line,
            Style::default(),
            &mut self.list_levels,
            Some(&mut self.in_params_block),
            options,
        ));
    }

    fn flush(&mut self, options: &textwrap::Options<'_>, out: &mut Vec<WrappedLine>) {
        flush_table_buffer(&mut self.table_buf, out, options, &mut self.list_levels);
    }

    fn style_wrapped(
        &mut self,
        content_lines: &[WrappedLine],
        is_thought: bool,
        out: &mut Vec<Line<'static>>,
        mut out_links: Option<&mut Vec<LineLink>>,
        mut out_media: Option<&mut Vec<LineMedia>>,
    ) {
        let initial_media_count = out_media.as_ref().map_or(0, |v| v.len());
        let border_style = Style::default().fg(theme::MD_CODE_BORDER);
        let thought_style = Style::default()
            .fg(theme::MD_THOUGHT)
            .add_modifier(Modifier::ITALIC);

        for item in content_lines {
            let mut formatted: Vec<StyledSegment> = match item {
                WrappedLine::CodeFence(lang) => {
                    let spans = if !self.in_code_block {
                        let lang = lang.trim();
                        let mut border_spans: Vec<Span<'static>> = if lang.is_empty() {
                            self.code_fence_width = 7;
                            vec![
                                Span::raw("  "),
                                Span::styled(
                                    format!("╭{}", "─".repeat(self.code_fence_width)),
                                    border_style,
                                ),
                            ]
                        } else {
                            self.code_fence_width = display_width(lang) + 6;
                            vec![
                                Span::raw("  "),
                                Span::styled("╭─ ", border_style),
                                Span::styled(
                                    lang.to_string(),
                                    border_style.add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(" ───", border_style),
                            ]
                        };
                        // The copy badge is a TUI affordance (clickable in the
                        // interactive app). Headless CLI output omits it because
                        // the glyph has no handler there.
                        if self.show_copy_badge {
                            border_spans.push(Span::raw(" "));
                            border_spans.push(Span::styled(
                                "󰆏",
                                Style::default()
                                    .fg(theme::BADGE_CODE_COPY)
                                    .add_modifier(Modifier::BOLD),
                            ));
                        }
                        border_spans
                    } else {
                        vec![
                            Span::raw("  "),
                            Span::styled(
                                format!("╰{}", "─".repeat(self.code_fence_width)),
                                border_style,
                            ),
                        ]
                    };
                    self.in_code_block = !self.in_code_block;
                    spans.into_iter().map(StyledSegment::plain).collect()
                }
                WrappedLine::CodeLine(line) => vec![
                    StyledSegment::plain(Span::styled("  │ ", border_style)),
                    StyledSegment::plain(Span::styled(
                        line.clone(),
                        Style::default().fg(theme::MD_CODE_TEXT),
                    )),
                ],
                WrappedLine::TableBorder(line) => vec![
                    StyledSegment::plain(Span::raw("  ")),
                    StyledSegment::plain(Span::styled(
                        line.clone(),
                        Style::default().fg(theme::MD_TABLE_BORDER),
                    )),
                ],
                WrappedLine::TableRow(spans) => spans.clone(),
                WrappedLine::Blockquote {
                    indent,
                    depth,
                    content,
                } => {
                    let mut spans = vec![StyledSegment::plain(Span::raw(format!(
                        "  {}",
                        " ".repeat(*indent)
                    )))];
                    spans.extend(
                        style_blockquote_bars(*depth)
                            .into_iter()
                            .map(StyledSegment::plain),
                    );
                    spans.extend(style_content_line(content));
                    spans
                }
                other => style_content_line(other),
            };

            if is_thought {
                for seg in &mut formatted {
                    seg.span.style = seg.span.style.patch(thought_style);
                }
            }

            let line_idx = out.len();
            if let Some(ref mut links) = out_links {
                let mut col = 0usize;
                for seg in &formatted {
                    let w = display_width(seg.span.content.as_ref());
                    if let Some(ref target) = seg.link
                        && w > 0
                    {
                        if let Some(last) = links.last_mut()
                            && last.line_idx == line_idx
                            && last.x_range.end == col
                            && &last.target == target
                        {
                            last.x_range.end = col + w;
                        } else {
                            links.push(LineLink {
                                line_idx,
                                x_range: col..(col + w),
                                target: target.clone(),
                            });
                        }
                    }
                    col += w;
                }
            }
            if let Some(ref mut media_out) = out_media {
                for seg in &formatted {
                    if let Some((kind, ref raw_path)) = seg.media {
                        // Only coalesce with entries added in this `style_wrapped`
                        // batch so uncommitted stream tail passes never mutate
                        // committed entries, while wrapped continuation lines of
                        // the same path anchor once to the last wrapped line.
                        if media_out.len() > initial_media_count
                            && let Some(last) = media_out.last_mut()
                            && last.kind == kind
                            && last.raw_path == *raw_path
                            && (last.line_idx == line_idx || last.line_idx + 1 == line_idx)
                        {
                            last.line_idx = line_idx;
                        } else {
                            media_out.push(LineMedia {
                                line_idx,
                                raw_path: raw_path.clone(),
                                kind,
                            });
                        }
                    }
                }
            }

            out.push(Line::from(
                formatted.into_iter().map(|s| s.span).collect::<Vec<_>>(),
            ));
        }
    }
}

#[derive(Default)]
pub(crate) struct MarkdownStreamCache {
    committed_bytes: usize,
    committed_line_count: usize,
    committed_link_count: usize,
    committed_media_count: usize,
    pub(super) lines: Vec<Line<'static>>,
    pub(super) links: Vec<LineLink>,
    pub(super) media: Vec<LineMedia>,
    state: MarkdownParserState,
    wrapped_scratch: Vec<WrappedLine>,
}

impl MarkdownStreamCache {
    pub(super) fn clear(&mut self) {
        self.committed_bytes = 0;
        self.committed_line_count = 0;
        self.committed_link_count = 0;
        self.committed_media_count = 0;
        self.lines.clear();
        self.links.clear();
        self.media.clear();
        self.state = MarkdownParserState::default();
        self.wrapped_scratch.clear();
    }

    pub(super) fn update(
        &mut self,
        raw_text: &str,
        options: &textwrap::Options<'_>,
        is_thought: bool,
    ) {
        if raw_text.trim().is_empty() {
            self.lines.clear();
            self.links.clear();
            self.media.clear();
            return;
        }
        if raw_text.len() < self.committed_bytes {
            self.clear();
        }

        self.lines.truncate(self.committed_line_count);
        self.links.truncate(self.committed_link_count);
        self.media.truncate(self.committed_media_count);

        let remaining = &raw_text[self.committed_bytes..];
        let mut offset = 0usize;
        while let Some(nl_rel) = remaining[offset..].find('\n') {
            let line_end = offset + nl_rel;
            let raw_line = &remaining[offset..line_end];
            let sanitized = super::render::sanitize_line(raw_line);
            self.wrapped_scratch.clear();
            self.state
                .feed_line(&sanitized, options, &mut self.wrapped_scratch);
            if !self.wrapped_scratch.is_empty() {
                self.state.style_wrapped(
                    &self.wrapped_scratch,
                    is_thought,
                    &mut self.lines,
                    Some(&mut self.links),
                    Some(&mut self.media),
                );
            }
            offset = line_end + 1;
        }
        self.committed_bytes += offset;
        self.committed_line_count = self.lines.len();
        self.committed_link_count = self.links.len();
        self.committed_media_count = self.media.len();

        let tail = &raw_text[self.committed_bytes..];
        let sanitized_tail = super::render::sanitize_line(tail);
        if !sanitized_tail.is_empty() || !self.state.table_buf.is_empty() {
            let mut temp_state = self.state.clone();
            self.wrapped_scratch.clear();
            if !sanitized_tail.is_empty() {
                temp_state.feed_line(&sanitized_tail, options, &mut self.wrapped_scratch);
            }
            temp_state.flush(options, &mut self.wrapped_scratch);
            if !self.wrapped_scratch.is_empty() {
                temp_state.style_wrapped(
                    &self.wrapped_scratch,
                    is_thought,
                    &mut self.lines,
                    Some(&mut self.links),
                    Some(&mut self.media),
                );
            }
        }
    }
}

fn parse_markdown_header(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    let level = trimmed.chars().take_while(|&c| c == '#').count();
    if !(1..=6).contains(&level) {
        return None;
    }
    let rest = &trimmed[level..];
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let trimmed_rest = rest.trim();
    let stripped = trimmed_rest.trim_end_matches('#');
    let content = if stripped.is_empty() || stripped.ends_with(char::is_whitespace) {
        stripped.trim_end()
    } else {
        trimmed_rest
    };
    Some((level, content))
}

fn style_markdown_header_inner(
    level: usize,
    content_spans: &[StyledSegment],
) -> Vec<StyledSegment> {
    let accent_bold = Style::default()
        .fg(theme::MD_HEADER_ACCENT)
        .add_modifier(Modifier::BOLD);
    let (prefix, accent) = match level {
        1 => ("▌ ", accent_bold),
        2 => ("▎ ", accent_bold),
        3 => ("▸ ", accent_bold),
        _ => ("• ", Style::default().fg(theme::MD_HEADER_SUB_ACCENT)),
    };
    let mut spans = Vec::with_capacity(content_spans.len() + 2);
    spans.push(StyledSegment::plain(Span::styled(prefix, accent)));
    spans.extend(content_spans.iter().cloned());
    if level == 2 {
        spans.push(StyledSegment::plain(Span::styled(
            " ───",
            Style::default().fg(theme::MD_HEADER_ACCENT),
        )));
    }
    spans
}

fn style_blockquote_bars(depth: usize) -> Vec<Span<'static>> {
    (0..depth)
        .map(|level| {
            let color = match level {
                0 => theme::MD_QUOTE_BAR_0,
                1 => theme::MD_QUOTE_BAR_1,
                2 => theme::MD_QUOTE_BAR_2,
                _ => theme::MD_QUOTE_BAR_3,
            };
            Span::styled(
                "▎ ",
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            )
        })
        .collect()
}

fn ordered_marker_style(depth: usize) -> Style {
    match depth {
        0 => Style::default()
            .fg(theme::MD_LIST_DEPTH_0)
            .add_modifier(Modifier::BOLD),
        1 => Style::default()
            .fg(theme::MD_LIST_DEPTH_1)
            .add_modifier(Modifier::BOLD),
        _ => Style::default()
            .fg(theme::MD_LIST_DEPTH_FALLBACK)
            .add_modifier(Modifier::BOLD),
    }
}

fn style_list_marker(marker: &ListMarker) -> Vec<Span<'static>> {
    match marker {
        ListMarker::Bullet { depth } => {
            let (glyph, style) = match depth {
                0 => (
                    "• ",
                    Style::default()
                        .fg(theme::MD_LIST_DEPTH_0)
                        .add_modifier(Modifier::BOLD),
                ),
                1 => ("◦ ", Style::default().fg(theme::MD_LIST_DEPTH_1)),
                2 => (
                    "▪ ",
                    Style::default()
                        .fg(theme::MD_LIST_DEPTH_2)
                        .add_modifier(Modifier::BOLD),
                ),
                _ => ("▹ ", Style::default().fg(theme::MD_LIST_DEPTH_FALLBACK)),
            };
            vec![Span::styled(glyph, style)]
        }
        ListMarker::Ordered {
            number,
            delim,
            depth,
        } => {
            vec![Span::styled(
                format!("{number}{delim} "),
                ordered_marker_style(*depth),
            )]
        }
        ListMarker::Task {
            checked,
            depth,
            ordered,
        } => {
            let mut spans = Vec::new();
            if let Some((number, delim)) = ordered {
                spans.push(Span::styled(
                    format!("{number}{delim} "),
                    ordered_marker_style(*depth),
                ));
            }
            let (box_glyph, box_style) = if *checked {
                (
                    "☑ ",
                    Style::default()
                        .fg(theme::MD_TASK_CHECKED)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                ("☐ ", Style::default().fg(theme::MD_TASK_UNCHECKED))
            };
            spans.push(Span::styled(box_glyph, box_style));
            spans
        }
    }
}

fn render_markdown_with_mode(
    content: &str,
    options: &textwrap::Options<'_>,
    is_thought: bool,
) -> RenderedMarkdown {
    let mut state = MarkdownParserState::default();
    let mut wrapped = Vec::new();
    let mut lines = Vec::new();
    let mut links = Vec::new();
    let mut media = Vec::new();
    for line in content.lines() {
        wrapped.clear();
        state.feed_line(line, options, &mut wrapped);
        if !wrapped.is_empty() {
            state.style_wrapped(
                &wrapped,
                is_thought,
                &mut lines,
                Some(&mut links),
                Some(&mut media),
            );
        }
    }
    wrapped.clear();
    state.flush(options, &mut wrapped);
    if !wrapped.is_empty() {
        state.style_wrapped(
            &wrapped,
            is_thought,
            &mut lines,
            Some(&mut links),
            Some(&mut media),
        );
    }
    RenderedMarkdown {
        lines,
        links,
        media,
    }
}

pub(super) fn render_markdown_with_links(
    content: &str,
    options: &textwrap::Options<'_>,
) -> RenderedMarkdown {
    render_markdown_with_mode(content, options, false)
}

#[cfg(test)]
fn render_markdown(content: &str, options: &textwrap::Options<'_>) -> Vec<Line<'static>> {
    render_markdown_with_links(content, options).lines
}

#[cfg(test)]
fn render_thought_markdown(content: &str, options: &textwrap::Options<'_>) -> Vec<Line<'static>> {
    render_markdown_with_mode(content, options, true).lines
}

pub(super) fn is_opening_code_fence(line: &Line<'_>) -> bool {
    line.spans
        .get(1)
        .is_some_and(|s| s.content.starts_with('╭'))
        && line.spans.last().is_some_and(|s| s.content.as_ref() == "󰆏")
}

pub(super) fn extract_code_block_from(
    styled_content: &[Line<'static>],
    fence_idx: usize,
) -> String {
    let mut code_lines = Vec::new();
    for line in &styled_content[(fence_idx + 1)..] {
        if line
            .spans
            .first()
            .is_some_and(|s| s.content.as_ref() == "  │ ")
        {
            let text: String = line.spans[1..].iter().map(|s| s.content.as_ref()).collect();
            code_lines.push(text);
        } else {
            break;
        }
    }
    code_lines.join("\n")
}

// ─── ANSI rendering (shared by the headless CLI) ─────────────────────────────

fn color_to_sgr(color: Color) -> String {
    use Color::*;
    match color {
        Reset => "39".to_string(),
        Black => "30".to_string(),
        Red => "31".to_string(),
        Green => "32".to_string(),
        Yellow => "33".to_string(),
        Blue => "34".to_string(),
        Magenta => "35".to_string(),
        Cyan => "36".to_string(),
        Gray => "37".to_string(),
        DarkGray => "90".to_string(),
        LightRed => "91".to_string(),
        LightGreen => "92".to_string(),
        LightYellow => "93".to_string(),
        LightBlue => "94".to_string(),
        LightMagenta => "95".to_string(),
        LightCyan => "96".to_string(),
        White => "97".to_string(),
        Rgb(r, g, b) => format!("38;2;{r};{g};{b}"),
        Indexed(n) => format!("38;5;{n}"),
    }
}

fn style_to_sgr(style: &Style) -> Option<String> {
    let mut codes: Vec<String> = Vec::new();
    if style.add_modifier.contains(Modifier::BOLD) {
        codes.push("1".to_string());
    }
    if style.add_modifier.contains(Modifier::ITALIC) {
        codes.push("3".to_string());
    }
    if style.add_modifier.contains(Modifier::UNDERLINED) {
        codes.push("4".to_string());
    }
    if style.add_modifier.contains(Modifier::CROSSED_OUT) {
        codes.push("9".to_string());
    }
    if style.add_modifier.contains(Modifier::REVERSED) {
        codes.push("7".to_string());
    }
    if let Some(fg) = style.fg {
        codes.push(color_to_sgr(fg));
    }
    (!codes.is_empty()).then(|| codes.join(";"))
}

/// Render a single styled line to an ANSI-colored string (or plain text when
/// `ansi` is false).
pub fn line_to_ansi(line: &Line<'_>, ansi: bool) -> String {
    let mut out = String::new();
    for span in &line.spans {
        let text = span.content.as_ref();
        if text.is_empty() {
            continue;
        }
        if ansi {
            if let Some(codes) = style_to_sgr(&span.style) {
                out.push_str("\x1b[");
                out.push_str(&codes);
                out.push('m');
                out.push_str(text);
                out.push_str("\x1b[0m");
            } else {
                out.push_str(text);
            }
        } else {
            out.push_str(text);
        }
    }
    out
}

/// Render a block of styled lines to an ANSI-colored string joined by newlines.
pub fn lines_to_ansi(lines: &[Line<'_>], ansi: bool) -> String {
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&line_to_ansi(line, ansi));
    }
    out
}

/// Incrementally renders streamed Markdown into ANSI-colored terminal output,
/// reusing the exact same parser and theme as the TUI. Feed it the full
/// accumulated text as chunks arrive; `feed` returns only the newly-committed
/// lines so output can be emitted without redrawing or flicker, and `finish`
/// flushes any remaining (uncommitted tail) line.
pub struct AnsiMarkdownRenderer {
    cache: MarkdownStreamCache,
    options: textwrap::Options<'static>,
    ansi: bool,
    emitted_lines: usize,
}

impl AnsiMarkdownRenderer {
    pub fn new(width: usize, ansi: bool) -> Self {
        let mut cache = MarkdownStreamCache::default();
        // The copy badge (󰆏) is a TUI affordance; headless CLI output has no
        // click handler for it, so suppress the inert glyph.
        cache.state.show_copy_badge = false;
        Self {
            cache,
            options: textwrap::Options::new(width.max(1)),
            ansi,
            emitted_lines: 0,
        }
    }

    /// Feed the full accumulated text and return ANSI for newly-committed lines.
    pub fn feed(&mut self, full_text: &str) -> String {
        self.cache.update(full_text, &self.options, false);
        // Guard: update() may call clear() (resetting state to default which
        // sets show_copy_badge back to true). Re-assert the CLI intent.
        self.cache.state.show_copy_badge = false;
        let committed = self.cache.committed_line_count;
        if committed > self.emitted_lines {
            let slice = &self.cache.lines[self.emitted_lines..committed];
            self.emitted_lines = committed;
            let mut out = lines_to_ansi(slice, self.ansi);
            out.push('\n');
            out
        } else {
            String::new()
        }
    }

    /// Flush any remaining (uncommitted tail) lines and reset the renderer.
    pub fn finish(&mut self) -> String {
        let slice = &self.cache.lines[self.emitted_lines..];
        let out = lines_to_ansi(slice, self.ansi);
        self.emitted_lines = 0;
        self.cache.clear();
        // clear() resets state to default (show_copy_badge = true); re-assert.
        self.cache.state.show_copy_badge = false;
        out
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn four_backtick_fence_preserves_inner_three_backtick_fence() {
        let md = "````md\n```rs\nfn main() {}\n```\n````";
        let opts = textwrap::Options::new(80);
        let lines = render_markdown(md, &opts);

        assert!(is_opening_code_fence(&lines[0]));
        assert_eq!(
            extract_code_block_from(&lines, 0),
            "```rs\nfn main() {}\n```"
        );
    }

    #[test]
    fn closing_fence_requires_no_trailing_text() {
        let md = "```rs\n```not-a-close\nlet x = 1;\n```";
        let opts = textwrap::Options::new(80);
        let lines = render_markdown(md, &opts);

        assert_eq!(
            extract_code_block_from(&lines, 0),
            "```not-a-close\nlet x = 1;"
        );
    }

    #[test]
    fn inline_triple_backticks_do_not_open_code_block() {
        assert!(parse_opening_fence("```inline```").is_none());
    }

    #[test]
    fn incremental_stream_cache_matches_full_render_at_every_chunk() {
        let doc = "# Heading 1\r\n\nSome **bold** and `inline code` text.\n\n- Item 1\n  - Nested task:\n    - [x] Done\n    - [ ] Todo\n\n| Col A | Col B |\n| :--- | ---: |\n| 1 | 200 |\n| 3000 | 4 |\n\n> Quoted line\n> > Deeper quote\n\n```rust\nfn demo(x: i32) -> i32 {\n    x + 1\n}\n```\n\nFinal paragraph.";
        let opts = textwrap::Options::new(60);

        for (is_thought, step) in [(false, 1usize), (false, 5), (true, 3)] {
            let mut cache = MarkdownStreamCache::default();
            let mut acc = String::new();
            let bytes = doc.as_bytes();
            let mut idx = 0;

            while idx < bytes.len() {
                let mut next = (idx + step).min(bytes.len());
                while next < bytes.len() && !doc.is_char_boundary(next) {
                    next += 1;
                }
                acc.push_str(&doc[idx..next]);
                idx = next;

                cache.update(&acc, &opts, is_thought);
                let sanitized = super::super::render::sanitize_line(&acc);
                let expected = if sanitized.trim().is_empty() {
                    Vec::new()
                } else if is_thought {
                    render_thought_markdown(&sanitized, &opts)
                } else {
                    render_markdown(&sanitized, &opts)
                };
                assert_eq!(
                    cache.lines,
                    expected,
                    "Mismatch for step={step}, is_thought={is_thought} at prefix len={}",
                    acc.len()
                );
            }
        }
    }

    #[test]
    fn code_blocks_render_uniform_text_and_preserve_copy_text() {
        let md = "```rust\nfn main() {\n    let x = \"󰆏\";\n}\n```\n```toml\nkey = \"val\"\n```";
        let opts = textwrap::Options::new(80);
        let lines = render_markdown(md, &opts);

        assert!(is_opening_code_fence(&lines[0]));
        assert_eq!(
            extract_code_block_from(&lines, 0),
            "fn main() {\n    let x = \"󰆏\";\n}"
        );
        assert_eq!(lines[1].spans.len(), 2);
        assert_eq!(lines[1].spans[0].content.as_ref(), "  │ ");
        assert_eq!(
            lines[1].spans[0].style,
            Style::default().fg(theme::MD_CODE_BORDER)
        );
        assert_eq!(lines[1].spans[1].content.as_ref(), "fn main() {");
        assert_eq!(
            lines[1].spans[1].style,
            Style::default().fg(theme::MD_CODE_TEXT)
        );

        assert!(!is_opening_code_fence(&lines[4]));
        assert!(
            lines[4]
                .spans
                .get(1)
                .is_some_and(|s| s.content.starts_with('╰'))
        );

        assert!(is_opening_code_fence(&lines[5]));
        assert_eq!(extract_code_block_from(&lines, 5), "key = \"val\"");

        let mut cache = MarkdownStreamCache::default();
        cache.update(md, &opts, false);
        assert_eq!(cache.lines, lines);
    }

    #[test]
    fn cli_renderer_omits_inert_copy_badge_but_tui_keeps_it() {
        let md = "```rust\nlet x = 1;\n```\n";
        let opts = textwrap::Options::new(80);

        // TUI path keeps the clickable copy badge on the opening fence.
        let tui_lines = render_markdown(md, &opts);
        assert!(is_opening_code_fence(&tui_lines[0]));
        assert!(tui_lines[0].spans.iter().any(|s| s.content.as_ref() == "󰆏"));

        // Headless CLI path omits the inert glyph entirely.
        let mut cli = AnsiMarkdownRenderer::new(80, false);
        let out = format!("{}{}", cli.feed(md), cli.finish());
        assert!(!out.contains('󰆏'));
    }

    #[test]
    fn ansi_renderer_streams_committed_lines_and_flushes_tail() {
        let mut r = AnsiMarkdownRenderer::new(80, true);
        // One complete line is committed immediately (with its trailing newline);
        // the partial second line stays in the tail until finish().
        let first = r.feed("Hello **world**\npartial");
        assert_eq!(first, "Hello \x1b[1mworld\x1b[0m\n");
        let tail = r.finish();
        assert_eq!(tail, "partial");
        assert_eq!(
            format!("{first}{tail}"),
            "Hello \x1b[1mworld\x1b[0m\npartial"
        );

        // Multi-chunk streaming preserves newlines between chunks and blank lines.
        let mut r2 = AnsiMarkdownRenderer::new(80, false);
        let mut streamed = String::new();
        streamed.push_str(&r2.feed("Line 1\n"));
        let blank = r2.feed("Line 1\n\n");
        assert_eq!(blank, "\n");
        streamed.push_str(&blank);
        streamed.push_str(&r2.feed("Line 1\n\nLine 3"));
        streamed.push_str(&r2.finish());
        assert_eq!(streamed, "Line 1\n\nLine 3");
    }

    #[test]
    fn prose_url_becomes_clickable_hyperlink_span() {
        let opts = textwrap::Options::new(80);
        let lines = render_markdown("See http://example.com/a for details.", &opts);
        assert!(
            lines[0]
                .spans
                .iter()
                .any(|s| s.content.as_ref() == "http://example.com/a"
                    && s.style.fg == Some(theme::HYPERLINK)
                    && s.style.add_modifier.contains(Modifier::UNDERLINED))
        );
    }

    #[test]
    fn prose_image_filename_is_extracted_as_inline_image_not_link() {
        let opts = textwrap::Options::new(80);
        let rendered = render_markdown_with_links("Saved to ComfyUI_00042_.png", &opts);
        assert!(rendered.links.is_empty(), "got: {:?}", rendered.links);
        assert_eq!(
            rendered.media,
            vec![LineMedia {
                line_idx: 0,
                raw_path: "ComfyUI_00042_.png".into(),
                kind: InlineMediaKind::Image,
            }]
        );
        // Image text must not be styled as an underlined hyperlink.
        assert!(
            !rendered.lines[0]
                .spans
                .iter()
                .any(|s| s.style.add_modifier.contains(Modifier::UNDERLINED))
        );
    }

    #[test]
    fn links_and_images_in_inline_code_are_detected() {
        let opts = textwrap::Options::new(80);
        // URL inside inline code → hyperlink.
        let r1 = render_markdown_with_links("run `curl http://x.com/api` now", &opts);
        assert!(
            r1.lines[0]
                .spans
                .iter()
                .any(|s| s.content.as_ref() == "http://x.com/api"
                    && s.style.fg == Some(theme::HYPERLINK))
        );
        assert_eq!(r1.links.len(), 1);
        // Image filename inside inline code → inline image ref (not a link).
        let r2 = render_markdown_with_links("see `shot.png` here", &opts);
        assert!(r2.links.is_empty());
        assert_eq!(
            r2.media,
            vec![LineMedia {
                line_idx: 0,
                raw_path: "shot.png".into(),
                kind: InlineMediaKind::Image,
            }]
        );
    }

    #[test]
    fn plain_text_without_links_has_no_link_spans() {
        let opts = textwrap::Options::new(80);
        let rendered = render_markdown_with_links("Just a normal sentence with no links.", &opts);
        assert!(
            !rendered.lines[0]
                .spans
                .iter()
                .any(|s| s.style.fg == Some(theme::HYPERLINK))
        );
        assert!(rendered.links.is_empty());
        assert!(rendered.media.is_empty());
    }

    #[test]
    fn punctuated_and_bracketed_image_refs_trim_delimiters_and_handle_spaced_alt() {
        let opts = textwrap::Options::new(160);
        let rendered = render_markdown_with_links(
            "Saved to shot.png. See (other.jpg), **ComfyUI_00042_.png**, ![alt](dir/pic.webp)!, and ![a cute cat](/tmp/cat.png)",
            &opts,
        );
        assert!(rendered.links.is_empty());
        let paths: Vec<&str> = rendered.media.iter().map(|i| i.raw_path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "shot.png",
                "other.jpg",
                "ComfyUI_00042_.png",
                "dir/pic.webp",
                "/tmp/cat.png",
            ]
        );
        assert!(
            rendered
                .media
                .iter()
                .all(|m| m.kind == InlineMediaKind::Image)
        );
    }

    #[test]
    fn bare_image_extensions_globs_and_svg_are_not_embedded_images() {
        let opts = textwrap::Options::new(120);
        let rendered = render_markdown_with_links(
            "Supported formats: .png, .jpg, .webp, /.png, dir/.png, *.png, and diagram.svg.",
            &opts,
        );
        assert!(rendered.links.is_empty(), "got: {:?}", rendered.links);
        assert!(rendered.media.is_empty(), "got: {:?}", rendered.media);
    }

    #[test]
    fn video_path_is_detected_as_clickable_link_and_inline_video_media() {
        let opts = textwrap::Options::new(80);
        let rendered = render_markdown_with_links("video: /tmp/output/clip.mp4", &opts);
        assert_eq!(rendered.links.len(), 1, "got: {:?}", rendered.links);
        assert_eq!(
            rendered.links[0].target,
            LinkTarget::LocalFile("/tmp/output/clip.mp4".into())
        );
        // Styled as hyperlink (underlined + HYPERLINK fg).
        assert!(
            rendered.lines[0]
                .spans
                .iter()
                .any(|s| s.style.fg == Some(theme::HYPERLINK)
                    && s.style.add_modifier.contains(Modifier::UNDERLINED))
        );
        // Also emits an inline video media placement for contact-sheet preview.
        assert_eq!(
            rendered.media,
            vec![LineMedia {
                line_idx: 0,
                raw_path: "/tmp/output/clip.mp4".into(),
                kind: InlineMediaKind::Video,
            }]
        );
    }

    #[test]
    fn video_extensions_all_detected() {
        let opts = textwrap::Options::new(120);
        for ext in [".mp4", ".mov", ".webm", ".m4v", ".mkv"] {
            let path = format!("/tmp/test{}", ext);
            let rendered = render_markdown_with_links(&format!("video: {}", path), &opts);
            assert_eq!(
                rendered.links.len(),
                1,
                "expected link for {}, got {:?}",
                path,
                rendered.links
            );
            assert_eq!(
                rendered.media,
                vec![LineMedia {
                    line_idx: 0,
                    raw_path: path.clone(),
                    kind: InlineMediaKind::Video,
                }]
            );
        }
    }

    #[test]
    fn non_video_extensions_are_not_links() {
        let opts = textwrap::Options::new(80);
        for ext in [".png", ".jpg", ".txt", ".rs", ".html"] {
            let path = format!("/tmp/file{}", ext);
            let rendered = render_markdown_with_links(&format!("see {}", path), &opts);
            // Image extensions should be images, not links.
            if matches!(ext, ".png" | ".jpg") {
                assert!(
                    rendered.links.is_empty(),
                    "{} should be image not link",
                    path
                );
                assert_eq!(rendered.media.len(), 1);
                assert_eq!(rendered.media[0].kind, InlineMediaKind::Image);
            } else {
                assert!(
                    rendered.links.is_empty(),
                    "{} should not be a link, got {:?}",
                    path,
                    rendered.links
                );
                assert!(rendered.media.is_empty());
            }
        }
    }

    #[test]
    fn video_path_in_inline_code_is_detected() {
        let opts = textwrap::Options::new(80);
        let rendered = render_markdown_with_links("saved to `clip.mp4` in /tmp", &opts);
        assert_eq!(rendered.links.len(), 1, "got: {:?}", rendered.links);
        assert_eq!(
            rendered.links[0].target,
            LinkTarget::LocalFile("clip.mp4".into())
        );
        assert_eq!(
            rendered.media,
            vec![LineMedia {
                line_idx: 0,
                raw_path: "clip.mp4".into(),
                kind: InlineMediaKind::Video,
            }]
        );
    }

    #[test]
    fn video_markdown_links_and_punctuation_strip_delimiters() {
        let opts = textwrap::Options::new(160);
        let rendered = render_markdown_with_links(
            "See [clip](/tmp/clip.mp4), [watch video](out/demo.mp4)!, (/tmp/a.mov), **b.webm**, and foo)(bar.mkv.",
            &opts,
        );
        let targets: Vec<&LinkTarget> = rendered.links.iter().map(|l| &l.target).collect();
        assert_eq!(
            targets,
            vec![
                &LinkTarget::LocalFile("/tmp/clip.mp4".into()),
                &LinkTarget::LocalFile("out/demo.mp4".into()),
                &LinkTarget::LocalFile("/tmp/a.mov".into()),
                &LinkTarget::LocalFile("b.webm".into()),
                &LinkTarget::LocalFile("foo)(bar.mkv".into()),
            ]
        );
        let media_paths: Vec<&str> = rendered.media.iter().map(|m| m.raw_path.as_str()).collect();
        assert_eq!(
            media_paths,
            vec![
                "/tmp/clip.mp4",
                "out/demo.mp4",
                "/tmp/a.mov",
                "b.webm",
                "foo)(bar.mkv",
            ]
        );
        assert!(
            rendered
                .media
                .iter()
                .all(|m| m.kind == InlineMediaKind::Video)
        );
    }

    #[test]
    fn video_tilde_path_and_underscored_tool_output_are_preserved() {
        let opts = textwrap::Options::new(120);
        // Inline-code home-relative path must keep its `~/` prefix (not become `/.cache/...`).
        let r1 = render_markdown_with_links(
            "- **File:** `~/.cache/archon/videos/MiniMax_H3_00046_.mp4`",
            &opts,
        );
        assert_eq!(r1.links.len(), 1, "got: {:?}", r1.links);
        assert_eq!(
            r1.links[0].target,
            LinkTarget::LocalFile("~/.cache/archon/videos/MiniMax_H3_00046_.mp4".into())
        );
        assert!(
            r1.lines[0]
                .spans
                .iter()
                .any(|s| s.style.fg == Some(theme::HYPERLINK)
                    && s.style.add_modifier.contains(Modifier::UNDERLINED))
        );

        // Unclosed strikethrough marker before an absolute path is still stripped.
        let r2 = render_markdown_with_links("~~/tmp/clip.mp4~~", &opts);
        assert_eq!(r2.links.len(), 1, "got: {:?}", r2.links);
        assert_eq!(
            r2.links[0].target,
            LinkTarget::LocalFile("/tmp/clip.mp4".into())
        );

        // Indented video_gen tool output with underscores is styled as a hyperlink.
        let r3 = render_markdown_with_links(
            "  video: /home/saltchicken/.cache/archon/videos/MiniMax_H3_00046_.mp4",
            &opts,
        );
        assert_eq!(r3.links.len(), 1, "got: {:?}", r3.links);
        assert_eq!(
            r3.links[0].target,
            LinkTarget::LocalFile(
                "/home/saltchicken/.cache/archon/videos/MiniMax_H3_00046_.mp4".into()
            )
        );
        assert!(
            r3.lines[0]
                .spans
                .iter()
                .any(|s| s.style.fg == Some(theme::HYPERLINK)
                    && s.style.add_modifier.contains(Modifier::UNDERLINED))
        );
    }

    #[test]
    fn audio_extensions_detected_as_clickable_links_without_inline_media() {
        let opts = textwrap::Options::new(120);
        for ext in [".flac", ".mp3", ".opus", ".wav", ".ogg", ".m4a", ".aac"] {
            let path = format!("/tmp/YuE2_cover_00001{ext}");
            let rendered = render_markdown_with_links(&format!("  audio: {path}"), &opts);
            assert_eq!(
                rendered.links.len(),
                1,
                "ext={ext} got: {:?}",
                rendered.links
            );
            assert_eq!(rendered.links[0].target, LinkTarget::LocalFile(path));
            assert!(
                rendered.media.is_empty(),
                "audio links should not schedule inline visual media"
            );
        }
    }

    #[test]
    fn bare_video_extension_not_matched() {
        let opts = textwrap::Options::new(80);
        // Bare extension without a stem should not match.
        let rendered = render_markdown_with_links("formats: .mp4, .webm, .mkv", &opts);
        assert!(rendered.links.is_empty(), "got: {:?}", rendered.links);
        assert!(rendered.media.is_empty());
    }

    #[test]
    fn url_detection_handles_scheme_precedence_case_boundaries_and_parens() {
        let opts = textwrap::Options::new(160);

        // Nested http:// inside https:// must match the outer https:// URL.
        let r1 = render_markdown_with_links(
            "Archive: https://web.archive.org/web/2026/http://example.com/page.",
            &opts,
        );
        assert_eq!(r1.links.len(), 1);
        assert_eq!(
            r1.links[0].target,
            LinkTarget::Url("https://web.archive.org/web/2026/http://example.com/page".into())
        );

        // Bare prefixes and mid-word `www.` must not match; `www.png` is an image ref.
        let r2 = render_markdown_with_links(
            "Use http:// or https:// or www. or mywww.rs; open www.png here.",
            &opts,
        );
        assert!(r2.links.is_empty());
        assert_eq!(
            r2.media,
            vec![LineMedia {
                line_idx: 0,
                raw_path: "www.png".into(),
                kind: InlineMediaKind::Image,
            }]
        );

        // Uppercase schemes and balanced parentheses in Wikipedia-style URLs.
        let r3 = render_markdown_with_links(
            "(HTTPS://en.wikipedia.org/wiki/Rust_(programming_language)) and WWW.example.com",
            &opts,
        );
        let targets: Vec<&LinkTarget> = r3.links.iter().map(|l| &l.target).collect();
        assert_eq!(
            targets,
            vec![
                &LinkTarget::Url(
                    "HTTPS://en.wikipedia.org/wiki/Rust_(programming_language)".into()
                ),
                &LinkTarget::Url("WWW.example.com".into()),
            ]
        );
    }

    #[test]
    fn emphasis_does_not_strip_underscores_inside_urls_or_image_paths() {
        let opts = textwrap::Options::new(120);
        let rendered = render_markdown_with_links(
            "See http://127.0.0.1:8188/view?filename=_draft_.png&type=output and /tmp/_out_/shot.png.",
            &opts,
        );
        assert_eq!(
            rendered.links.iter().map(|l| &l.target).collect::<Vec<_>>(),
            vec![&LinkTarget::Url(
                "http://127.0.0.1:8188/view?filename=_draft_.png&type=output".into()
            )]
        );
        assert_eq!(
            rendered.media,
            vec![LineMedia {
                line_idx: 0,
                raw_path: "/tmp/_out_/shot.png".into(),
                kind: InlineMediaKind::Image,
            }]
        );
    }

    #[test]
    fn wrapped_long_url_keeps_target_per_line_and_wrapped_media_anchors_once_at_end() {
        let url = "http://127.0.0.1:8188/view?filename=ComfyUI_00042_.png&subfolder=portraits&type=output";
        let opts = textwrap::Options::new(30).break_words(true);
        let rendered = render_markdown_with_links(url, &opts);
        assert!(rendered.lines.len() >= 3);
        assert_eq!(rendered.links.len(), rendered.lines.len());
        for (idx, link) in rendered.links.iter().enumerate() {
            assert_eq!(link.line_idx, idx);
            assert_eq!(link.target, LinkTarget::Url(url.to_string()));
            assert!(link.x_range.end > link.x_range.start);
        }

        let path = "/home/user/projects/comfyui/output/ComfyUI_00042_.png";
        let rendered_img = render_markdown_with_links(path, &opts);
        assert!(rendered_img.lines.len() >= 2);
        assert!(rendered_img.links.is_empty());
        // A wrapped image path emits ONE LineMedia anchored to the last wrapped line.
        assert_eq!(
            rendered_img.media,
            vec![LineMedia {
                line_idx: rendered_img.lines.len() - 1,
                raw_path: path.to_string(),
                kind: InlineMediaKind::Image,
            }]
        );

        let vpath = "/home/user/projects/comfyui/output/MiniMax_H3_00042_.mp4";
        let rendered_vid = render_markdown_with_links(vpath, &opts);
        assert!(rendered_vid.lines.len() >= 2);
        // Wrapped video path keeps clickable links on every wrapped line AND emits
        // ONE LineMedia anchored to the last wrapped line.
        assert_eq!(rendered_vid.links.len(), rendered_vid.lines.len());
        assert_eq!(
            rendered_vid.media,
            vec![LineMedia {
                line_idx: rendered_vid.lines.len() - 1,
                raw_path: vpath.to_string(),
                kind: InlineMediaKind::Video,
            }]
        );
    }

    #[test]
    fn fenced_code_blocks_and_diffs_do_not_emit_links_or_images() {
        let md = "```bash\ncurl http://127.0.0.1:8188/view?filename=shot.png\nopen shot.png\n```\n@@ -1,1 +1,1 @@\n+http://example.com shot.png\nParameters:\n  url: http://example.com\n  file: pic.png\n";
        let opts = textwrap::Options::new(80);
        let rendered = render_markdown_with_links(md, &opts);
        assert!(rendered.links.is_empty(), "got: {:?}", rendered.links);
        assert!(rendered.media.is_empty(), "got: {:?}", rendered.media);
        assert!(extract_image_refs(md).is_empty());
    }

    #[test]
    fn link_x_range_accounts_for_wide_unicode_prefix_and_stream_cache() {
        let opts = textwrap::Options::new(80);
        // "链接: " has display width 2 + 2 + 1 + 1 = 6 columns.
        let rendered = render_markdown_with_links("链接: http://a.com", &opts);
        assert_eq!(rendered.links.len(), 1);
        assert_eq!(rendered.links[0].x_range, 6..18);
        assert_eq!(
            rendered.links[0].target,
            LinkTarget::Url("http://a.com".into())
        );

        // Stream cache emits identical links and media incrementally without
        // mutating committed entries when the uncommitted tail repeats a path.
        let mut cache = MarkdownStreamCache::default();
        cache.update("Line 1 http://a.com\nLine 2 shot", &opts, false);
        assert_eq!(cache.links.len(), 1);
        assert!(cache.media.is_empty());

        cache.update("Line 1 http://a.com\nLine 2 shot.png", &opts, false);
        assert_eq!(cache.links.len(), 1);
        assert_eq!(
            cache.media,
            vec![LineMedia {
                line_idx: 1,
                raw_path: "shot.png".into(),
                kind: InlineMediaKind::Image,
            }]
        );

        // Committing line 2 and streaming another occurrence on line 3 preserves line 2,
        // and matches full `render_markdown_with_links` output identically.
        let full_text = "Line 1 http://a.com\nLine 2 shot.png\nLine 3 shot.png";
        cache.update(full_text, &opts, false);
        let full = render_markdown_with_links(full_text, &opts);
        assert_eq!(cache.media, full.media);
        assert_eq!(
            cache.media,
            vec![
                LineMedia {
                    line_idx: 1,
                    raw_path: "shot.png".into(),
                    kind: InlineMediaKind::Image,
                },
                LineMedia {
                    line_idx: 2,
                    raw_path: "shot.png".into(),
                    kind: InlineMediaKind::Image,
                },
            ]
        );
    }
}
