use super::{
    ActiveModal, SessionView, StatePanel, TuiApp, chat_block,
    completion::{CandidateKind, CompletionCandidate, PromptMode, SignatureHelp},
    create_memory_area,
    render::sanitize_line,
    theme, titled_block,
};
use crate::config::{Memory, load_memory};
use crate::engine::{EngineCommand, TruncatedToolAction};
use crate::session::{SessionSummary, truncate_str};
use ratatui::{
    Frame,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, Padding, Paragraph, Widget, Wrap},
};
use textwrap::core::display_width;

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let split = |dir, pct, rect| {
        let margin = (100 - pct) / 2;
        Layout::default()
            .direction(dir)
            .constraints([
                Constraint::Percentage(margin),
                Constraint::Percentage(pct),
                Constraint::Percentage(margin),
            ])
            .split(rect)[1]
    };
    split(
        Direction::Horizontal,
        percent_x,
        split(Direction::Vertical, percent_y, r),
    )
}

fn top_right_rect(
    percent_x: u16,
    percent_y: u16,
    min_width: u16,
    min_height: u16,
    r: Rect,
) -> Rect {
    let margin_x = 3.min(r.width / 10);
    let margin_y = 2.min(r.height / 10);
    let avail_w = r.width.saturating_sub(margin_x * 2);
    let avail_h = r.height.saturating_sub(margin_y * 2);

    let width = (r.width.saturating_mul(percent_x) / 100)
        .max(min_width)
        .min(avail_w.max(1));
    let height = (r.height.saturating_mul(percent_y) / 100)
        .max(min_height)
        .min(avail_h.max(1));

    let x = r.x + r.width.saturating_sub(width.saturating_add(margin_x));
    let y = r.y + margin_y.min(r.height.saturating_sub(height));
    Rect::new(x, y, width, height)
}

/// Maximum visible rows in the floating completion popover (excluding borders).
const MAX_POPOVER_ITEMS: usize = 8;

#[derive(Debug, Clone, Copy)]
struct PromptLayout {
    prompt_box: Rect,
    popover: Option<Rect>,
    signature_bar: Option<Rect>,
    bounding: Rect,
}

fn prompt_mode_color(mode: PromptMode) -> Color {
    match mode {
        PromptMode::Normal => theme::BORDER_PROMPT,
        PromptMode::Command => theme::BORDER_PROMPT_CMD,
        PromptMode::ToolLocal => theme::BORDER_PROMPT_TOOL,
        PromptMode::ToolContext => theme::BORDER_PROMPT_TOOL_CTX,
        PromptMode::Skill => theme::BORDER_PROMPT_SKILL,
        PromptMode::ShellLocal => theme::BORDER_PROMPT_SHELL,
        PromptMode::ShellContext => theme::BORDER_PROMPT_SHELL_CTX,
    }
}

fn candidate_badge_color(kind: CandidateKind) -> Color {
    match kind {
        CandidateKind::Command | CandidateKind::Subcommand => theme::COMPLETION_BADGE_CMD,
        CandidateKind::Tool | CandidateKind::ToolAction => theme::COMPLETION_BADGE_TOOL,
        CandidateKind::ToolCtx => theme::COMPLETION_BADGE_TOOL_CTX,
        CandidateKind::Skill | CandidateKind::MultiStepSkill => theme::COMPLETION_BADGE_SKILL,
        CandidateKind::Arg | CandidateKind::Choice | CandidateKind::Group => {
            theme::COMPLETION_BADGE_ARG
        }
        CandidateKind::Image
        | CandidateKind::Video
        | CandidateKind::Audio
        | CandidateKind::Path
        | CandidateKind::Dir => theme::COMPLETION_BADGE_MEDIA,
        CandidateKind::Model | CandidateKind::Job | CandidateKind::PinnedPage => theme::MODAL_HINT,
    }
}

fn build_highlighted_label_spans(
    label: &str,
    match_indices: &[usize],
    base_style: Style,
    match_style: Style,
    pad_to_width: usize,
) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let mut cur_matched = false;

    for (idx, ch) in label.chars().enumerate() {
        let is_match = match_indices.binary_search(&idx).is_ok();
        if !buf.is_empty() && is_match != cur_matched {
            spans.push(Span::styled(
                std::mem::take(&mut buf),
                if cur_matched { match_style } else { base_style },
            ));
        }
        cur_matched = is_match;
        buf.push(ch);
    }
    if !buf.is_empty() {
        spans.push(Span::styled(
            buf,
            if cur_matched { match_style } else { base_style },
        ));
    }

    let w = display_width(label);
    if pad_to_width > w {
        spans.push(Span::styled(" ".repeat(pad_to_width - w), base_style));
    }
    spans
}

fn render_modal_at<W: Widget>(f: &mut Frame, area: Rect, widget: W) {
    f.render_widget(Clear, area);
    f.render_widget(widget, area);
}

fn render_modal<W: Widget>(f: &mut Frame, percent_x: u16, percent_y: u16, widget: W) {
    render_modal_at(f, centered_rect(percent_x, percent_y, f.area()), widget);
}

fn hint_line(text: impl Into<String>) -> Line<'static> {
    Line::from(Span::styled(
        text.into(),
        Style::default().fg(theme::MODAL_HINT),
    ))
}

fn tab_styles(
    first_active: bool,
    first_color: ratatui::style::Color,
    second_color: ratatui::style::Color,
) -> (Style, Style) {
    let active = |c| {
        Style::default()
            .fg(c)
            .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
    };
    let inactive = Style::default().fg(theme::TAB_INACTIVE);
    if first_active {
        (active(first_color), inactive)
    } else {
        (inactive, active(second_color))
    }
}

fn selection_style(selected: bool, active: bool) -> (&'static str, Style) {
    let prefix = if selected { ">> " } else { "   " };
    let style = if selected {
        Style::default()
            .fg(theme::SELECTION_HIGHLIGHT)
            .add_modifier(Modifier::BOLD)
    } else if active {
        Style::default().fg(theme::SELECTION_ACTIVE)
    } else {
        Style::default()
    };
    (prefix, style)
}

fn format_tool_preview_lines(preview: &str) -> Vec<Line<'static>> {
    let mut section_color = theme::PREVIEW_DEFAULT_SECTION;
    let mut in_diff = false;

    preview
        .lines()
        .map(|raw_line| {
            let line = sanitize_line(raw_line);
            if line.starts_with("--- ") && line.ends_with(" ---") {
                in_diff = line == "--- UNIFIED DIFF ---";
                let header_color = if line.contains("WARNING") || line.contains("SEARCH") {
                    section_color = theme::PREVIEW_SECTION_WARN;
                    theme::PREVIEW_HEADER_WARN
                } else if line.contains("REPLACE")
                    || line.contains("CONTENT")
                    || line.contains("MESSAGE")
                {
                    section_color = theme::PREVIEW_SECTION_CONTENT;
                    theme::PREVIEW_HEADER_CONTENT
                } else {
                    section_color = theme::PREVIEW_SECTION_DEFAULT;
                    theme::PREVIEW_HEADER_DEFAULT
                };
                Line::from(Span::styled(
                    line,
                    Style::default()
                        .fg(header_color)
                        .add_modifier(Modifier::BOLD),
                ))
            } else if in_diff {
                let style = if line.starts_with("+++") || line.starts_with("---") {
                    Style::default()
                        .fg(theme::DIFF_FILE_HEADER)
                        .add_modifier(Modifier::BOLD)
                } else if line.starts_with("@@") {
                    Style::default().fg(theme::DIFF_HUNK_HEADER)
                } else if line.starts_with('+') {
                    Style::default().fg(theme::DIFF_ADD)
                } else if line.starts_with('-') {
                    Style::default().fg(theme::DIFF_DELETE)
                } else {
                    Style::default().fg(theme::DIFF_CONTEXT)
                };
                Line::from(Span::styled(line, style))
            } else {
                Line::from(Span::styled(line, Style::default().fg(section_color)))
            }
        })
        .collect()
}

impl TuiApp {
    /// Returns screen rectangles of any active overlaying modals / context menu
    /// drawn on top of the conversation area so inline graphics protocols can
    /// avoid overdrawing or losing first-time Kitty transmissions under `Clear`.
    pub(super) fn active_overlay_rects(&self, screen: Rect) -> Vec<Rect> {
        let mut rects = Vec::new();
        match self.modal {
            ActiveModal::None => {}
            ActiveModal::Prompt => rects.push(self.compute_prompt_layout(screen).bounding),
            ActiveModal::AddFile => rects.push(centered_rect(60, 20, screen)),
            ActiveModal::Sessions => rects.push(centered_rect(72, 62, screen)),
            ActiveModal::ToolApproval => rects.push(top_right_rect(55, 55, 72, 20, screen)),
            ActiveModal::TruncatedTool => {
                if let Some(ref pending) = self.pending_truncated {
                    let (pct_y, min_h) = if pending.collapsed {
                        (28, 14)
                    } else {
                        (66, 26)
                    };
                    rects.push(top_right_rect(64, pct_y, 84, min_h, screen));
                }
            }
            ActiveModal::ModelSelect => rects.push(centered_rect(65, 45, screen)),
            ActiveModal::Memory => rects.push(centered_rect(75, 60, screen)),
            ActiveModal::State => rects.push(self.state_modal_rect(screen)),
            ActiveModal::ConfirmCancel => rects.push(centered_rect(50, 22, screen)),
            ActiveModal::Help => rects.push(centered_rect(78, 72, screen)),
            ActiveModal::Logs => rects.push(centered_rect(82, 74, screen)),
        }
        if let Some(ref menu) = self.context_menu {
            rects.push(menu.rect(screen));
        }
        rects
    }

    pub(super) fn filtered_sessions(&self) -> Vec<&SessionSummary> {
        let want_pinned = self.session_view == SessionView::Pinned;
        self.sessions
            .iter()
            .filter(|s| s.pinned == want_pinned)
            .collect()
    }

    pub(super) fn toggle_session_view(&mut self) {
        self.session_view = self.session_view.toggle();
        let filtered = self.filtered_sessions();
        self.session_idx = filtered
            .iter()
            .position(|s| !self.session_id.is_empty() && s.id == self.session_id)
            .unwrap_or(0);
    }

    pub(super) fn save_memory_modal(&mut self) {
        let raw_text = self.memory_area.lines().join("\n");
        let draft = Memory::from_editor_text(&raw_text, self.memory_enabled_draft);
        self.memory_draft = draft.clone();
        self.modal = ActiveModal::None;
        self.config.memory = draft.clone();
        let _ = self.cmd_tx.send(EngineCommand::SetMemory(draft));
    }

    pub(super) fn open_memory_modal(&mut self) {
        let mem = load_memory();
        self.config.memory = mem.clone();
        self.memory_draft = mem.clone();
        self.memory_enabled_draft = mem.enabled;
        self.memory_area = create_memory_area(&mem.to_editor_text());
        self.modal = ActiveModal::Memory;
    }

    pub(super) fn resolve_modal_tool(&mut self, approved: bool, always_approve: bool) {
        if self.pending_tool.take().is_some() {
            self.modal = ActiveModal::None;
            self.follow_tail = true;
            let _ = self.cmd_tx.send(EngineCommand::ResolveTool {
                approved,
                always_approve,
                feedback: std::mem::take(&mut self.tool_feedback),
                turn: self.current_turn_config(),
            });
        }
    }

    pub(super) fn resolve_truncated_modal(&mut self, action: TruncatedToolAction) {
        if self.pending_truncated.take().is_some() {
            self.modal = ActiveModal::None;
            self.follow_tail = true;
            let _ = self.cmd_tx.send(EngineCommand::ResolveTruncatedTool {
                action,
                guide_prompt: std::mem::take(&mut self.truncated_guide_prompt),
                turn: self.current_turn_config(),
            });
        }
    }

    pub(super) fn draw_file_modal(&self, f: &mut Frame) {
        let widget = Paragraph::new(format!(
            "Press ⏎ or drag-and-drop file/directory path:\n\n> {}\n\n[⏎] Attach\n[Esc] Cancel",
            sanitize_line(&self.file_path_input)
        ))
        .block(chat_block(" Add Media File "));
        render_modal(f, 60, 20, widget);
    }

    /// Computes bottom-anchored auto-growing geometry for the prompt card,
    /// floating completion popover, and optional collapsed signature bar.
    fn compute_prompt_layout(&self, screen: Rect) -> PromptLayout {
        let max_w = screen.width.saturating_sub(2).max(1);
        let width = ((screen.width.saturating_mul(90)) / 100)
            .max(44.min(max_w))
            .min(max_w);
        let x = screen.x + screen.width.saturating_sub(width) / 2;

        // Estimate wrapped visual lines inside the prompt text area.
        let inner_w = usize::from(width.saturating_sub(4)).max(1);
        let wrapped_lines: usize = self
            .text_area
            .lines()
            .iter()
            .map(|l| {
                let w = display_width(l);
                w.div_ceil(inner_w).max(1)
            })
            .sum::<usize>()
            .max(1);

        let bottom_margin = u16::from(screen.height >= 12);
        let max_inner_h = (screen.height / 3).max(3);
        let inner_h = (wrapped_lines as u16).clamp(2, max_inner_h);
        let max_box_h = screen.height.saturating_sub(bottom_margin + 1).max(3);
        let box_h = (inner_h + 2).min(max_box_h);

        let footer_y = screen.y + screen.height.saturating_sub(bottom_margin);
        let box_y = footer_y.saturating_sub(box_h);

        let prompt_box = Rect::new(x, box_y, width, box_h);

        let avail_above = box_y.saturating_sub(screen.y);
        let popup_open = self.is_completion_popup_open();

        let (popover, signature_bar) = if popup_open && avail_above >= 3 {
            let item_count = self.prompt_completion.snapshot.candidates.len();
            let visible = item_count
                .min(MAX_POPOVER_ITEMS)
                .min(usize::from(avail_above.saturating_sub(2)))
                .max(1);
            let pop_h = visible as u16 + 2;
            let pop_y = box_y.saturating_sub(pop_h);
            (Some(Rect::new(x, pop_y, width, pop_h)), None)
        } else if self.prompt_completion.snapshot.signature.is_some() && avail_above >= 1 {
            let sig_y = box_y.saturating_sub(1);
            (None, Some(Rect::new(x, sig_y, width, 1)))
        } else {
            (None, None)
        };

        let top_y = popover
            .map(|r| r.y)
            .or_else(|| signature_bar.map(|r| r.y))
            .unwrap_or(prompt_box.y);
        let bounding = Rect::new(x, top_y, width, prompt_box.y + box_h - top_y);

        PromptLayout {
            prompt_box,
            popover,
            signature_bar,
            bounding,
        }
    }

    fn queued_attachments_badge(&self) -> Option<String> {
        let queued_images: Vec<String> = self
            .attachments
            .iter()
            .filter(|a| a.queued_for_prompt)
            .map(|a| format!("i#{}", a.id))
            .collect();
        let queued_videos: Vec<String> = self
            .video_attachments
            .iter()
            .filter(|v| v.queued_for_prompt)
            .map(|v| {
                let fps_tag = v
                    .meta
                    .fps
                    .map(|f| format!(" {:.0}fps", f))
                    .unwrap_or_default();
                format!("v#{} {}{fps_tag}", v.id, v.name)
            })
            .collect();
        let queued_audios: Vec<String> = self
            .audio_attachments
            .iter()
            .filter(|a| a.queued_for_prompt)
            .map(|a| {
                let dur_tag = a
                    .meta
                    .duration
                    .map(|d| format!(" {d:.1}s"))
                    .unwrap_or_default();
                format!("a#{} {}{dur_tag}", a.id, a.name)
            })
            .collect();

        let mut groups: Vec<(usize, &str, &str, String)> = Vec::new();
        if !queued_images.is_empty() {
            groups.push((
                queued_images.len(),
                "image",
                "images",
                queued_images.join(", "),
            ));
        }
        if !queued_videos.is_empty() {
            groups.push((
                queued_videos.len(),
                "video",
                "videos",
                queued_videos.join(", "),
            ));
        }
        if !queued_audios.is_empty() {
            groups.push((
                queued_audios.len(),
                "audio",
                "audio",
                queued_audios.join(", "),
            ));
        }
        match groups.len() {
            0 => None,
            1 => {
                let (n, singular, plural, list) = &groups[0];
                let noun = if *n == 1 { singular } else { plural };
                Some(format!(" {n} {noun} queued ({list}) "))
            }
            _ => {
                let parts: Vec<String> = groups
                    .iter()
                    .map(|(n, singular, plural, list)| {
                        let noun = if *n == 1 { singular } else { plural };
                        format!("{n} {noun} ({list})")
                    })
                    .collect();
                Some(format!(" {} queued ", parts.join(", ")))
            }
        }
    }

    fn draw_completion_popover(&mut self, f: &mut Frame, area: Rect) {
        f.render_widget(Clear, area);

        let visible_rows = usize::from(area.height.saturating_sub(2)).max(1);
        let total = self.prompt_completion.snapshot.candidates.len();
        if total == 0 {
            return;
        }
        let selected = self.prompt_completion.selected.min(total - 1);
        self.prompt_completion.selected = selected;

        if selected < self.prompt_completion.scroll {
            self.prompt_completion.scroll = selected;
        } else if selected >= self.prompt_completion.scroll + visible_rows {
            self.prompt_completion.scroll = selected + 1 - visible_rows;
        }
        let scroll = self.prompt_completion.scroll;
        let end = (scroll + visible_rows).min(total);

        let title_left = format!(" {} ({total}) ", self.prompt_completion.snapshot.title);
        let mut block = Block::default()
            .borders(Borders::ALL)
            .padding(Padding::horizontal(1))
            .border_style(Style::default().fg(theme::COMPLETION_BORDER))
            .title_top(Line::from(Span::styled(
                title_left,
                Style::default()
                    .fg(theme::MODAL_TITLE_ACCENT)
                    .add_modifier(Modifier::BOLD),
            )));

        if total > visible_rows {
            block = block.title_top(
                Line::from(Span::styled(
                    format!(" {}–{} of {total} ", scroll + 1, end),
                    Style::default().fg(theme::SIGNATURE_MUTED),
                ))
                .right_aligned(),
            );
        }

        if let Some(detail) = self
            .prompt_completion
            .snapshot
            .candidates
            .get(selected)
            .and_then(|c| c.detail.as_deref())
        {
            let max_detail = usize::from(area.width.saturating_sub(6)).max(10);
            let shown = truncate_str(detail, max_detail);
            block = block.title_bottom(Line::from(Span::styled(
                format!(" {shown} "),
                Style::default().fg(theme::COMPLETION_DETAIL),
            )));
        }

        let inner_w = usize::from(block.inner(area).width).max(1);
        let visible_slice: &[CompletionCandidate] =
            &self.prompt_completion.snapshot.candidates[scroll..end];

        let max_label_w = visible_slice
            .iter()
            .map(|c| display_width(&c.label))
            .max()
            .unwrap_or(8)
            .clamp(10, (inner_w / 3).max(12));

        let items: Vec<ListItem> = visible_slice
            .iter()
            .enumerate()
            .map(|(offset, cand)| {
                let is_sel = scroll + offset == selected;
                let marker = if is_sel { "▸ " } else { "  " };
                let marker_style = if is_sel {
                    Style::default()
                        .fg(theme::COMPLETION_SELECTED)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                let label_base = if is_sel {
                    Style::default()
                        .fg(theme::COMPLETION_SELECTED)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                let match_style = Style::default()
                    .fg(theme::COMPLETION_MATCH)
                    .add_modifier(Modifier::BOLD);

                let badge_text = format!("[{:^5}]", cand.kind.badge());
                let badge_style = Style::default().fg(candidate_badge_color(cand.kind));

                let mut spans = Vec::new();
                spans.push(Span::styled(marker, marker_style));

                let display_label = truncate_str(&cand.label, max_label_w);
                spans.extend(build_highlighted_label_spans(
                    &display_label,
                    &cand.match_indices,
                    label_base,
                    match_style,
                    max_label_w,
                ));
                spans.push(Span::raw(" "));
                spans.push(Span::styled(badge_text.clone(), badge_style));

                let used_prefix = 2 + max_label_w + 1 + display_width(&badge_text);
                let shortcut_text = cand
                    .shortcut
                    .as_deref()
                    .map(|sc| format!("  {sc}"))
                    .unwrap_or_default();
                let shortcut_w = display_width(&shortcut_text);

                if inner_w > used_prefix + 2 {
                    let avail_for_desc = inner_w.saturating_sub(used_prefix + 2).saturating_sub(
                        if inner_w > used_prefix + shortcut_w + 8 {
                            shortcut_w
                        } else {
                            0
                        },
                    );
                    if avail_for_desc > 0 && !cand.description.is_empty() {
                        let desc = truncate_str(&cand.description, avail_for_desc);
                        let desc_w = display_width(&desc);
                        let desc_style = if is_sel {
                            Style::default().fg(Color::White)
                        } else {
                            Style::default().fg(theme::COMPLETION_DESC)
                        };
                        spans.push(Span::raw("  "));
                        spans.push(Span::styled(desc, desc_style));
                        if !shortcut_text.is_empty() && inner_w > used_prefix + shortcut_w + 8 {
                            let pad = avail_for_desc.saturating_sub(desc_w);
                            if pad > 0 {
                                spans.push(Span::raw(" ".repeat(pad)));
                            }
                            spans.push(Span::styled(
                                shortcut_text,
                                Style::default().fg(theme::MODAL_HINT),
                            ));
                        }
                    } else if !shortcut_text.is_empty() && inner_w > used_prefix + shortcut_w + 2 {
                        let pad = inner_w.saturating_sub(used_prefix + shortcut_w);
                        spans.push(Span::raw(" ".repeat(pad)));
                        spans.push(Span::styled(
                            shortcut_text,
                            Style::default().fg(theme::MODAL_HINT),
                        ));
                    }
                }

                ListItem::new(Line::from(spans))
            })
            .collect();

        f.render_widget(List::new(items).block(block), area);
    }

    fn draw_signature_bar(&self, f: &mut Frame, area: Rect, sig: &SignatureHelp) {
        f.render_widget(Clear, area);
        let max_w = usize::from(area.width).max(1);

        let mut spans = vec![Span::styled(
            format!(" {}", sig.header),
            Style::default()
                .fg(prompt_mode_color(self.prompt_completion.snapshot.mode))
                .add_modifier(Modifier::BOLD),
        )];
        let mut used = 1 + display_width(&sig.header);

        if let Some(ref tag) = sig.mode_tag {
            let tag_str = format!(" [{tag}]");
            used += display_width(&tag_str);
            spans.push(Span::styled(
                tag_str,
                Style::default().fg(theme::MODAL_HINT),
            ));
        }

        for param in &sig.params {
            let tok = format!(" {}", param.text);
            let tok_w = display_width(&tok);
            if used + tok_w >= max_w.saturating_sub(2) {
                break;
            }
            used += tok_w;
            let style = if param.active {
                Style::default()
                    .fg(theme::SIGNATURE_ACTIVE)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
            } else if param.required {
                Style::default().fg(Color::White)
            } else {
                Style::default().fg(theme::SIGNATURE_MUTED)
            };
            spans.push(Span::styled(tok, style));
        }

        if let Some(ref doc) = sig.active_doc {
            let remaining = max_w.saturating_sub(used + 4);
            if remaining >= 8 {
                let shown = truncate_str(doc, remaining);
                spans.push(Span::styled(
                    format!("  — {shown}"),
                    Style::default().fg(theme::COMPLETION_DETAIL),
                ));
            }
        }

        f.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    /// Renders the toggleable prompt input as a bottom-anchored, auto-growing
    /// card with floating completion popover and inline signature help.
    pub(super) fn draw_prompt_modal(&mut self, f: &mut Frame) {
        let layout = self.compute_prompt_layout(f.area());

        if let Some(pop_area) = layout.popover {
            self.draw_completion_popover(f, pop_area);
        } else if let Some(sig_area) = layout.signature_bar
            && let Some(sig) = self.prompt_completion.snapshot.signature.clone()
        {
            self.draw_signature_bar(f, sig_area, &sig);
        }

        f.render_widget(Clear, layout.prompt_box);

        let mode = self.prompt_completion.snapshot.mode;
        let border_color = prompt_mode_color(mode);

        let mut block = Block::default()
            .borders(Borders::ALL)
            .padding(Padding::horizontal(1))
            .border_style(Style::default().fg(border_color));
        if let Some(attach_badge) = self.queued_attachments_badge() {
            block = block.title_top(Line::from(Span::styled(
                attach_badge,
                Style::default().fg(theme::MODAL_HINT),
            )));
        }
        if let Some((voice_label, voice_color)) = self.voice_status_badge() {
            block = block.title_top(
                Line::from(Span::styled(
                    format!(" {voice_label} "),
                    Style::default()
                        .fg(voice_color)
                        .add_modifier(Modifier::BOLD),
                ))
                .right_aligned(),
            );
        }
        self.text_area.set_block(block);

        let prompt_cursor_visible =
            self.term_focused && self.modal == ActiveModal::Prompt && self.cursor_blink_on;
        self.text_area
            .set_cursor_style(super::cursor_style(prompt_cursor_visible));

        f.render_widget(&self.text_area, layout.prompt_box);

        // Fish-style inline history ghost suggestion right after the cursor on
        // an unwrapped single-line prompt when no completion popover is open.
        let active_ghost = self.active_history_ghost();
        if let Some(ref ghost) = active_ghost {
            let inner_x = layout.prompt_box.x.saturating_add(2);
            let inner_y = layout.prompt_box.y.saturating_add(1);
            let inner_w = usize::from(layout.prompt_box.width.saturating_sub(4));
            let line0 = self.text_area.lines().first().map_or("", String::as_str);
            let line_w = display_width(line0);
            if line_w < inner_w
                && inner_y < layout.prompt_box.y + layout.prompt_box.height.saturating_sub(1)
            {
                let buf = f.buffer_mut();
                let mut col_offset = line_w;
                let mut is_first = true;
                for ch in ghost.chars() {
                    let mut tmp = [0u8; 4];
                    let s = ch.encode_utf8(&mut tmp);
                    let cw = display_width(s).max(1);
                    if col_offset + cw > inner_w {
                        break;
                    }
                    let cell_x = inner_x.saturating_add(col_offset as u16);
                    if let Some(cell) = buf.cell_mut((cell_x, inner_y)) {
                        cell.set_symbol(s);
                        if is_first && prompt_cursor_visible {
                            cell.set_style(
                                Style::default()
                                    .fg(theme::SIGNATURE_MUTED)
                                    .add_modifier(Modifier::REVERSED),
                            );
                        } else {
                            cell.set_style(Style::default().fg(theme::SIGNATURE_MUTED));
                        }
                    }
                    is_first = false;
                    col_offset += cw;
                }
            }
        }
    }

    pub(super) fn draw_sessions_modal(&self, f: &mut Frame) {
        let area = centered_rect(72, 62, f.area());
        f.render_widget(Clear, area);

        let recent_count = self.sessions.iter().filter(|s| !s.pinned).count();
        let pinned_count = self.sessions.iter().filter(|s| s.pinned).count();

        let (recent_style, pinned_style) = tab_styles(
            self.session_view == SessionView::Recent,
            theme::TAB_RECENT_ACTIVE,
            theme::TAB_PINNED_ACTIVE,
        );

        let pin_action_label = match self.session_view {
            SessionView::Recent => "[P] Pin",
            SessionView::Pinned => "[P] Unpin",
        };

        let header = Line::from(vec![
            Span::styled(
                "Conversations ",
                Style::default().fg(theme::MODAL_TITLE_ACCENT),
            ),
            Span::raw("│ View: ["),
            Span::styled(format!("Recent ({recent_count})"), recent_style),
            Span::raw(" / "),
            Span::styled(format!("󰐃 Pinned ({pinned_count})"), pinned_style),
            Span::raw("]"),
        ]);

        let footer_lines = vec![hint_line(format!(
            " [Tab/←/→] Switch View   {pin_action_label}   [⏎] Load   [D] Delete   [Esc] Close"
        ))];

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Fill(1),
                Constraint::Length(1),
            ])
            .split(area);

        f.render_widget(
            Paragraph::new(header).block(titled_block(" Saved Sessions (^S) ")),
            chunks[0],
        );

        let filtered = self.filtered_sessions();
        let list_title = match self.session_view {
            SessionView::Recent => " Recent Sessions ",
            SessionView::Pinned => " 󰐃 Pinned Sessions ",
        };
        let list_block =
            chat_block(list_title).border_style(Style::default().fg(theme::BORDER_MODAL_ACCENT));
        let inner_height = usize::from(list_block.inner(chunks[1]).height).max(1);

        let items: Vec<ListItem> = if filtered.is_empty() {
            let empty_msg = match self.session_view {
                SessionView::Recent => "   No recent sessions found.",
                SessionView::Pinned => {
                    "   No pinned sessions yet — press [P] on a recent session or run /pin."
                }
            };
            vec![ListItem::new(Line::from(Span::styled(
                empty_msg,
                Style::default().fg(theme::MODAL_MUTED),
            )))]
        } else {
            let scroll_offset = if self.session_idx >= inner_height {
                self.session_idx + 1 - inner_height
            } else {
                0
            };
            filtered
                .iter()
                .enumerate()
                .skip(scroll_offset)
                .take(inner_height)
                .map(|(i, s)| {
                    let is_active = !self.session_id.is_empty() && s.id == self.session_id;
                    let (prefix, style) = selection_style(i == self.session_idx, is_active);
                    let pin_badge = if s.pinned { "󰐃 " } else { "" };
                    let active = if is_active { " [active]" } else { "" };
                    ListItem::new(Line::from(Span::styled(
                        format!(
                            "{prefix}{pin_badge}{} ({} msgs){active}",
                            sanitize_line(&s.title),
                            s.messages
                        ),
                        style,
                    )))
                })
                .collect()
        };

        f.render_widget(List::new(items).block(list_block), chunks[1]);
        f.render_widget(Paragraph::new(footer_lines), chunks[2]);
    }

    pub(super) fn draw_model_modal(&self, f: &mut Frame) {
        let items: Vec<ListItem> = self
            .config
            .models
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let is_active = m.name == self.model;
                let (prefix, style) = selection_style(i == self.model_idx, is_active);
                let active = if is_active { " [active]" } else { "" };
                ListItem::new(Line::from(Span::styled(
                    format!(
                        "{prefix}{} (ctx: {}, tool max: {}KB){active}",
                        m.name,
                        m.context,
                        m.max_tool_output_size / 1024
                    ),
                    style,
                )))
            })
            .collect();

        let widget = List::new(items).block(chat_block(" Select Model (⏎=Switch, Esc=Cancel) "));
        render_modal(f, 65, 45, widget);
    }

    pub(super) fn draw_tool_modal(&self, f: &mut Frame) {
        let (preview, idx, total) = self
            .pending_tool
            .as_ref()
            .map_or(("", 1, 1), |(p, i, t)| (p.as_str(), *i, *t));

        let mut lines = format_tool_preview_lines(preview);
        lines.extend([
            Line::from(""),
            Line::from(Span::styled(
                "Optional Feedback / Note:",
                Style::default()
                    .fg(theme::MODAL_SECTION_LABEL)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(format!("> {}", sanitize_line(&self.tool_feedback))),
            Line::from(""),
        ]);
        lines.extend(
            [
                "[⏎] Approve Once",
                "[^A] Always (Session)",
                "[Esc] Decline",
                "[⇧Esc] Cancel All",
                "[↑/↓/PgUp/PgDn] Scroll",
            ]
            .into_iter()
            .map(hint_line),
        );

        let widget = Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((self.tool_scroll, 0))
            .block(
                chat_block(format!(
                    " ⚠ Tool Execution Approval Required ({idx}/{total}) "
                ))
                .border_style(Style::default().fg(theme::BORDER_MODAL_WARN)),
            );
        let area = top_right_rect(55, 55, 72, 20, f.area());
        render_modal_at(f, area, widget);
    }

    pub(super) fn draw_truncated_tool_modal(&mut self, f: &mut Frame) {
        let max_msg_lines = self.config.app.max_msg_lines;
        let Some(ref mut pending) = self.pending_truncated else {
            return;
        };

        let (pct_y, min_h) = if pending.collapsed {
            (28, 14)
        } else {
            (66, 26)
        };
        let area = top_right_rect(64, pct_y, 84, min_h, f.area());

        let raw_kb = (pending.raw_bytes / 1024).max(1);
        let max_kb = (pending.max_size / 1024).max(1);
        let full_cap_kb = (pending.full_cap_bytes / 1024).max(1);
        let captured_full_kb = (pending.raw_bytes.min(pending.full_cap_bytes) / 1024).max(1);

        let preview_lines: Vec<String> = pending.preview.lines().map(sanitize_line).collect();
        let total_content = preview_lines.len();
        let inner_h = usize::from(area.height.saturating_sub(14)).max(5);
        let max_lines = if pending.unfolded {
            inner_h
        } else {
            max_msg_lines.min(inner_h)
        };

        let mut lines = vec![
            Line::from(vec![
                Span::styled(
                    "Tool: ",
                    Style::default()
                        .fg(theme::MODAL_TITLE_ACCENT)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    sanitize_line(&pending.summary),
                    Style::default().fg(theme::TRUNCATED_SUMMARY),
                ),
                Span::styled(
                    format!(" ({})", sanitize_line(&pending.tool_name)),
                    Style::default().fg(theme::TRUNCATED_TOOL_NAME),
                ),
            ]),
            Line::from(Span::styled(
                format!(
                    "Output size (~{raw_kb} KB) exceeded the {max_kb} KB tool limit (context-padded cap: {full_cap_kb} KB).",
                ),
                Style::default()
                    .fg(theme::TRUNCATED_WARNING)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
        ];

        let mut preview_header = vec![
            Span::styled(
                format!("  ⚙ {} ", sanitize_line(&pending.summary)),
                Style::default()
                    .fg(theme::HEADER_TOOL)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "⚠ TRUNCATED ",
                Style::default()
                    .fg(theme::BADGE_TRUNCATED)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        if pending.collapsed {
            preview_header.push(Span::styled(
                format!("+{total_content}"),
                Style::default()
                    .fg(theme::BADGE_COLLAPSED)
                    .add_modifier(Modifier::ITALIC),
            ));
        }
        lines.push(Line::from(preview_header));

        if !pending.collapsed {
            let (start, end) = if total_content > max_lines {
                pending.scroll = pending.scroll.min(total_content.saturating_sub(max_lines));
                (
                    pending.scroll,
                    (pending.scroll + max_lines).min(total_content),
                )
            } else {
                pending.scroll = 0;
                (0, total_content)
            };

            if start > 0 {
                lines.push(Line::from(Span::styled(
                    format!("    ... ({start}) ..."),
                    Style::default().fg(theme::SCROLL_ELLIPSIS),
                )));
            } else {
                lines.push(Line::from(""));
            }
            for l in &preview_lines[start..end] {
                lines.push(Line::from(Span::styled(
                    format!("  {l}"),
                    Style::default().fg(theme::TRUNCATED_PREVIEW_TEXT),
                )));
            }
            if end < total_content {
                lines.push(Line::from(Span::styled(
                    format!("    ... ({}) ...", total_content - end),
                    Style::default().fg(theme::SCROLL_ELLIPSIS),
                )));
            }
        }

        lines.extend([
            Line::from(""),
            Line::from(Span::styled(
                "Optional Condensation Guidance / Note ([^X] Clear):",
                Style::default()
                    .fg(theme::MODAL_SECTION_LABEL)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(format!("> {}", sanitize_line(&self.truncated_guide_prompt))),
            Line::from(""),
            hint_line(format!("[⏎] Proceed Truncated ({max_kb}KB)")),
            hint_line(format!("[^F] Proceed Full ({captured_full_kb}KB)")),
        ]);
        lines.extend(
            [
                "[^C] Condense Truncated",
                "[^G] Condense Full",
                "[Esc/Delete] Discard Output",
                "[⇧Esc] Cancel All",
                "[Tab/Click] Fold/Unfold",
                "[↑/↓/PgUp/PgDn] Scroll",
            ]
            .into_iter()
            .map(hint_line),
        );

        let widget = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
            chat_block(format!(
                " ⚠ Tool Output Truncated ({}/{}) ",
                pending.index, pending.total
            ))
            .border_style(Style::default().fg(theme::BORDER_MODAL_DANGER)),
        );
        render_modal_at(f, area, widget);
    }

    pub(super) fn draw_confirm_cancel_modal(&self, f: &mut Frame) {
        let cancelling_generation = self.is_streaming || self.active_tool_status.is_some();
        let body = if cancelling_generation && !self.queued_messages.is_empty() {
            "Cancel the in-flight generation and discard queued messages?"
        } else if cancelling_generation {
            "Cancel the in-flight generation?"
        } else {
            "Discard queued messages?"
        };

        let lines = vec![
            Line::from(Span::styled(
                body.to_string(),
                Style::default().fg(theme::MODAL_TITLE_ACCENT),
            )),
            Line::from(""),
            hint_line("[⏎/y] Cancel generation   [Esc/n] Keep going"),
        ];

        let widget = Paragraph::new(lines).wrap(Wrap { trim: false }).block(
            chat_block(" ⚠ Confirm Cancel ")
                .border_style(Style::default().fg(theme::BORDER_MODAL_WARN)),
        );
        render_modal(f, 50, 22, widget);
    }

    pub(super) fn draw_memory_modal(&mut self, f: &mut Frame) {
        self.memory_area.set_cursor_style(super::cursor_style(
            self.term_focused && self.cursor_blink_on,
        ));
        let (status_label, status_color) = if self.memory_enabled_draft {
            ("ENABLED", theme::STATUS_ENABLED)
        } else {
            ("DISABLED", theme::STATUS_DISABLED)
        };
        let header = Line::from(vec![
            Span::styled(
                "Persistent Memory (MEMORY.md) ",
                Style::default().fg(theme::MODAL_TITLE_ACCENT),
            ),
            Span::raw("│ "),
            Span::styled(
                format!("Status: {status_label}"),
                Style::default()
                    .fg(status_color)
                    .add_modifier(Modifier::BOLD),
            ),
        ]);
        draw_editor_modal(
            f,
            " Memory (^P) ",
            header,
            &self.memory_area,
            " [^E] Toggle ON/OFF\n [^X] Clear\n [⇧⏎] Newline\n [⏎] Save & Persist\n [Esc] Cancel",
        );
    }

    fn state_modal_rect(&self, screen: Rect) -> Rect {
        if self.state_panel == StatePanel::Context && self.total_context_count() > 0 {
            centered_rect(82, 68, screen)
        } else {
            centered_rect(76, 64, screen)
        }
    }

    fn build_state_tab_bar(&self) -> Line<'static> {
        let ctx_n = self.total_context_count();

        let tabs: [(StatePanel, String); 3] = [
            (StatePanel::Config, "[1] Config".into()),
            (StatePanel::Tools, "[2] Tools".into()),
            (
                StatePanel::Context,
                if ctx_n > 0 {
                    format!("[3] Context ({ctx_n})")
                } else {
                    "[3] Context".into()
                },
            ),
        ];

        let mut spans = vec![Span::raw(" ")];
        for (i, (panel, label)) in tabs.into_iter().enumerate() {
            if i > 0 {
                spans.push(Span::styled(
                    "   ",
                    Style::default().fg(theme::TAB_INACTIVE),
                ));
            }
            let style = if self.state_panel == panel {
                Style::default()
                    .fg(theme::BORDER_MODAL_ACCENT)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
            } else {
                Style::default().fg(theme::TAB_INACTIVE)
            };
            spans.push(Span::styled(label, style));
        }
        Line::from(spans)
    }

    /// Renders the unified tabbed State Inspector (`^B`) — Config, Tools, Context.
    pub(super) fn draw_state_modal(&mut self, f: &mut Frame) {
        if self.state_panel == StatePanel::Context {
            self.draw_context_state_modal(f);
            return;
        }

        let area = self.state_modal_rect(f.area());
        f.render_widget(Clear, area);

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Fill(1),
                Constraint::Length(1),
            ])
            .split(area);

        f.render_widget(Paragraph::new(self.build_state_tab_bar()), chunks[0]);

        let accent = Style::default().fg(theme::BORDER_MODAL_ACCENT);
        let inner_w = usize::from(chunks[1].width.saturating_sub(2)).max(1);

        let (title, lines): (String, Vec<Line<'static>>) = match self.state_panel {
            StatePanel::Config => self.build_state_config_lines(inner_w),
            StatePanel::Tools => self.build_state_tool_lines(),
            StatePanel::Context => unreachable!("handled by draw_context_state_modal"),
        };

        let block = chat_block(title).border_style(accent);
        let inner_h = usize::from(block.inner(chunks[1]).height).max(1);
        let max_scroll = lines.len().saturating_sub(inner_h);
        self.state_scroll = self.state_scroll.min(max_scroll);
        let visible: Vec<Line<'static>> = lines
            .into_iter()
            .skip(self.state_scroll)
            .take(inner_h)
            .collect();
        f.render_widget(Paragraph::new(visible).block(block), chunks[1]);

        let footer = self
            .state_status_msg
            .as_deref()
            .map(|m| {
                Line::from(Span::styled(
                    format!(" {m}"),
                    Style::default().fg(theme::STATUS_ENABLED),
                ))
            })
            .unwrap_or_else(|| {
                let scroll_hint = if max_scroll > 0 {
                    "   [↑/↓] Scroll"
                } else {
                    ""
                };
                hint_line(format!(" [Tab/1-3] Tabs{scroll_hint}   [Esc/^B] Close"))
            });
        f.render_widget(Paragraph::new(vec![footer]), chunks[2]);
    }

    /// Interactive split-pane Context panel (Pinned Pages + Files/Dirs + Images + Videos + Audio):
    /// unified selectable catalog on the left, live preview + metadata on the right.
    fn draw_context_state_modal(&mut self, f: &mut Frame) {
        use super::ContextItemIdx;
        use crate::attachments::{
            ImageVisibility, compute_image_visibility, is_image_visible_to_model,
            vision_target_dims,
        };

        let page_count = self.pinned_pages.len();
        let file_only_count = self.file_attachments.iter().filter(|f| !f.is_dir).count();
        let dir_count = self.file_attachments.iter().filter(|f| f.is_dir).count();
        let img_count = self.attachments.len();
        let vid_count = self.video_attachments.len();
        let aud_count = self.audio_attachments.len();
        let total = self.total_context_count();
        let max_turns = self.config.app.max_inline_image_turns;
        let vision_max_dim = self.config.app.vision_max_dim;

        let visibilities: Vec<ImageVisibility> = self
            .attachments
            .iter()
            .map(|a| compute_image_visibility(a, &self.messages, max_turns))
            .collect();
        let queued_imgs = visibilities
            .iter()
            .filter(|v| matches!(v, ImageVisibility::Queued { .. }))
            .count();
        let pinned_imgs = visibilities
            .iter()
            .filter(|v| matches!(v, ImageVisibility::Pinned))
            .count();
        let queued_vids = self
            .video_attachments
            .iter()
            .filter(|v| v.queued_for_prompt)
            .count();
        let queued_auds = self
            .audio_attachments
            .iter()
            .filter(|a| a.queued_for_prompt)
            .count();

        let area = self.state_modal_rect(f.area());
        f.render_widget(Clear, area);

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Fill(1),
                Constraint::Length(1),
            ])
            .split(area);

        f.render_widget(Paragraph::new(self.build_state_tab_bar()), chunks[0]);

        let accent = Style::default().fg(theme::BORDER_MODAL_ACCENT);
        let title = if total == 0 {
            " Context ".to_string()
        } else {
            let mut parts = Vec::new();
            if page_count > 0 {
                let noun = if page_count == 1 { "page" } else { "pages" };
                parts.push(format!("{page_count} {noun}"));
            }
            if file_only_count > 0 {
                let noun = if file_only_count == 1 {
                    "file"
                } else {
                    "files"
                };
                parts.push(format!("{file_only_count} {noun}"));
            }
            if dir_count > 0 {
                let noun = if dir_count == 1 { "dir" } else { "dirs" };
                parts.push(format!("{dir_count} {noun}"));
            }
            if img_count > 0 {
                parts.push(format!("{img_count} img"));
            }
            if vid_count > 0 {
                parts.push(format!("{vid_count} vid"));
            }
            if aud_count > 0 {
                parts.push(format!("{aud_count} aud"));
            }
            let total_queued = queued_imgs + queued_vids + queued_auds;
            let mut extras = Vec::new();
            if total_queued > 0 {
                extras.push(format!("{total_queued} queued"));
            }
            if pinned_imgs > 0 {
                extras.push(format!("{pinned_imgs} pinned img"));
            }
            if extras.is_empty() {
                format!(" Context ({}) ", parts.join(", "))
            } else {
                format!(" Context ({} · {}) ", parts.join(", "), extras.join(", "))
            }
        };

        if total == 0 {
            let block = chat_block(title).border_style(accent);
            let empty = vec![Line::from(Span::styled(
                "No attached context — drag-and-drop a file/dir, press ^F to attach, ^V to paste, or run /pin <url>.",
                Style::default().fg(theme::STATE_EMPTY_IMAGES),
            ))];
            f.render_widget(Paragraph::new(empty).block(block), chunks[1]);
            let footer = self
                .state_status_msg
                .as_deref()
                .map(|m| {
                    Line::from(Span::styled(
                        format!(" {m}"),
                        Style::default().fg(theme::STATUS_ENABLED),
                    ))
                })
                .unwrap_or_else(|| {
                    hint_line(" [Tab/1-3] Tabs   [^V] Paste   [^F] Attach   [Esc/^B] Close")
                });
            f.render_widget(Paragraph::new(vec![footer]), chunks[2]);
            return;
        }

        self.state_context_idx = self.state_context_idx.min(total - 1);
        let selected_item = self.context_item_at(self.state_context_idx);

        let outer_block = chat_block(title).border_style(accent);
        let outer_inner = outer_block.inner(chunks[1]);
        f.render_widget(outer_block, chunks[1]);

        let split_panes = outer_inner.width >= 54;
        let (list_area, preview_area) = if split_panes {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
                .split(outer_inner);
            (cols[0], Some(cols[1]))
        } else {
            (outer_inner, None)
        };

        let list_h = usize::from(list_area.height).max(1);
        let max_scroll = total.saturating_sub(list_h);
        if self.state_context_idx < self.state_scroll {
            self.state_scroll = self.state_context_idx;
        } else if self.state_context_idx >= self.state_scroll + list_h {
            self.state_scroll = self.state_context_idx + 1 - list_h;
        }
        self.state_scroll = self.state_scroll.min(max_scroll);

        // Build unified list lines: Pages -> Files/Dirs -> Images -> Videos -> Audio.
        let mut all_lines: Vec<Line<'static>> = Vec::with_capacity(total);
        let mut cur_idx = 0usize;

        for p in &self.pinned_pages {
            let is_sel = cur_idx == self.state_context_idx;
            cur_idx += 1;
            let (prefix, base_style) = selection_style(is_sel, false);
            let id_str = format!("{prefix}p#{} ", p.id);
            let status_str = "[pin] ";
            let kind_str = "[web] ";
            let tok_str = format!(" (~{}t)", p.content.len().div_ceil(4));
            let fixed_w = id_str.chars().count()
                + status_str.chars().count()
                + kind_str.chars().count()
                + tok_str.chars().count();
            let avail_for_name = usize::from(list_area.width).saturating_sub(fixed_w + 1);
            let short_title = if p.title.chars().count() <= avail_for_name {
                p.title.clone()
            } else {
                truncate_str(&p.title, avail_for_name.saturating_sub(3))
            };
            all_lines.push(Line::from(vec![
                Span::styled(id_str, base_style),
                Span::styled(
                    status_str,
                    Style::default()
                        .fg(theme::BORDER_MODAL_ACCENT)
                        .add_modifier(if is_sel {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
                Span::styled(format!("{kind_str}{short_title}{tok_str}"), base_style),
            ]));
        }

        for f_entry in &self.file_attachments {
            let is_sel = cur_idx == self.state_context_idx;
            cur_idx += 1;
            let (prefix, base_style) = selection_style(is_sel, false);
            let (status_label, status_color) = if f_entry.is_dir {
                ("dir", theme::BORDER_MODAL_ACCENT)
            } else if f_entry.inline_pinned {
                ("inline", theme::STATUS_ENABLED)
            } else {
                ("ref", theme::MODAL_MUTED)
            };
            let id_str = format!("{prefix}{} ", f_entry.handle());
            let status_str = format!("[{status_label}] ");
            let display_name = if f_entry.is_dir {
                format!("{}/", f_entry.name)
            } else {
                f_entry.name.clone()
            };
            let fixed_w = id_str.chars().count() + status_str.chars().count();
            let avail_for_name = usize::from(list_area.width).saturating_sub(fixed_w + 1);
            let short_name = if display_name.chars().count() <= avail_for_name {
                display_name
            } else {
                truncate_str(&display_name, avail_for_name.saturating_sub(3))
            };
            all_lines.push(Line::from(vec![
                Span::styled(id_str, base_style),
                Span::styled(
                    status_str,
                    Style::default().fg(status_color).add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
                ),
                Span::styled(short_name, base_style),
            ]));
        }

        for (i, a) in self.attachments.iter().enumerate() {
            let is_sel = cur_idx == self.state_context_idx;
            cur_idx += 1;
            let (prefix, base_style) = selection_style(is_sel, false);
            let (status_label, status_color) = match visibilities[i] {
                ImageVisibility::Pinned => ("pinned", theme::STATUS_ENABLED),
                ImageVisibility::Queued { .. } => ("queued", theme::STATUS_ENABLED),
                ImageVisibility::Visible { .. } => ("visible", theme::BORDER_MODAL_ACCENT),
                ImageVisibility::Ref { .. } => ("ref", theme::MODAL_MUTED),
            };
            let lineage = a.parent_id.map(|p| format!(" ← i#{p}")).unwrap_or_default();
            let id_str = format!("{prefix}i#{} ", a.id);
            let status_str = format!("[{status_label}] ");
            let kind_str = format!("[{}] ", a.kind.as_str());
            let fixed_w = id_str.chars().count()
                + status_str.chars().count()
                + kind_str.chars().count()
                + lineage.chars().count();
            let avail_for_name = usize::from(list_area.width).saturating_sub(fixed_w + 1);
            let short_name = if a.name.chars().count() <= avail_for_name {
                a.name.clone()
            } else {
                truncate_str(&a.name, avail_for_name.saturating_sub(3))
            };
            all_lines.push(Line::from(vec![
                Span::styled(id_str, base_style),
                Span::styled(
                    status_str,
                    Style::default().fg(status_color).add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
                ),
                Span::styled(format!("{kind_str}{short_name}{lineage}"), base_style),
            ]));
        }

        for v in &self.video_attachments {
            let is_sel = cur_idx == self.state_context_idx;
            cur_idx += 1;
            let (prefix, base_style) = selection_style(is_sel, false);
            let (status_label, status_color) = if v.queued_for_prompt {
                ("queued", theme::STATUS_ENABLED)
            } else if v.sent {
                ("sent", theme::BORDER_MODAL_ACCENT)
            } else {
                ("video", theme::MODAL_MUTED)
            };
            let lineage = v.parent_id.map(|p| format!(" ← v#{p}")).unwrap_or_default();
            let id_str = format!("{prefix}v#{} ", v.id);
            let status_str = format!("[{status_label}] ");
            let kind_str = format!("[{}] ", v.kind.as_str());
            let fixed_w = id_str.chars().count()
                + status_str.chars().count()
                + kind_str.chars().count()
                + lineage.chars().count();
            let avail_for_name = usize::from(list_area.width).saturating_sub(fixed_w + 1);
            let short_name = if v.name.chars().count() <= avail_for_name {
                v.name.clone()
            } else {
                truncate_str(&v.name, avail_for_name.saturating_sub(3))
            };
            all_lines.push(Line::from(vec![
                Span::styled(id_str, base_style),
                Span::styled(
                    status_str,
                    Style::default().fg(status_color).add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
                ),
                Span::styled(format!("{kind_str}{short_name}{lineage}"), base_style),
            ]));
        }

        for a in &self.audio_attachments {
            let is_sel = cur_idx == self.state_context_idx;
            cur_idx += 1;
            let (prefix, base_style) = selection_style(is_sel, false);
            let (status_label, status_color) = if a.queued_for_prompt {
                ("queued", theme::STATUS_ENABLED)
            } else if a.sent {
                ("sent", theme::BORDER_MODAL_ACCENT)
            } else {
                ("audio", theme::MODAL_MUTED)
            };
            let lineage = a.parent_id.map(|p| format!(" ← a#{p}")).unwrap_or_default();
            let id_str = format!("{prefix}a#{} ", a.id);
            let status_str = format!("[{status_label}] ");
            let kind_str = format!("[{}] ", a.kind.as_str());
            let fixed_w = id_str.chars().count()
                + status_str.chars().count()
                + kind_str.chars().count()
                + lineage.chars().count();
            let avail_for_name = usize::from(list_area.width).saturating_sub(fixed_w + 1);
            let short_name = if a.name.chars().count() <= avail_for_name {
                a.name.clone()
            } else {
                truncate_str(&a.name, avail_for_name.saturating_sub(3))
            };
            all_lines.push(Line::from(vec![
                Span::styled(id_str, base_style),
                Span::styled(
                    status_str,
                    Style::default().fg(status_color).add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
                ),
                Span::styled(format!("{kind_str}{short_name}{lineage}"), base_style),
            ]));
        }

        let visible_lines: Vec<Line<'static>> = all_lines
            .into_iter()
            .skip(self.state_scroll)
            .take(list_h)
            .collect();
        f.render_widget(Paragraph::new(visible_lines), list_area);

        // Right pane: preview + metadata for the selected context item.
        if let Some(right_area) = preview_area {
            let right_block = Block::default()
                .borders(Borders::LEFT)
                .border_style(Style::default().fg(theme::MODAL_MUTED));
            let right_inner = right_block.inner(right_area);
            f.render_widget(right_block, right_area);

            let meta_h = 4u16.min(right_inner.height);
            let right_chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Fill(1), Constraint::Length(meta_h)])
                .split(right_inner);

            let preview_box = Rect {
                x: right_chunks[0].x.saturating_add(1),
                y: right_chunks[0].y,
                width: right_chunks[0].width.saturating_sub(2),
                height: right_chunks[0].height,
            };
            let preview_w = usize::from(preview_box.width).max(12);
            let preview_h = usize::from(preview_box.height).max(1);
            let meta_w = usize::from(right_chunks[1].width).saturating_sub(2).max(12);

            match selected_item {
                Some(ContextItemIdx::Page(i)) => {
                    let page = self.pinned_pages[i].clone();
                    self.inline_images.clear_modal_preview();
                    let snippet_lines: Vec<Line<'static>> = page
                        .content
                        .lines()
                        .take(preview_h)
                        .map(|l| {
                            Line::from(Span::styled(
                                truncate_str(l, preview_w),
                                Style::default().fg(theme::MODAL_MUTED),
                            ))
                        })
                        .collect();
                    f.render_widget(Paragraph::new(snippet_lines), preview_box);

                    let est_tok = page.content.len().div_ceil(4);
                    let meta_lines = vec![
                        Line::from(Span::styled(
                            truncate_str(
                                &format!(
                                    " p#{} · {} (~{} tok)",
                                    page.id, page.captured_kind, est_tok
                                ),
                                meta_w,
                            ),
                            Style::default()
                                .fg(theme::MODAL_TITLE_ACCENT)
                                .add_modifier(Modifier::BOLD),
                        )),
                        Line::from(Span::styled(
                            format!(" {}", truncate_str(&page.title, meta_w)),
                            Style::default().fg(theme::BORDER_MODAL_ACCENT),
                        )),
                        Line::from(Span::styled(
                            format!(" {}", truncate_str(&page.url, meta_w)),
                            Style::default().fg(theme::MODAL_MUTED),
                        )),
                    ];
                    f.render_widget(Paragraph::new(meta_lines), right_chunks[1]);
                }
                Some(ContextItemIdx::File(i)) => {
                    let f_entry = self.file_attachments[i].clone();
                    self.inline_images.clear_modal_preview();
                    if f_entry.is_dir {
                        let (entries, total_entries) = crate::file_registry::list_dir_preview(
                            &f_entry.path,
                            preview_h.saturating_sub(2).max(1),
                        );
                        let mut preview_lines = vec![Line::from(Span::styled(
                            format!("Directory ({total_entries} top-level entries):"),
                            Style::default()
                                .fg(theme::MODAL_TITLE_ACCENT)
                                .add_modifier(Modifier::BOLD),
                        ))];
                        for item in entries {
                            preview_lines.push(Line::from(Span::styled(
                                format!("  {}", truncate_str(&item, preview_w.saturating_sub(2))),
                                Style::default().fg(theme::MODAL_MUTED),
                            )));
                        }
                        if total_entries > preview_h.saturating_sub(2) {
                            preview_lines.push(Line::from(Span::styled(
                                format!(
                                    "  … ({} more)",
                                    total_entries.saturating_sub(preview_h.saturating_sub(2))
                                ),
                                Style::default().fg(theme::MODAL_MUTED),
                            )));
                        }
                        f.render_widget(Paragraph::new(preview_lines), preview_box);

                        let display_path = crate::config::format_tilde_path(&f_entry.path);
                        let meta_lines = vec![
                            Line::from(Span::styled(
                                truncate_str(
                                    &format!(
                                        " {} · directory · {total_entries} entries",
                                        f_entry.handle()
                                    ),
                                    meta_w,
                                ),
                                Style::default()
                                    .fg(theme::MODAL_TITLE_ACCENT)
                                    .add_modifier(Modifier::BOLD),
                            )),
                            Line::from(Span::styled(
                                format!(
                                    " {}",
                                    truncate_str(
                                        "read-only session root (read_file/search/repo_map/fs)",
                                        meta_w
                                    )
                                ),
                                Style::default().fg(theme::BORDER_MODAL_ACCENT),
                            )),
                            Line::from(Span::styled(
                                format!(" {}", truncate_str(&display_path, meta_w)),
                                Style::default().fg(theme::MODAL_MUTED),
                            )),
                        ];
                        f.render_widget(Paragraph::new(meta_lines), right_chunks[1]);
                    } else {
                        let raw_preview = crate::file_registry::read_preview_lines(
                            &f_entry.path,
                            preview_h,
                            16_384,
                        );
                        let preview_lines: Vec<Line<'static>> = raw_preview
                            .into_iter()
                            .map(|l| {
                                Line::from(Span::styled(
                                    truncate_str(&l, preview_w),
                                    Style::default().fg(theme::MODAL_MUTED),
                                ))
                            })
                            .collect();
                        f.render_widget(Paragraph::new(preview_lines), preview_box);

                        let (status_desc, status_color) = if f_entry.inline_pinned {
                            let capped_bytes = f_entry
                                .size_bytes
                                .min(crate::file_registry::MAX_INLINE_FILE_BYTES as u64);
                            let est_tok = (capped_bytes as usize).div_ceil(4);
                            (
                                format!("pinned inline (~{est_tok} tok live · Space/p for ref)"),
                                theme::STATUS_ENABLED,
                            )
                        } else if f_entry.is_binary {
                            (
                                "ref only (binary · readable via tools)".to_string(),
                                theme::MODAL_MUTED,
                            )
                        } else {
                            (
                                "ref only (~20 tok · Space/p to pin content inline)".to_string(),
                                theme::MODAL_MUTED,
                            )
                        };
                        let display_path = crate::config::format_tilde_path(&f_entry.path);
                        let meta_lines = vec![
                            Line::from(Span::styled(
                                truncate_str(
                                    &format!(
                                        " {} · {}",
                                        f_entry.handle(),
                                        f_entry.format_compact_meta()
                                    ),
                                    meta_w,
                                ),
                                Style::default()
                                    .fg(theme::MODAL_TITLE_ACCENT)
                                    .add_modifier(Modifier::BOLD),
                            )),
                            Line::from(Span::styled(
                                format!(" {}", truncate_str(&status_desc, meta_w)),
                                Style::default().fg(status_color),
                            )),
                            Line::from(Span::styled(
                                format!(" {}", truncate_str(&display_path, meta_w)),
                                Style::default().fg(theme::MODAL_MUTED),
                            )),
                        ];
                        f.render_widget(Paragraph::new(meta_lines), right_chunks[1]);
                    }
                }
                Some(ContextItemIdx::Image(i)) => {
                    let selected = self.attachments[i].clone();
                    let selected_vis = visibilities[i];

                    if !self.inline_images.render_modal_preview(
                        &selected.path,
                        preview_box,
                        f.buffer_mut(),
                    ) {
                        let fallback = Paragraph::new(Line::from(Span::styled(
                            "(preview unavailable)",
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                        f.render_widget(fallback, preview_box);
                    }

                    let sent_dims = vision_target_dims(selected.dimensions, vision_max_dim);
                    let dims_part = if sent_dims != selected.dimensions
                        && selected.dimensions.0 > 0
                        && selected.dimensions.1 > 0
                    {
                        format!(
                            "{}x{} → {}x{}",
                            selected.dimensions.0, selected.dimensions.1, sent_dims.0, sent_dims.1
                        )
                    } else {
                        format!("{}x{}", selected.dimensions.0, selected.dimensions.1)
                    };
                    let (status_desc, status_color) = match selected_vis {
                        ImageVisibility::Pinned => (
                            "pinned (pixels always hydrated · p to unpin)".to_string(),
                            theme::STATUS_ENABLED,
                        ),
                        ImageVisibility::Queued { also_visible: true } => (
                            "queued for next prompt (also visible in context)".to_string(),
                            theme::STATUS_ENABLED,
                        ),
                        ImageVisibility::Queued {
                            also_visible: false,
                        } => (
                            "queued for next prompt (pixels will be sent)".to_string(),
                            theme::STATUS_ENABLED,
                        ),
                        ImageVisibility::Visible {
                            last_sent_user_turn,
                            turns_until_prune: Some(n),
                        } => {
                            let noun = if n == 1 { "turn" } else { "turns" };
                            (
                                format!(
                                    "visible to model (turn {last_sent_user_turn} · {n} image {noun} left · p to pin)"
                                ),
                                theme::BORDER_MODAL_ACCENT,
                            )
                        }
                        ImageVisibility::Visible {
                            last_sent_user_turn,
                            turns_until_prune: None,
                        } => (
                            format!("visible to model (turn {last_sent_user_turn})"),
                            theme::BORDER_MODAL_ACCENT,
                        ),
                        ImageVisibility::Ref {
                            pruned_from_user_turn: Some(turn),
                        } => (
                            format!("ref only (turn {turn}, pruned · Space queue / p pin)"),
                            theme::MODAL_MUTED,
                        ),
                        ImageVisibility::Ref {
                            pruned_from_user_turn: None,
                        } => (
                            "ref only (pixels not sent · Space queue / p pin)".to_string(),
                            theme::MODAL_MUTED,
                        ),
                    };
                    let lineage_part = selected
                        .parent_id
                        .map(|p| format!(" · ← i#{p}"))
                        .unwrap_or_default();
                    let display_path = crate::config::format_tilde_path(&selected.path);
                    let meta_lines = vec![
                        Line::from(Span::styled(
                            format!(
                                " i#{} · {} · {dims_part} ({}KB)",
                                selected.id,
                                selected.kind.as_str(),
                                selected.size_kb
                            ),
                            Style::default()
                                .fg(theme::MODAL_TITLE_ACCENT)
                                .add_modifier(Modifier::BOLD),
                        )),
                        Line::from(Span::styled(
                            format!(
                                " {}",
                                truncate_str(&format!("{status_desc}{lineage_part}"), meta_w)
                            ),
                            Style::default().fg(status_color),
                        )),
                        Line::from(Span::styled(
                            format!(" {}", truncate_str(&display_path, meta_w)),
                            Style::default().fg(theme::MODAL_MUTED),
                        )),
                    ];
                    f.render_widget(Paragraph::new(meta_lines), right_chunks[1]);
                }
                Some(ContextItemIdx::Video(i)) => {
                    let vid = self.video_attachments[i].clone();
                    let preview_png = self
                        .inline_images
                        .copyable_image_path(&vid.path, super::markdown::InlineMediaKind::Video)
                        .or_else(|| vid.last_frame_path.clone());
                    let rendered = preview_png.as_deref().is_some_and(|p| {
                        self.inline_images
                            .render_modal_preview(p, preview_box, f.buffer_mut())
                    });
                    if !rendered {
                        let fallback = Paragraph::new(Line::from(Span::styled(
                            "(video preview pending — press [o] to play)",
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                        f.render_widget(fallback, preview_box);
                    }

                    let meta_compact = vid.meta.format_compact();
                    let header_meta = if meta_compact.is_empty() {
                        format!(" v#{} · {}", vid.id, vid.kind.as_str())
                    } else {
                        format!(" v#{} · {} · {meta_compact}", vid.id, vid.kind.as_str())
                    };
                    let (status_desc, status_color) = if vid.queued_for_prompt {
                        (
                            "queued for next prompt (Space to unqueue)",
                            theme::STATUS_ENABLED,
                        )
                    } else if vid.sent {
                        (
                            "sent in session (Space to re-queue)",
                            theme::BORDER_MODAL_ACCENT,
                        )
                    } else {
                        ("tracked in session (Space to queue)", theme::MODAL_MUTED)
                    };
                    let lineage_part = vid
                        .parent_id
                        .map(|p| format!(" · ← v#{p}"))
                        .unwrap_or_default();
                    let display_path = crate::config::format_tilde_path(&vid.path);
                    let meta_lines = vec![
                        Line::from(Span::styled(
                            truncate_str(&header_meta, meta_w),
                            Style::default()
                                .fg(theme::MODAL_TITLE_ACCENT)
                                .add_modifier(Modifier::BOLD),
                        )),
                        Line::from(Span::styled(
                            format!(
                                " {}",
                                truncate_str(&format!("{status_desc}{lineage_part}"), meta_w)
                            ),
                            Style::default().fg(status_color),
                        )),
                        Line::from(Span::styled(
                            format!(" {}", truncate_str(&display_path, meta_w)),
                            Style::default().fg(theme::MODAL_MUTED),
                        )),
                    ];
                    f.render_widget(Paragraph::new(meta_lines), right_chunks[1]);
                }
                Some(ContextItemIdx::Audio(i)) => {
                    let aud = self.audio_attachments[i].clone();
                    self.inline_images.clear_modal_preview();
                    let mut preview_lines = vec![
                        Line::from(Span::styled(
                            "Audio track",
                            Style::default()
                                .fg(theme::MODAL_TITLE_ACCENT)
                                .add_modifier(Modifier::BOLD),
                        )),
                        Line::from(Span::styled(
                            truncate_str(&aud.name, meta_w),
                            Style::default(),
                        )),
                        Line::from(""),
                    ];
                    if let Some(ref codec) = aud.meta.codec {
                        preview_lines.push(Line::from(Span::styled(
                            format!("Codec:       {codec}"),
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                    }
                    if let Some(sr) = aud.meta.sample_rate {
                        let sr_label = if sr.is_multiple_of(1000) {
                            format!("{} kHz", sr / 1000)
                        } else {
                            format!("{:.1} kHz", f64::from(sr) / 1000.0)
                        };
                        preview_lines.push(Line::from(Span::styled(
                            format!("Sample rate: {sr_label}"),
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                    }
                    if let Some(ch) = aud.meta.channels {
                        let ch_label = match ch {
                            1 => "mono".to_string(),
                            2 => "stereo".to_string(),
                            n => format!("{n} channels"),
                        };
                        preview_lines.push(Line::from(Span::styled(
                            format!("Channels:    {ch_label}"),
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                    }
                    if let Some(dur) = aud.meta.duration {
                        preview_lines.push(Line::from(Span::styled(
                            format!("Duration:    {dur:.2}s"),
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                    }
                    if let Some(br) = aud.meta.bit_rate {
                        preview_lines.push(Line::from(Span::styled(
                            format!("Bitrate:     {} kbps", br / 1000),
                            Style::default().fg(theme::MODAL_MUTED),
                        )));
                    }
                    preview_lines.push(Line::from(""));
                    preview_lines.push(Line::from(Span::styled(
                        "(press [o] to play in mpv)",
                        Style::default().fg(theme::MODAL_MUTED),
                    )));
                    f.render_widget(Paragraph::new(preview_lines), preview_box);

                    let meta_compact = aud.meta.format_compact();
                    let header_meta = if meta_compact.is_empty() {
                        format!(" a#{} · {}", aud.id, aud.kind.as_str())
                    } else {
                        format!(" a#{} · {} · {meta_compact}", aud.id, aud.kind.as_str())
                    };
                    let (status_desc, status_color) = if aud.queued_for_prompt {
                        (
                            "queued for next prompt (Space to unqueue)",
                            theme::STATUS_ENABLED,
                        )
                    } else if aud.sent {
                        (
                            "sent in session (Space to re-queue)",
                            theme::BORDER_MODAL_ACCENT,
                        )
                    } else {
                        ("tracked in session (Space to queue)", theme::MODAL_MUTED)
                    };
                    let lineage_part = aud
                        .parent_id
                        .map(|p| format!(" · ← a#{p}"))
                        .unwrap_or_default();
                    let display_path = crate::config::format_tilde_path(&aud.path);
                    let meta_lines = vec![
                        Line::from(Span::styled(
                            truncate_str(&header_meta, meta_w),
                            Style::default()
                                .fg(theme::MODAL_TITLE_ACCENT)
                                .add_modifier(Modifier::BOLD),
                        )),
                        Line::from(Span::styled(
                            format!(
                                " {}",
                                truncate_str(&format!("{status_desc}{lineage_part}"), meta_w)
                            ),
                            Style::default().fg(status_color),
                        )),
                        Line::from(Span::styled(
                            format!(" {}", truncate_str(&display_path, meta_w)),
                            Style::default().fg(theme::MODAL_MUTED),
                        )),
                    ];
                    f.render_widget(Paragraph::new(meta_lines), right_chunks[1]);
                }
                None => {}
            }
        }

        let scroll_hint = if max_scroll > 0 {
            "   [↑/↓] Scroll"
        } else {
            ""
        };
        let footer = self
            .state_status_msg
            .as_deref()
            .map(|m| {
                Line::from(Span::styled(
                    format!(" {m}"),
                    Style::default().fg(theme::STATUS_ENABLED),
                ))
            })
            .unwrap_or_else(|| match selected_item {
                Some(ContextItemIdx::Page(_)) => hint_line(format!(
                    " [Tab/1-3] Tabs{scroll_hint}   [o/⏎] Open   [y] Copy URL   [d] Unpin   [Esc] Close"
                )),
                Some(ContextItemIdx::File(i)) => {
                    let f_entry = &self.file_attachments[i];
                    let pin_hint = if f_entry.is_dir || f_entry.is_binary {
                        ""
                    } else if f_entry.inline_pinned {
                        "   [Space/p] Ref"
                    } else {
                        "   [Space/p] Pin inline"
                    };
                    hint_line(format!(
                        " [Tab/1-3] Tabs{scroll_hint}{pin_hint}   [⏎] Insert {}   [o] Open   [d] Remove   [Esc] Close",
                        f_entry.handle()
                    ))
                }
                Some(ContextItemIdx::Image(i)) => {
                    let sel = &self.attachments[i];
                    let selected_is_visible =
                        is_image_visible_to_model(sel.id, &sel.name, &self.messages, max_turns);
                    let remove_hint = if selected_is_visible {
                        ""
                    } else {
                        "   [d] Remove"
                    };
                    let pin_label = if sel.pinned { "Unpin" } else { "Pin" };
                    hint_line(format!(
                        " [Tab/1-3] Tabs{scroll_hint}   [Space] Queue   [p] {pin_label}   [⏎] Insert i#{}   [o] Open{remove_hint}",
                        sel.id
                    ))
                }
                Some(ContextItemIdx::Video(i)) => {
                    let vid = &self.video_attachments[i];
                    hint_line(format!(
                        " [Tab/1-3] Tabs{scroll_hint}   [Space] Queue   [⏎] Insert v#{}   [o] Play   [d] Remove   [Esc] Close",
                        vid.id
                    ))
                }
                Some(ContextItemIdx::Audio(i)) => {
                    let aud = &self.audio_attachments[i];
                    hint_line(format!(
                        " [Tab/1-3] Tabs{scroll_hint}   [Space] Queue   [⏎] Insert a#{}   [y] Copy path   [o] Play   [d] Remove",
                        aud.id
                    ))
                }
                None => hint_line(" [Tab/1-3] Tabs   [Esc/^B] Close"),
            });
        f.render_widget(Paragraph::new(vec![footer]), chunks[2]);
    }

    /// Hotkey, sigil, & slash-command reference modal (Ctrl+/ or `/help`).
    pub(super) fn draw_help_modal(&mut self, f: &mut Frame) {
        use super::command_spec::{COMMAND_SPECS, CommandCategory};

        let area = centered_rect(78, 72, f.area());
        f.render_widget(Clear, area);

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Fill(1), Constraint::Length(1)])
            .split(area);

        let accent = Style::default().fg(theme::BORDER_MODAL_ACCENT);
        let block = chat_block(" Keyboard Shortcuts & Commands (^/) ").border_style(accent);
        let inner_h = usize::from(block.inner(chunks[0]).height).max(1);

        let section = |title: &str| {
            Line::from(Span::styled(
                title.to_string(),
                Style::default()
                    .fg(theme::MODAL_SECTION_LABEL)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            ))
        };
        let entry = |keys: &str, desc: &str| {
            Line::from(vec![
                Span::styled(
                    format!("  {keys:<18}"),
                    Style::default()
                        .fg(theme::MODAL_TITLE_ACCENT)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(desc.to_string()),
            ])
        };

        let mut lines = vec![Line::from("")];
        lines.push(section(" Input Sigils "));
        lines.extend([
            entry(
                "/<cmd>",
                "App command (palette, panels, session, workspace)",
            ),
            entry(
                ":<tool>",
                "Manual tool call — local only (e.g. :git status, :read_file src/main.rs)",
            ),
            entry(
                "::<tool>",
                "Manual tool call — adds output to model context (+CTX)",
            ),
            entry(
                "@<skill>",
                "Invoke a skill or multi-step workflow (e.g. @review)",
            ),
            entry("!<cmd>", "Shell command in workspace root — local only"),
            entry(
                "!!<cmd>",
                "Shell command in workspace root — adds output to context (+CTX)",
            ),
            entry(
                "i#N / v#N / a#N",
                "Inline image (i#1), video (v#1), or audio (a#1) mention anywhere in prompt",
            ),
            Line::from(""),
        ]);
        lines.push(section(" Global "));
        lines.extend([
            entry("^Q", "Quit"),
            entry("^/", "Toggle this help"),
            entry("Tab", "Open the prompt overlay"),
            entry("Esc", "Close modal / cancel generation"),
            entry("PgUp/PgDn", "Scroll conversation"),
            entry("Alt+↑/↓", "Scroll conversation (3 lines)"),
            entry("⇧↑ / ⇧↓", "Jump to top / bottom"),
            Line::from(""),
        ]);
        lines.push(section(" Prompt (while composing) "));
        lines.extend([
            entry("⏎", "Send message (or confirm completion)"),
            entry("⇧⏎", "Insert newline"),
            entry("Tab / ⇧Tab", "Accept completion / cycle popup"),
            entry(
                "↑/↓",
                "Select completion (when popup open) or prompt history",
            ),
            entry("Esc", "Dismiss completion popup, then close prompt"),
            entry("^C", "Clear the prompt"),
            Line::from(""),
        ]);
        lines.push(section(" Global shortcuts (also work in prompt) "));
        lines.extend([
            entry("^S", "Sessions browser"),
            entry("^N", "Model selector"),
            entry(
                "^B",
                "State Inspector (Config / Tools / Context — Tab or 1-3)",
            ),
            entry("^P", "Persistent memory"),
            entry("^G", "Voice input toggle (flush while speaking)"),
            entry("^T", "Toggle tools on/off"),
            entry("^V", "Paste clipboard image"),
            entry("^F", "Import image / video file"),
            entry("^X", "Clear session images"),
            entry("^R", "Reset chat"),
            Line::from(""),
        ]);
        lines.push(section(" Tool approval modal "));
        lines.extend([
            entry("⏎", "Approve once"),
            entry("^A", "Always approve (session)"),
            entry("Esc", "Decline with feedback"),
            entry("⇧Esc", "Cancel all pending"),
            Line::from(""),
        ]);
        lines.push(section(" Truncated tool output modal "));
        lines.extend([
            entry("⏎", "Proceed truncated"),
            entry("^F", "Proceed full"),
            entry("^C", "Condense truncated"),
            entry("^G", "Condense full"),
            entry("Del/Esc", "Discard output"),
            entry("Tab", "Fold / unfold preview"),
            Line::from(""),
        ]);

        for &cat in CommandCategory::ALL {
            lines.push(section(&format!(" Commands — {} ", cat.label())));
            for spec in COMMAND_SPECS.iter().filter(|s| s.category == cat) {
                let mut spans = vec![
                    Span::styled(
                        format!("  /{:<17}", spec.name),
                        Style::default()
                            .fg(theme::MODAL_TITLE_ACCENT)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(spec.summary),
                ];
                if let Some(sc) = spec.shortcut {
                    spans.push(Span::styled(
                        format!("  [{sc}]"),
                        Style::default().fg(theme::MODAL_HINT),
                    ));
                }
                lines.push(Line::from(spans));
            }
            lines.push(Line::from(""));
        }

        let max_scroll = lines.len().saturating_sub(inner_h);
        self.help_scroll = self.help_scroll.min(max_scroll);
        let visible: Vec<Line<'static>> = lines
            .into_iter()
            .skip(self.help_scroll)
            .take(inner_h)
            .collect();
        f.render_widget(Paragraph::new(visible).block(block), chunks[0]);

        let scroll_hint = if max_scroll > 0 {
            "   [↑/↓] Scroll"
        } else {
            ""
        };
        let footer_lines = vec![hint_line(format!(
            " [Esc/q/^B] Close{scroll_hint}   /help reopens this reference"
        ))];
        f.render_widget(Paragraph::new(footer_lines), chunks[1]);
    }

    /// In-app Activity & Logs modal (`/logs`).
    pub(super) fn draw_logs_modal(&mut self, f: &mut Frame) {
        use crate::engine::ActivityLogLevel;

        let area = centered_rect(82, 74, f.area());
        f.render_widget(Clear, area);

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Fill(1), Constraint::Length(1)])
            .split(area);

        let title = format!(
            " Activity & Logs ({}/{}) ",
            self.activity_logs.len(),
            super::MAX_ACTIVITY_LOGS
        );
        let accent = Style::default().fg(theme::BORDER_MODAL_ACCENT);
        let block = chat_block(title).border_style(accent);
        let inner = block.inner(chunks[0]);
        let inner_h = usize::from(inner.height).max(1);
        let inner_w = usize::from(inner.width).max(1);

        let mut lines: Vec<Line<'static>> = Vec::new();
        if self.activity_logs.is_empty() {
            let log_path = crate::config::expand_tilde(&self.config.app.history_dir)
                .join("logs")
                .join("archon.log");
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  No activity recorded yet.",
                Style::default().fg(theme::MODAL_MUTED),
            )));
            lines.push(Line::from(Span::styled(
                "  Quiet tool outputs (e.g. :tts speak), background job events, and errors appear here.",
                Style::default().fg(theme::MODAL_MUTED),
            )));
            lines.push(Line::from(""));
            lines.push(Line::from(vec![
                Span::styled(
                    "  File log: ",
                    Style::default().fg(theme::MODAL_SECTION_LABEL),
                ),
                Span::raw(sanitize_line(&log_path.display().to_string())),
            ]));
        } else {
            for entry in &self.activity_logs {
                let (level_str, level_color) = match entry.level {
                    ActivityLogLevel::Info => ("INFO", theme::STATUS_ENABLED),
                    ActivityLogLevel::Warn => ("WARN", theme::MODAL_HINT),
                    ActivityLogLevel::Error => ("ERR ", theme::HEADER_ERROR),
                };
                let src = sanitize_line(&entry.source);
                let prefix_plain = format!("{} {level_str} [{src}] ", entry.timestamp);
                let prefix_w = display_width(&prefix_plain);
                let msg_w = inner_w.saturating_sub(prefix_w).max(16);
                let wrap_opts = textwrap::Options::new(msg_w).break_words(true);
                let indent = " ".repeat(prefix_w.min(inner_w.saturating_sub(1)));

                let mut first = true;
                for raw_line in entry.message.lines() {
                    let clean = sanitize_line(raw_line);
                    let wrapped = textwrap::wrap(&clean, &wrap_opts);
                    let iter = if wrapped.is_empty() {
                        vec![std::borrow::Cow::Borrowed("")]
                    } else {
                        wrapped
                    };
                    for part in iter {
                        if first {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    format!("{} ", entry.timestamp),
                                    Style::default().fg(theme::MODAL_MUTED),
                                ),
                                Span::styled(
                                    format!("{level_str} "),
                                    Style::default()
                                        .fg(level_color)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(
                                    format!("[{src}] "),
                                    Style::default()
                                        .fg(theme::TOOL_PATH_LABEL)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::raw(part.into_owned()),
                            ]));
                            first = false;
                        } else {
                            lines.push(Line::from(vec![
                                Span::raw(indent.clone()),
                                Span::raw(part.into_owned()),
                            ]));
                        }
                    }
                }
                if first {
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("{} ", entry.timestamp),
                            Style::default().fg(theme::MODAL_MUTED),
                        ),
                        Span::styled(
                            format!("{level_str} "),
                            Style::default()
                                .fg(level_color)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("[{src}]"),
                            Style::default()
                                .fg(theme::TOOL_PATH_LABEL)
                                .add_modifier(Modifier::BOLD),
                        ),
                    ]));
                }
            }
        }

        let max_scroll = lines.len().saturating_sub(inner_h);
        if self.logs_follow_tail {
            self.logs_scroll = max_scroll;
        } else if self.logs_scroll >= max_scroll {
            self.logs_scroll = max_scroll;
            self.logs_follow_tail = true;
        }
        let visible: Vec<Line<'static>> = lines
            .into_iter()
            .skip(self.logs_scroll)
            .take(inner_h)
            .collect();
        f.render_widget(Paragraph::new(visible).block(block), chunks[0]);

        let scroll_hint = if max_scroll > 0 {
            "   [↑/↓/PgUp/PgDn] Scroll   [Home/End] Top/Tail"
        } else {
            ""
        };
        let footer_lines = vec![hint_line(format!(
            " [Esc/q] Close   [c] Clear{scroll_hint}   /logs"
        ))];
        f.render_widget(Paragraph::new(footer_lines), chunks[1]);
    }

    pub(super) fn draw_context_menu(&self, f: &mut Frame, menu: &super::ContextMenu) {
        let area = menu.rect(f.area());
        let items: Vec<ListItem> = menu
            .actions
            .iter()
            .enumerate()
            .map(|(i, action)| {
                let (prefix, style) = selection_style(i == menu.selected, false);
                ListItem::new(Line::from(Span::styled(
                    format!("{prefix}{}", action.label()),
                    style,
                )))
            })
            .collect();

        let block = titled_block("").border_style(Style::default().fg(theme::BORDER_MODAL_ACCENT));
        render_modal_at(f, area, List::new(items).block(block));
    }
}

fn draw_editor_modal(
    f: &mut Frame,
    title: &'static str,
    header_line: Line<'_>,
    editor: &ratatui_textarea::TextArea<'static>,
    footer_text: &'static str,
) {
    let area = centered_rect(75, 60, f.area());
    f.render_widget(Clear, area);

    let footer_lines: Vec<Line> = footer_text.split('\n').map(hint_line).collect();

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            // `Fill(1)` has the lowest layout priority — the header/footer
            // `Length` rows are satisfied first, then the editor absorbs only
            // the remainder. `Min(6)` instead claims *all* leftover space,
            // which on a short terminal can squeeze the hint bar to zero.
            Constraint::Fill(1),
            Constraint::Length(footer_lines.len() as u16),
        ])
        .split(area);

    f.render_widget(
        Paragraph::new(header_line).block(titled_block(title)),
        chunks[0],
    );
    f.render_widget(editor, chunks[1]);
    f.render_widget(Paragraph::new(footer_lines), chunks[2]);
}
