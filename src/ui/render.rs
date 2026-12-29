use super::{
    ActiveModal, CodeCopyButton, ForkButton, KnowledgeFoldButton, Link, MsgUiState, PreserveButton,
    StyledMessage, TuiApp, images,
    markdown::{
        RenderedMarkdown, extract_code_block_from, is_opening_code_fence,
        render_markdown_with_links, spans_display_width,
    },
    theme,
};
use crate::{
    session::{ChatMessage, truncate_str},
    skills::{self, SkillDefinition},
    tools::{self, ToolCall},
};
use ratatui::{
    Frame,
    layout::{Rect, Size},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::Paragraph,
};
use std::path::Path;
use textwrap::core::display_width;

/// Horizontal columns occupied by the leading `"  "` body indent before message text.
const MESSAGE_BODY_INDENT_WIDTH: usize = 2;

pub(super) fn sanitize_line(s: &str) -> String {
    s.replace(['\r', '\u{fe0f}'], "").replace('\t', "    ")
}

fn message_can_carry_tool_brief(m: &ChatMessage) -> bool {
    (m.role == "local" && m.tool_name.as_deref() == Some("/tools"))
        || (m.role == "tool" && m.tool_name.as_deref() == Some(tools::LOAD_TOOLS_NAME))
        || (m.role == "local"
            && m.tool_name
                .as_deref()
                .is_some_and(|s| s == tools::LOAD_TOOLS_NAME || s.starts_with("load_tools ")))
}

fn format_tool_display(messages: &[ChatMessage], tool_msg_idx: usize, m: &ChatMessage) -> String {
    let body = sanitize_line(&m.content);
    let Some(call) = find_associated_tool_call(messages, tool_msg_idx) else {
        return body;
    };
    if call
        .function
        .arguments
        .as_object()
        .is_none_or(|o| o.is_empty())
    {
        return body;
    }

    sanitize_line(&tools::tool_format_result(
        &call.function.name,
        &call.function.arguments,
        &body,
        m.is_error,
    ))
}

pub(super) fn format_assistant_display(m: &ChatMessage) -> String {
    let mut text = sanitize_line(&m.content);
    if text.trim().is_empty()
        && m.tool_calls.as_ref().is_none_or(Vec::is_empty)
        && m.thoughts.as_ref().is_some_and(|t| !t.is_empty())
    {
        text = String::from("*[Model produced internal thoughts without a final response]*");
    }
    text
}

fn find_associated_tool_call(messages: &[ChatMessage], tool_msg_idx: usize) -> Option<&ToolCall> {
    let mut offset = 0usize;
    for m in messages[..tool_msg_idx].iter().rev() {
        match m.role.as_str() {
            "tool" => offset += 1,
            "error" => continue,
            "assistant" => return m.tool_calls.as_ref()?.get(offset),
            _ => break,
        }
    }
    None
}

fn is_message_header_line(line: &Line<'_>) -> bool {
    line.spans
        .first()
        .is_some_and(|s| s.content.starts_with("▸ "))
}

fn image_badge(m: &ChatMessage) -> String {
    if let Some(ids) = m.image_ids.as_ref().filter(|v| !v.is_empty()) {
        let handles: Vec<String> = ids.iter().map(|id| format!("i#{id}")).collect();
        return format!(" [{}]", handles.join(", "));
    }
    m.images
        .as_ref()
        .filter(|v| !v.is_empty())
        .map_or_else(String::new, |v| format!(" [+{} img]", v.len()))
}

impl TuiApp {
    /// Whether the next *rendered* block after message `i` is a tool call.
    ///
    /// The render loop skips assistant messages that have no content, so we
    /// walk past those to find the block that will actually be drawn.
    fn next_rendered_is_tool(&self, i: usize) -> bool {
        for j in (i + 1)..self.messages.len() {
            let m = &self.messages[j];
            if m.role == "assistant"
                && self
                    .styled_messages
                    .get(j)
                    .is_some_and(StyledMessage::is_empty)
            {
                continue;
            }
            return matches!(m.role.as_str(), "tool" | "hook");
        }
        false
    }

    fn message_header(&self, idx: usize) -> Vec<Span<'static>> {
        let m = &self.messages[idx];
        let primary = |label: String, color: Color| {
            vec![Span::styled(
                format!("▸ {label} "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            )]
        };

        match m.role.as_str() {
            "user" => primary(format!("USER{}", image_badge(m)), theme::HEADER_USER),
            "assistant" => primary("ARCHON".to_string(), theme::HEADER_ASSISTANT),
            "error" => primary("⚠ ERROR".to_string(), theme::HEADER_ERROR),
            "local" => {
                // Out-of-context output is ephemeral (the model never sees it),
                // so the whole block gets a distinct background tint instead of
                // a text badge (see render_message_block_with_knowledge).
                let is_loop_guard = m.tool_name.as_deref() == Some("LoopGuard");
                let mut spans = match m.tool_name.as_deref() {
                    // LoopGuard intervention banners get a dedicated, eye-catching header.
                    Some("LoopGuard") => primary("🛑 LOOPGUARD".to_string(), theme::HEADER_ERROR),
                    Some(summary) => primary(
                        sanitize_line(&format!("TOOL [{summary}]")),
                        theme::HEADER_LOCAL,
                    ),
                    None => primary("SHELL".to_string(), theme::HEADER_LOCAL),
                };
                if !m.include_in_context && !is_loop_guard {
                    for span in &mut spans {
                        span.style = span.style.bg(theme::BG_NO_CONTEXT);
                    }
                }
                spans
            }
            "tool" => {
                let call = find_associated_tool_call(&self.messages, idx);
                let summary = call
                    .map(tools::call_signature)
                    .or_else(|| m.tool_name.clone())
                    .unwrap_or_else(|| "tool".to_string());
                let (glyph, color) = if m.is_error {
                    ("⚠", theme::HEADER_ERROR)
                } else if m.is_declined {
                    ("⊘", theme::HEADER_TOOL_DECLINED)
                } else {
                    ("⚙", theme::HEADER_TOOL)
                };
                let mut spans = vec![Span::styled(
                    format!("  {glyph} {} ", sanitize_line(&summary)),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                )];

                if let Some(call) = call
                    && let Some(label) =
                        tools::tool_header_label(&call.function.name, &call.function.arguments)
                {
                    let path_style = Style::default()
                        .fg(theme::TOOL_PATH_LABEL)
                        .add_modifier(Modifier::BOLD);
                    spans.push(Span::styled(sanitize_line(&label), path_style));
                    spans.push(Span::raw(" "));
                }

                spans
            }
            "hook" => {
                let summary = m.tool_name.as_deref().unwrap_or("hook");
                vec![Span::styled(
                    format!("  ⚡ HOOK [{}] ", sanitize_line(summary)),
                    Style::default()
                        .fg(theme::HEADER_HOOK)
                        .add_modifier(Modifier::BOLD),
                )]
            }
            _ => primary("SYS".to_string(), theme::HEADER_SYSTEM),
        }
    }

    fn rebuild_styled_messages(&mut self, available_width: usize, options: &textwrap::Options<'_>) {
        if self.last_wrap_width != available_width {
            self.styled_messages.clear();
            self.stream_cache.clear();
            self.stream_dirty = true;
            self.last_wrap_width = available_width;
        }

        if self.styled_messages.len() > self.messages.len() {
            self.styled_messages.truncate(self.messages.len());
        }

        if self.styled_messages.len() < self.messages.len() {
            let start_idx = self.styled_messages.len();
            self.styled_messages
                .reserve(self.messages.len() - start_idx);
            for (i, m) in self.messages.iter().enumerate().skip(start_idx) {
                let formatted = if m.role == "assistant" {
                    format_assistant_display(m)
                } else if m.role == "tool" {
                    format_tool_display(&self.messages, i, m)
                } else {
                    sanitize_line(&m.content)
                };

                let (body_raw, knowledge_raw) = if message_can_carry_tool_brief(m) {
                    let (body, kb) = tools::knowledge::split_trailing_working_knowledge(&formatted);
                    (body, kb)
                } else {
                    (formatted.as_str(), None)
                };

                let body = if body_raw.trim().is_empty() {
                    RenderedMarkdown::default()
                } else {
                    render_markdown_with_links(body_raw, options)
                };
                let knowledge = knowledge_raw
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| render_markdown_with_links(s, options));

                self.styled_messages.push(StyledMessage { body, knowledge });
            }
        }
    }

    fn render_streaming_or_tool_status(
        &mut self,
        options: &textwrap::Options<'_>,
        lines: &mut Vec<Line<'static>>,
        image_bounds: Size,
        workspace_root: &Path,
    ) {
        if self.is_streaming {
            let i = self.messages.len();

            if self.stream_dirty {
                self.stream_cache
                    .update(&self.streaming_text, options, false);
                self.stream_dirty = false;
            }

            // While the model is still thinking (no visible text yet), show an
            // animated "Thinking…" processing indicator inline with the header
            // instead of as a separate body line. Once real text starts
            // streaming, render it in full.
            let thinking = self.streaming_text.is_empty();
            let mut header_spans: Vec<Span<'static>> = vec![Span::styled(
                "▸ ARCHON ",
                Style::default()
                    .fg(theme::HEADER_ASSISTANT)
                    .add_modifier(Modifier::BOLD),
            )];

            let styled_stream = if thinking {
                // Append the spinner + label directly to the header line so it
                // sits on the same visual level as "ARCHON".
                header_spans.push(Span::styled(
                    format!(
                        " {} Thinking…",
                        Self::thinking_spinner(self.spinner_started_at)
                    ),
                    Style::default()
                        .fg(theme::STREAMING_THINKING)
                        .add_modifier(Modifier::ITALIC),
                ));
                RenderedMarkdown::default()
            } else {
                // Keep the spinner visible while text is still streaming.
                header_spans.push(Span::styled(
                    format!(" {}", Self::thinking_spinner(self.spinner_started_at)),
                    Style::default()
                        .fg(theme::STREAMING_THINKING)
                        .add_modifier(Modifier::ITALIC),
                ));
                RenderedMarkdown {
                    lines: std::mem::take(&mut self.stream_cache.lines),
                    links: std::mem::take(&mut self.stream_cache.links),
                    media: std::mem::take(&mut self.stream_cache.media),
                }
            };

            self.render_message_block(
                i,
                header_spans,
                false,
                &styled_stream,
                lines,
                false,
                image_bounds,
                workspace_root,
            );

            if !thinking {
                self.stream_cache.lines = styled_stream.lines;
                self.stream_cache.links = styled_stream.links;
                self.stream_cache.media = styled_stream.media;
            }
        } else if let Some(ref tool_status) = self.active_tool_status {
            let i = self.messages.len();
            let start_visual = lines.len();
            lines.push(Line::from(vec![Span::styled(
                format!("  {} ", sanitize_line(tool_status)),
                Style::default()
                    .fg(theme::HEADER_TOOL)
                    .add_modifier(Modifier::BOLD),
            )]));
            lines.push(Line::from(""));
            lines.push(Line::from(""));
            self.msg_visual_ranges.push((i, start_visual, lines.len()));
        }
    }

    /// Returns the current spinner glyph for the "Thinking…" indicator, derived
    /// from wall-clock elapsed time since streaming started so the animation
    /// speed stays constant regardless of event-loop load.
    fn thinking_spinner(started_at: Option<std::time::Instant>) -> &'static str {
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let Some(start) = started_at else {
            return FRAMES[0];
        };
        const PER_FRAME_MS: u128 = 16;
        let idx = (start.elapsed().as_millis() / PER_FRAME_MS) as usize % FRAMES.len();
        FRAMES[idx]
    }

    fn update_fork_badges(&mut self, lines: &mut [Line<'static>]) {
        self.hovered_header_msg = self.last_mouse_pos.and_then(|pos| self.header_msg_at(pos));
        let fork_flash_idx = self
            .fork_flash
            .filter(|&(_, exp)| std::time::Instant::now() < exp)
            .map(|(target_idx, _)| target_idx);
        for &(idx, start_visual, _) in &self.msg_visual_ranges {
            if !self.messages.get(idx).is_some_and(ChatMessage::is_forkable) {
                continue;
            }
            let is_fork_flashed = fork_flash_idx == Some(idx);
            let show_fork_badge = !self.config.ui.fork_icon_hover_only
                || self.hovered_header_msg == Some(idx)
                || is_fork_flashed;
            if show_fork_badge {
                let prefix_w = spans_display_width(&lines[start_visual].spans);
                let (badge_glyph, badge_color) = if is_fork_flashed {
                    ("󰄬", theme::BADGE_FLASH_SUCCESS)
                } else {
                    ("󰘬", theme::BADGE_FORK)
                };
                let badge_w = display_width(badge_glyph).max(1);
                self.fork_buttons.push(ForkButton {
                    msg_idx: idx,
                    visual_y: start_visual,
                    x_range: prefix_w..(prefix_w + badge_w),
                });
                lines[start_visual].spans.push(Span::styled(
                    badge_glyph,
                    Style::default()
                        .fg(badge_color)
                        .add_modifier(Modifier::BOLD),
                ));
            }
        }
    }

    fn update_preserve_badges(&mut self, lines: &mut [Line<'static>]) {
        let hovered = self.hovered_header_msg;
        let preserve_flash_idx = self
            .preserve_flash
            .filter(|&(_, exp)| std::time::Instant::now() < exp)
            .map(|(target_idx, _)| target_idx);
        for &(idx, start_visual, _) in &self.msg_visual_ranges {
            let Some(msg) = self.messages.get(idx) else {
                continue;
            };
            // Only show preserve badge on context-relevant message roles.
            if !msg.is_preservable() {
                continue;
            }
            let is_flashed = preserve_flash_idx == Some(idx);
            // Always show the badge when the message is already preserved so
            // users can see which messages are marked, even with hover-only mode.
            let show = !self.config.ui.fork_icon_hover_only
                || hovered == Some(idx)
                || is_flashed
                || msg.preserve_on_compact;
            if !show {
                continue;
            }
            // If a fork badge was just pushed on this line, add a space separator
            // so the two badges don't render jammed together.
            if !lines[start_visual]
                .spans
                .last()
                .is_some_and(|s| s.content.ends_with(' '))
            {
                lines[start_visual].spans.push(Span::raw(" "));
            }
            let prefix_w = spans_display_width(&lines[start_visual].spans);
            // Use different glyph/color based on current state:
            //   not preserved → "⊕" cyan (click to preserve)
            //   already preserved → "⊖" green (click to un-preserve)
            //   flash → "✓" success green
            let (badge_glyph, badge_color) = if is_flashed {
                ("✓", theme::BADGE_FLASH_SUCCESS)
            } else if msg.preserve_on_compact {
                ("⊖", theme::BADGE_PRESERVE_ACTIVE)
            } else {
                ("⊕", theme::BADGE_PRESERVE)
            };
            let badge_w = display_width(badge_glyph).max(1);
            self.preserve_buttons.push(PreserveButton {
                msg_idx: idx,
                visual_y: start_visual,
                x_range: prefix_w..(prefix_w + badge_w),
            });
            lines[start_visual].spans.push(Span::styled(
                badge_glyph,
                Style::default()
                    .fg(badge_color)
                    .add_modifier(Modifier::BOLD),
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_markdown_lines(
        &mut self,
        idx: usize,
        content_idx_offset: usize,
        rendered: &RenderedMarkdown,
        lines: &mut Vec<Line<'static>>,
        image_bounds: Size,
        workspace_root: &Path,
    ) {
        let styled_content = &rendered.lines;
        let styled_links = &rendered.links;
        let styled_media = &rendered.media;

        let flash_target = self
            .copied_code_flash
            .filter(|&(_, exp)| std::time::Instant::now() < exp)
            .map(|(target, _)| target);

        let mut link_cursor = 0usize;
        let mut img_cursor = 0usize;

        for (content_idx, line) in styled_content.iter().enumerate() {
            let visual_y = lines.len();

            while link_cursor < styled_links.len()
                && styled_links[link_cursor].line_idx < content_idx
            {
                link_cursor += 1;
            }
            while link_cursor < styled_links.len()
                && styled_links[link_cursor].line_idx == content_idx
            {
                let link = &styled_links[link_cursor];
                self.links.push(Link {
                    visual_y,
                    x_range: link.x_range.clone(),
                    target: link.target.clone(),
                });
                link_cursor += 1;
            }

            let flash_idx = content_idx_offset.saturating_add(content_idx);
            if is_opening_code_fence(line) {
                let is_flashed = flash_target == Some((idx, flash_idx));
                let mut rendered_line = line.clone();
                if is_flashed && let Some(last_span) = rendered_line.spans.last_mut() {
                    *last_span = Span::styled(
                        "󰄬",
                        Style::default()
                            .fg(theme::BADGE_FLASH_SUCCESS)
                            .add_modifier(Modifier::BOLD),
                    );
                }
                let prefix_w = spans_display_width(
                    &rendered_line.spans[..rendered_line.spans.len().saturating_sub(1)],
                );
                let badge_w = rendered_line
                    .spans
                    .last()
                    .map_or(1, |s| display_width(s.content.as_ref()).max(2));
                self.code_copy_buttons.push(CodeCopyButton {
                    msg_idx: idx,
                    content_idx: flash_idx,
                    visual_y,
                    x_range: prefix_w.saturating_sub(1)..(prefix_w + badge_w + 1),
                    code: extract_code_block_from(styled_content, content_idx),
                });
                lines.push(rendered_line);
            } else {
                lines.push(line.clone());
            }

            while img_cursor < styled_media.len() && styled_media[img_cursor].line_idx < content_idx
            {
                img_cursor += 1;
            }
            while img_cursor < styled_media.len()
                && styled_media[img_cursor].line_idx == content_idx
            {
                let media_ref = &styled_media[img_cursor];
                let raw_path = &media_ref.raw_path;
                let kind = media_ref.kind;
                img_cursor += 1;
                let Some(resolved) = images::resolve_local_media_path(raw_path, workspace_root)
                else {
                    continue;
                };
                if let Some(size) =
                    self.inline_images
                        .layout_size_for_media(&resolved, kind, image_bounds)
                {
                    lines.push(Line::from(""));
                    let img_visual_y = lines.len();
                    for _ in 0..usize::from(size.height) {
                        lines.push(Line::from(""));
                    }
                    lines.push(Line::from(""));
                    self.embedded_images.push(images::EmbeddedImagePlacement {
                        visual_y: img_visual_y,
                        // Center the fitted image within the message body width.
                        x_offset: MESSAGE_BODY_INDENT_WIDTH as u16
                            + image_bounds.width.saturating_sub(size.width) / 2,
                        width: size.width,
                        height: size.height,
                        bounds: image_bounds,
                        path: resolved,
                        kind,
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_message_block(
        &mut self,
        idx: usize,
        header_spans: Vec<Span<'static>>,
        truncated: bool,
        rendered: &RenderedMarkdown,
        lines: &mut Vec<Line<'static>>,
        compact: bool,
        image_bounds: Size,
        workspace_root: &Path,
    ) {
        self.render_message_block_with_knowledge(
            idx,
            header_spans,
            truncated,
            rendered,
            None,
            lines,
            compact,
            image_bounds,
            workspace_root,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn render_message_block_with_knowledge(
        &mut self,
        idx: usize,
        mut header_spans: Vec<Span<'static>>,
        truncated: bool,
        rendered: &RenderedMarkdown,
        knowledge: Option<&RenderedMarkdown>,
        lines: &mut Vec<Line<'static>>,
        compact: bool,
        image_bounds: Size,
        workspace_root: &Path,
    ) {
        let start_visual = lines.len();
        let state = self.msg_states[idx];
        // Out-of-context local output (manual shell/tool, background tasks) is
        // ephemeral: the model never sees it. The whole block gets a distinct
        // background tint so it reads as visibly secondary to in-context
        // content. LoopGuard banners keep their full-strength treatment.
        let dim_body = self.messages.get(idx).is_some_and(|m| {
            m.role == "local"
                && !m.include_in_context
                && m.tool_name.as_deref() != Some("LoopGuard")
        });
        let total_content = rendered.lines.len() + knowledge.map_or(0, |k| k.lines.len());
        if truncated {
            header_spans.push(Span::styled(
                "⚠ TRUNCATED ",
                Style::default()
                    .fg(theme::BADGE_TRUNCATED)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        if state.collapsed {
            header_spans.push(Span::styled(
                format!("+{total_content} "),
                Style::default()
                    .fg(theme::BADGE_COLLAPSED)
                    .add_modifier(Modifier::ITALIC),
            ));
        }
        lines.push(Line::from(header_spans));

        if !state.collapsed {
            lines.push(Line::from(""));
            self.render_markdown_lines(idx, 0, rendered, lines, image_bounds, workspace_root);

            if let Some(kb) = knowledge {
                lines.push(Line::from(""));
                let fold_y = lines.len();
                self.knowledge_fold_buttons.push(KnowledgeFoldButton {
                    msg_idx: idx,
                    visual_y: fold_y,
                });
                if state.knowledge_collapsed {
                    lines.push(Line::from(vec![
                        Span::styled(
                            "  ▸ Working knowledge ",
                            Style::default()
                                .fg(theme::HEADER_LOCAL)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("+{}", kb.lines.len()),
                            Style::default()
                                .fg(theme::BADGE_COLLAPSED)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                } else {
                    lines.push(Line::from(vec![Span::styled(
                        "  ▾ Working knowledge",
                        Style::default()
                            .fg(theme::HEADER_LOCAL)
                            .add_modifier(Modifier::BOLD),
                    )]));
                    lines.push(Line::from(""));
                    self.render_markdown_lines(
                        idx,
                        rendered.lines.len(),
                        kb,
                        lines,
                        image_bounds,
                        workspace_root,
                    );
                }
            }
        } else {
            lines.push(Line::from(""));
        }

        // Blank line(s) between the end of this message and the next header.
        // Add/remove blank lines here to control the gap.
        // Consecutive tool calls are grouped tightly (no blank line) so they
        // don't carry the same visual weight as the main message headers.
        let content_end = lines.len();
        if !compact {
            lines.push(Line::from(""));
            lines.push(Line::from(""));
        }
        if dim_body {
            // Out-of-context blocks get a distinct background tint across the
            // whole block (header included) so they read as visibly separate
            // from in-context content. Keep the inter-message gap untinted.
            // The header spans already carry the tint (see message_header);
            // pad each line to the full pane width so the tint covers the
            // entire area, not just the text.
            let tint = Style::default().bg(theme::BG_NO_CONTEXT);
            let full_width = usize::from(self.chat_inner_area().width);
            for line in &mut lines[start_visual..content_end] {
                for span in &mut line.spans {
                    span.style = span.style.bg(theme::BG_NO_CONTEXT);
                }
                let used = line
                    .spans
                    .iter()
                    .map(|s| display_width(&s.content))
                    .sum::<usize>();
                if used < full_width {
                    line.spans
                        .push(Span::styled(" ".repeat(full_width - used), tint));
                }
            }
        }
        self.msg_visual_ranges
            .push((idx, start_visual, lines.len()));
    }

    pub(super) fn draw(&mut self, f: &mut Frame) {
        self.term_area = f.area();
        // The conversation fills the whole terminal; every other "window"
        // (config, tools, pinned pages, images) is a floating modal now.
        self.draw_chat_area(f, self.term_area);

        match self.modal {
            ActiveModal::Prompt => self.draw_prompt_modal(f),
            ActiveModal::AddFile => self.draw_file_modal(f),
            ActiveModal::Sessions => self.draw_sessions_modal(f),
            ActiveModal::ToolApproval => self.draw_tool_modal(f),
            ActiveModal::TruncatedTool => self.draw_truncated_tool_modal(f),
            ActiveModal::ModelSelect => self.draw_model_modal(f),
            ActiveModal::Memory => self.draw_memory_modal(f),
            ActiveModal::State => self.draw_state_modal(f),
            ActiveModal::ConfirmCancel => self.draw_confirm_cancel_modal(f),
            ActiveModal::Help => self.draw_help_modal(f),
            ActiveModal::Logs => self.draw_logs_modal(f),
            ActiveModal::None => {}
        }

        if let Some(ref menu) = self.context_menu {
            self.draw_context_menu(f, menu);
        }
    }

    fn effective_state_skill(&self) -> Option<&SkillDefinition> {
        if let Some(ref name) = self.state_tools_skill {
            return skills::find_skill(&self.config, name);
        }
        if (self.is_streaming
            || self.active_tool_status.is_some()
            || self.pending_tool.is_some()
            || self.pending_truncated.is_some())
            && let Some(ref name) = self.active_turn_skill
        {
            return skills::find_skill(&self.config, name);
        }
        None
    }

    pub(super) fn build_state_config_lines(
        &self,
        max_width: usize,
    ) -> (String, Vec<Line<'static>>) {
        let config_title = " Config (^B) ".to_string();

        let pct = (self.used_tokens as f64 / f64::from(self.num_ctx.max(1))) * 100.0;
        let auto_compact_pct = self.config.app.effective_auto_compact_threshold() * 100.0;
        let warn_pct = if self.config.app.auto_compact {
            auto_compact_pct.min(90.0)
        } else {
            75.0
        };
        let ctx_color = if pct >= 90.0 {
            theme::CTX_USAGE_CRIT
        } else if pct >= warn_pct {
            theme::CTX_USAGE_WARN
        } else {
            theme::CTX_USAGE_OK
        };
        let ctx_prefix = if self.used_tokens_estimated && self.used_tokens > 0 {
            "~"
        } else {
            ""
        };
        let (compact_str, compact_color) = if self.config.app.auto_compact {
            (
                format!("ON ({auto_compact_pct:.0}%)"),
                theme::STATUS_ENABLED,
            )
        } else {
            ("OFF".to_string(), theme::STATUS_DISABLED)
        };
        let dir = self
            .config
            .workspace
            .as_deref()
            .map(|ws| crate::config::format_tilde_path(std::path::Path::new(ws)))
            .unwrap_or_else(|| {
                std::env::current_dir()
                    .map(|p| crate::config::format_tilde_path(&p))
                    .unwrap_or_else(|_| "unknown".into())
            });

        let model_src_span = if self.model != self.config.startup_model() {
            Span::styled(" [UI]", Style::default().fg(theme::MODAL_HINT))
        } else {
            Span::raw("")
        };

        let mem_badge = |m: &crate::config::Memory| {
            let color = if !m.enabled {
                theme::STATUS_DISABLED
            } else if m.count() > 0 {
                theme::STATUS_ENABLED
            } else {
                theme::TAB_GLOBAL_ACTIVE
            };
            let state = if m.enabled { "ON" } else { "OFF" };
            Span::styled(
                format!("{state}({})", m.count()),
                Style::default().fg(color),
            )
        };
        let toggle_badge = |on: bool, on_color: Color, off_color: Color| {
            let (s, c) = if on {
                ("ON", on_color)
            } else {
                ("OFF", off_color)
            };
            Span::styled(s, Style::default().fg(c))
        };

        let hidden_neg_count = self
            .config
            .app
            .exclude
            .iter()
            .filter_map(|p| p.trim().strip_prefix('!'))
            .map(|p| p.trim().trim_start_matches('/'))
            .filter(|p| p.starts_with('.') || p.contains("/."))
            .count();
        let (hidden_str, hidden_color) = if self.config.app.allow_hidden {
            ("ON (allowed)".to_string(), theme::STATUS_ENABLED)
        } else if hidden_neg_count > 0 {
            (
                format!("OFF (+{hidden_neg_count} allow)"),
                theme::CTX_USAGE_WARN,
            )
        } else {
            ("OFF (blocked)".to_string(), theme::STATUS_DISABLED)
        };

        let dir_max = max_width.saturating_sub(10).max(22);
        let model_max = max_width.saturating_sub(20).max(18);
        let bg_label_max = max_width.saturating_sub(30).max(28);

        let mut lines = vec![
            Line::from(vec![
                Span::raw("Dir:     "),
                Span::styled(
                    truncate_str(&dir, dir_max),
                    Style::default().fg(theme::STATE_DIR),
                ),
            ]),
            Line::from(vec![
                Span::raw("Model:   "),
                Span::styled(
                    truncate_str(&self.model, model_max),
                    Style::default().fg(theme::STATE_MODEL),
                ),
                model_src_span,
                Span::raw(" (^N)"),
            ]),
            Line::from(vec![
                Span::raw("Context: "),
                Span::styled(
                    format!(
                        "{ctx_prefix}{}/{} ({pct:.0}%)",
                        self.used_tokens, self.num_ctx
                    ),
                    Style::default().fg(ctx_color),
                ),
            ]),
            Line::from(vec![Span::raw("Session: "), {
                let cost_str = self
                    .config
                    .models
                    .iter()
                    .find(|m| m.name == self.model)
                    .and_then(|m| m.cost_usd(self.session_input_tokens, self.session_output_tokens))
                    .map(|c| format!(" (${c:.3})"))
                    .unwrap_or_default();
                Span::styled(
                    format!(
                        "{} in / {} out{}",
                        self.session_input_tokens, self.session_output_tokens, cost_str
                    ),
                    Style::default().fg(theme::TAB_GLOBAL_ACTIVE),
                )
            }]),
            Line::from(vec![
                Span::raw("Compact: "),
                Span::styled(compact_str, Style::default().fg(compact_color)),
            ]),
            Line::from(vec![
                Span::raw("Approve: "),
                toggle_badge(
                    self.config.app.auto_approve_all,
                    theme::STATUS_ENABLED,
                    theme::STATUS_DISABLED,
                ),
                Span::raw(" (/auto_approve_all)"),
            ]),
            Line::from(vec![
                Span::raw("Memory:  "),
                mem_badge(&self.config.memory),
                Span::raw(" (^P)"),
            ]),
            Line::from(vec![
                Span::raw("Voice:   "),
                Span::styled(
                    self.voice_state.label(),
                    Style::default().fg(match self.voice_state {
                        crate::voice::VoiceState::Off => theme::STATUS_DISABLED,
                        crate::voice::VoiceState::Listening => theme::STATUS_ENABLED,
                        crate::voice::VoiceState::Speaking => theme::HEADER_ERROR,
                        crate::voice::VoiceState::Connecting
                        | crate::voice::VoiceState::Transcribing => theme::BADGE_BG_TASK,
                    }),
                ),
                Span::styled(
                    format!(
                        " · {}",
                        truncate_str(
                            self.config.voice.resolved_server_url(),
                            max_width.saturating_sub(24).max(16)
                        )
                    ),
                    Style::default().fg(theme::MODAL_MUTED),
                ),
                Span::raw(" (^G)"),
            ]),
            Line::from(vec![
                Span::raw("GitRoot: "),
                toggle_badge(
                    self.config.app.git_root,
                    theme::STATUS_ENABLED,
                    theme::STATUS_DISABLED,
                ),
            ]),
            Line::from(vec![
                Span::raw("Hidden:  "),
                Span::styled(hidden_str, Style::default().fg(hidden_color)),
            ]),
        ];

        if !self.background_tasks.is_empty() {
            lines.push(Line::from(vec![
                Span::raw("BgJobs:  "),
                Span::styled(
                    format!("{} running", self.background_tasks.len()),
                    Style::default()
                        .fg(theme::BADGE_BG_TASK)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            for task in &self.background_tasks {
                let label = truncate_str(&sanitize_line(&task.label), bg_label_max);
                let status = sanitize_line(task.status.trim());
                let detail = if status.is_empty() || status == "running" {
                    format!("{}s", task.elapsed_secs)
                } else {
                    format!("{status}, {}s", task.elapsed_secs)
                };
                lines.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(
                        format!("⏳ {} ", task.id),
                        Style::default().fg(theme::BADGE_BG_TASK),
                    ),
                    Span::raw(format!("{label} ({detail})")),
                ]));
            }
        }

        (config_title, lines)
    }

    pub(super) fn build_state_tool_lines(&self) -> (String, Vec<Line<'static>>) {
        let active_skill = self.effective_state_skill();
        let active_skill_name = active_skill.map(|s| s.name.as_str());
        let total_tools = tools::ALL_TOOL_NAMES.len();

        let ts = if self.enable_tools {
            Some(tools::TurnToolSet::new(
                &self.config,
                &self.session_tools,
                active_skill_name,
            ))
        } else {
            None
        };
        let active_regular = ts.as_ref().map(|ts| ts.active()).unwrap_or_default();
        let deferred_regular = ts.as_ref().map(|ts| ts.deferred()).unwrap_or_default();
        let loaded_count = active_regular.len();
        let deferred_count = deferred_regular.len();

        let kb = self.max_tool_output_size / 1024;
        let title = if !self.enable_tools {
            format!(" Tools: OFF (0/{total_tools}, {kb}KB) (^T) ")
        } else if let Some(sk) = active_skill {
            if deferred_count > 0 {
                format!(
                    " Tools: @{} ({loaded_count}+{deferred_count}/{total_tools}, {kb}KB) (^T) ",
                    sk.trigger()
                )
            } else {
                format!(
                    " Tools: @{} ({loaded_count}/{total_tools}, {kb}KB) (^T) ",
                    sk.trigger()
                )
            }
        } else if deferred_count > 0 {
            format!(" Tools: {loaded_count}+{deferred_count}/{total_tools} ({kb}KB) (^T) ")
        } else {
            format!(" Tools: ON ({loaded_count}/{total_tools}, {kb}KB) (^T) ")
        };

        let lines = tools::ALL_TOOL_NAMES
            .iter()
            .map(|&tool_name| {
                let sess_enabled =
                    tools::is_tool_session_enabled(tool_name, &self.config, &self.session_tools);
                let turn_enabled = self.enable_tools
                    && tools::is_tool_enabled_for_turn(
                        tool_name,
                        &self.config,
                        &self.session_tools,
                        active_skill_name,
                    );
                let is_loaded = active_regular.iter().any(|t| t == tool_name);
                let (glyph, name_style, tag_str, tag_style) = if !sess_enabled {
                    (
                        "✗ ",
                        Style::default().fg(theme::STATUS_DISABLED),
                        "",
                        Style::default(),
                    )
                } else if !self.enable_tools {
                    (
                        "~ ",
                        Style::default().fg(theme::CTX_USAGE_WARN),
                        "",
                        Style::default(),
                    )
                } else if !turn_enabled {
                    (
                        "~ ",
                        Style::default().fg(theme::CTX_USAGE_WARN),
                        "[-@sk]",
                        Style::default().fg(theme::CTX_USAGE_WARN),
                    )
                } else if is_loaded {
                    (
                        "✓ ",
                        Style::default().fg(theme::STATUS_ENABLED),
                        "",
                        Style::default(),
                    )
                } else {
                    (
                        "○ ",
                        Style::default().fg(theme::STATUS_DEFERRED),
                        "",
                        Style::default(),
                    )
                };

                Line::from(vec![
                    Span::styled(format!("{glyph}{tool_name:<18} "), name_style),
                    Span::styled(format!("{tag_str:>8}"), tag_style),
                ])
            })
            .collect();

        (title, lines)
    }

    fn draw_chat_area(&mut self, f: &mut Frame, area: Rect) {
        // The prompt is now a toggleable overlay (see `draw_prompt_modal`), so the
        // conversation fills the entire pane instead of reserving a fixed input row.
        self.chat_area = area;
        let available_width = usize::from(self.chat_inner_area().width)
            .saturating_sub(MESSAGE_BODY_INDENT_WIDTH)
            .max(1);

        let total_slots = self.messages.len() + 1 + self.queued_messages.len();
        self.msg_states.resize(total_slots, MsgUiState::default());
        self.msg_visual_ranges.clear();
        self.code_copy_buttons.clear();
        self.fork_buttons.clear();
        self.preserve_buttons.clear();
        self.knowledge_fold_buttons.clear();
        self.links.clear();
        self.embedded_images.clear();

        let image_bounds = images::target_image_bounds(available_width, self.chat_view_height());
        let workspace_root = self.workspace_root();

        let options = textwrap::Options::new(available_width).break_words(true);
        self.rebuild_styled_messages(available_width, &options);

        let mut lines = Vec::new();
        for i in 0..self.messages.len() {
            if self.messages[i].role == "assistant" && self.styled_messages[i].is_empty() {
                continue;
            }

            let header_spans = self.message_header(i);
            let truncated = self.messages[i].truncated;
            let styled = self.styled_messages[i].clone();

            // Collapse the gap after this block when it is a tool call and
            // the next rendered block is also a tool call, so consecutive tool
            // calls stack tightly while the first tool keeps the normal gap
            // after the USER/ARCHON header.
            let compact = matches!(self.messages[i].role.as_str(), "tool" | "hook")
                && self.next_rendered_is_tool(i);

            self.render_message_block_with_knowledge(
                i,
                header_spans,
                truncated,
                &styled.body,
                styled.knowledge.as_ref(),
                &mut lines,
                compact,
                image_bounds,
                &workspace_root,
            );
        }

        self.render_streaming_or_tool_status(&options, &mut lines, image_bounds, &workspace_root);

        for q_idx in 0..self.queued_messages.len() {
            let block_idx = self.messages.len() + 1 + q_idx;
            let qm = &self.queued_messages[q_idx];
            let header = format!("USER{} (QUEUED — Esc to send now)", image_badge(qm));
            let styled_queued = render_markdown_with_links(&sanitize_line(&qm.content), &options);
            self.render_message_block(
                block_idx,
                vec![Span::styled(
                    format!("▸ {header} "),
                    Style::default()
                        .fg(theme::HEADER_QUEUED)
                        .add_modifier(Modifier::BOLD),
                )],
                false,
                &styled_queued,
                &mut lines,
                false,
                image_bounds,
                &workspace_root,
            );
        }

        // Empty state: show a subtle hint only when the prompt box is closed
        // (no modal open) and there are no messages at all yet.
        if self.modal == ActiveModal::None && lines.is_empty() {
            let hint = " Press Tab to start a conversation ";
            let width = usize::from(self.chat_inner_area().width);
            let pad = (width.saturating_sub(display_width(hint))) / 2;
            lines.push(Line::from(Span::styled(
                format!("{}{}", " ".repeat(pad), hint),
                Style::default().fg(theme::MODAL_MUTED),
            )));
        }

        self.total_chat_lines = lines.len();
        let max_scroll = self.max_chat_scroll();
        self.chat_scroll = if self.follow_tail {
            max_scroll
        } else {
            self.chat_scroll.min(max_scroll)
        };

        self.update_fork_badges(&mut lines);
        self.update_preserve_badges(&mut lines);

        let sticky_header_line = (self.chat_scroll > 0)
            .then(|| {
                lines[..self.chat_scroll]
                    .iter()
                    .rev()
                    .find(|l| is_message_header_line(l))
                    .cloned()
            })
            .flatten();

        let visible_end = (self.chat_scroll + self.chat_view_height()).min(lines.len());
        let mut visible_lines: Vec<Line<'static>> = if self.chat_scroll < visible_end {
            lines.drain(self.chat_scroll..visible_end).collect()
        } else {
            Vec::new()
        };

        let sticky_active = if let Some(sticky) = sticky_header_line
            && visible_lines
                .first()
                .is_some_and(|first| !is_message_header_line(first) && !first.spans.is_empty())
        {
            visible_lines[0] = sticky;
            true
        } else {
            false
        };

        let mut title_spans: Vec<Span<'static>> = Vec::new();
        let mut badges = String::new();
        if self.session_is_pinned {
            badges.push_str(" 󰐃");
        }
        if self.session_is_fork {
            badges.push_str(" 󰘬");
        }
        let mut ctx_parts: Vec<String> = Vec::new();
        if !self.pinned_pages.is_empty() {
            ctx_parts.push(format!("{} pinned", self.pinned_pages.len()));
        }
        let attached_files = self.file_attachments.iter().filter(|f| !f.is_dir).count();
        let attached_dirs = self.file_attachments.iter().filter(|f| f.is_dir).count();
        if attached_files > 0 {
            let noun = if attached_files == 1 { "file" } else { "files" };
            ctx_parts.push(format!("{attached_files} {noun}"));
        }
        if attached_dirs > 0 {
            let noun = if attached_dirs == 1 { "dir" } else { "dirs" };
            ctx_parts.push(format!("{attached_dirs} {noun}"));
        }
        let pinned_imgs = self.attachments.iter().filter(|a| a.pinned).count();
        if pinned_imgs > 0 {
            ctx_parts.push(format!("{pinned_imgs} pinned img"));
        }
        if !ctx_parts.is_empty() {
            badges.push_str(&format!(" [{}]", ctx_parts.join(" · ")));
        }
        if !badges.is_empty() {
            title_spans.push(Span::raw(badges));
        }
        if let Some((voice_label, voice_color)) = self.voice_status_badge() {
            title_spans.push(Span::styled(
                format!(" [{voice_label}]"),
                Style::default()
                    .fg(voice_color)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        if let Some((logs_label, logs_color)) = self.unread_logs_badge() {
            title_spans.push(Span::styled(
                format!(" [{logs_label}]"),
                Style::default().fg(logs_color).add_modifier(Modifier::BOLD),
            ));
        }
        let chat_title = Line::from(title_spans);
        f.render_widget(
            Paragraph::new(visible_lines).block(self.chat_area_block(chat_title)),
            area,
        );

        if !self.embedded_images.is_empty() {
            let inner = self.chat_inner_area();
            let (image_viewport, viewport_top_visual_y) = if sticky_active {
                (
                    Rect::new(
                        inner.x,
                        inner.y.saturating_add(1),
                        inner.width,
                        inner.height.saturating_sub(1),
                    ),
                    self.chat_scroll + 1,
                )
            } else {
                (inner, self.chat_scroll)
            };
            let overlays = self.active_overlay_rects(f.area());
            let placements = std::mem::take(&mut self.embedded_images);
            for placement in &placements {
                self.inline_images.render_placement(
                    placement,
                    image_viewport,
                    viewport_top_visual_y,
                    &overlays,
                    f.buffer_mut(),
                );
            }
            self.embedded_images = placements;
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::engine::BackgroundTaskSnapshot;
    use tokio::sync::mpsc;

    fn header_text(app: &TuiApp, idx: usize) -> String {
        app.message_header(idx)
            .iter()
            .map(|s| s.content.to_string())
            .collect()
    }

    #[test]
    fn loop_guard_banner_gets_dedicated_header() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("LoopGuard".into()),
            ..ChatMessage::new("local", "⚠️ LoopGuard: repeated call blocked")
        });

        let text = header_text(&app, 0);
        assert!(text.contains("LOOPGUARD"), "got: {text}");
    }

    #[test]
    fn other_local_messages_keep_generic_tool_header() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("workflow".into()),
            ..ChatMessage::new("local", "step banner")
        });

        let text = header_text(&app, 0);
        assert!(text.contains("TOOL [workflow]"), "got: {text}");
        // Out-of-context output is marked by a background tint on the block,
        // not a text badge.
        assert!(
            app.message_header(0)
                .iter()
                .any(|s| s.style.bg == Some(theme::BG_NO_CONTEXT)),
            "header should carry the out-of-context background tint"
        );
        assert!(!text.contains("NOT IN CONTEXT"), "got: {text}");
        assert!(!text.contains("+CTX"), "got: {text}");
    }

    #[test]
    fn in_context_local_messages_have_no_badge() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.messages.push(ChatMessage {
            include_in_context: true,
            tool_name: Some("workflow".into()),
            ..ChatMessage::new("local", "step banner")
        });
        app.messages.push(ChatMessage {
            include_in_context: true,
            ..ChatMessage::new("local", "$ ls\nfile.txt")
        });

        let tool_header = header_text(&app, 0);
        assert!(
            tool_header.contains("TOOL [workflow]"),
            "got: {tool_header}"
        );
        assert!(
            !tool_header.contains("NOT IN CONTEXT"),
            "got: {tool_header}"
        );
        assert!(
            !app.message_header(0)
                .iter()
                .any(|s| s.style.bg == Some(theme::BG_NO_CONTEXT)),
            "in-context header should not carry the tint"
        );
        assert!(!tool_header.contains("+CTX"), "got: {tool_header}");

        let shell_header = header_text(&app, 1);
        assert!(shell_header.contains("SHELL"), "got: {shell_header}");
        assert!(
            !shell_header.contains("NOT IN CONTEXT"),
            "got: {shell_header}"
        );
        assert!(
            !app.message_header(1)
                .iter()
                .any(|s| s.style.bg == Some(theme::BG_NO_CONTEXT)),
            "in-context shell header should not carry the tint"
        );
    }

    #[test]
    fn out_of_context_block_tints_and_pads_without_bleeding_into_gap() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.chat_area = Rect::new(0, 0, 42, 20);
        let full_width = usize::from(app.chat_inner_area().width);
        assert!(full_width > 0);

        app.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("workflow".into()),
            truncated: true,
            ..ChatMessage::new("local", "hello")
        });
        app.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("LoopGuard".into()),
            ..ChatMessage::new("local", "blocked")
        });
        app.msg_states.resize(2, MsgUiState::default());

        let opts = textwrap::Options::new(full_width).break_words(true);
        let bounds = Size::new(full_width as u16, 12);
        let ws = Path::new(".");

        let rendered0 = render_markdown_with_links("hello", &opts);
        let mut lines = Vec::new();
        app.render_message_block_with_knowledge(
            0,
            app.message_header(0),
            true,
            &rendered0,
            None,
            &mut lines,
            false,
            bounds,
            ws,
        );

        // Expect header + blank + body line + 2 untinted separator blank lines.
        assert_eq!(lines.len(), 5);
        for line in &lines[..3] {
            assert!(!line.spans.is_empty());
            assert!(
                line.spans
                    .iter()
                    .all(|s| s.style.bg == Some(theme::BG_NO_CONTEXT)),
                "expected every span (including badges and padding) to be tinted: {line:?}"
            );
            assert_eq!(spans_display_width(&line.spans), full_width);
        }
        assert!(
            lines[0]
                .spans
                .iter()
                .any(|s| s.content.contains("TRUNCATED")),
            "header should keep its truncated badge"
        );
        for sep in &lines[3..] {
            assert!(
                sep.spans
                    .iter()
                    .all(|s| s.style.bg != Some(theme::BG_NO_CONTEXT)),
                "inter-message separator blank lines must stay untinted: {sep:?}"
            );
        }

        // LoopGuard out-of-context banner must remain untinted and unpadded.
        let rendered1 = render_markdown_with_links("blocked", &opts);
        let mut lg_lines = Vec::new();
        app.render_message_block_with_knowledge(
            1,
            app.message_header(1),
            false,
            &rendered1,
            None,
            &mut lg_lines,
            false,
            bounds,
            ws,
        );
        assert!(
            lg_lines
                .iter()
                .flat_map(|l| l.spans.iter())
                .all(|s| s.style.bg != Some(theme::BG_NO_CONTEXT)),
            "LoopGuard block must not carry the out-of-context tint"
        );
        assert!(
            spans_display_width(&lg_lines[0].spans) < full_width,
            "LoopGuard header should not be padded to full_width"
        );
    }

    #[test]
    fn render_message_block_offsets_cached_links_and_skips_when_collapsed() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.msg_states.push(MsgUiState::default());

        let url = "http://127.0.0.1:8188/view?filename=ComfyUI_00042_.png&type=output";
        let md = format!("```sh\necho http://ignored.example/in-code\n```\n{url}");
        let opts = textwrap::Options::new(30).break_words(true);
        let rendered = render_markdown_with_links(&md, &opts);

        // Pre-populate 4 visual lines so `content_start_y` is non-zero:
        // 4 existing + 1 header + 1 blank line = content starts at visual_y 6.
        let mut lines = vec![Line::from(""); 4];
        let bounds = Size::new(30, 12);
        let ws = Path::new(".");
        app.render_message_block(
            0,
            vec![Span::raw("▸ ARCHON ")],
            false,
            &rendered,
            &mut lines,
            false,
            bounds,
            ws,
        );

        // Code block lines are indices 0, 1, 2; wrapped URL starts at index 3 → visual_y 9.
        assert!(app.links.len() >= 2);
        for (i, link) in app.links.iter().enumerate() {
            assert_eq!(link.visual_y, 6 + 3 + i);
            assert_eq!(link.target, super::super::LinkTarget::Url(url.to_string()));
        }

        // Collapsing the message suppresses link registration completely.
        app.links.clear();
        app.msg_states[0].collapsed = true;
        let mut collapsed_lines = Vec::new();
        app.render_message_block(
            0,
            vec![Span::raw("▸ ARCHON ")],
            false,
            &rendered,
            &mut collapsed_lines,
            false,
            bounds,
            ws,
        );
        assert!(app.links.is_empty());
    }

    #[test]
    fn embedded_image_reserves_rows_shifts_subsequent_links_and_hides_when_collapsed() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("gen_00001.png");
        image::ImageBuffer::from_fn(32, 32, |_, _| image::Rgba([200u8, 40, 40, 255]))
            .save(&img_path)
            .unwrap();

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.msg_states.push(MsgUiState::default());

        let bounds = Size::new(40, 12);
        assert!(app.inline_images.preload_sync(&img_path, bounds));

        let md = format!(
            "  image: {}\nSee https://example.com/after",
            img_path.display()
        );
        let opts = textwrap::Options::new(80).break_words(true);
        let rendered = render_markdown_with_links(&md, &opts);

        let mut lines = Vec::new();
        app.render_message_block(
            0,
            vec![Span::raw("  ⚙ image_gen ")],
            false,
            &rendered,
            &mut lines,
            false,
            bounds,
            dir.path(),
        );

        assert_eq!(app.embedded_images.len(), 1);
        let img = &app.embedded_images[0];
        assert_eq!(img.path, img_path);
        assert!(img.width > 0 && img.height > 0);
        // Header (0), blank (1), "  image: ..." (2), blank above image (3) -> image starts at 4.
        assert_eq!(img.visual_y, 4);

        // Link on the line AFTER the image must have its visual_y shifted past the image rows
        // (1 blank above + img.height + 1 blank below).
        assert_eq!(app.links.len(), 1);
        assert_eq!(
            app.links[0].target,
            super::super::LinkTarget::Url("https://example.com/after".into())
        );
        assert_eq!(app.links[0].visual_y, 4 + usize::from(img.height) + 1);

        // Collapsing the message suppresses both the embedded image and links.
        app.embedded_images.clear();
        app.links.clear();
        app.msg_states[0].collapsed = true;
        let mut collapsed_lines = Vec::new();
        app.render_message_block(
            0,
            vec![Span::raw("  ⚙ image_gen ")],
            false,
            &rendered,
            &mut collapsed_lines,
            false,
            bounds,
            dir.path(),
        );
        assert!(app.embedded_images.is_empty());
        assert!(app.links.is_empty());
    }

    #[test]
    fn draw_chat_area_renders_embedded_image_cells_into_terminal_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("Krea2_turbo_00001_.png");
        image::ImageBuffer::from_fn(48, 48, |_, _| image::Rgba([30u8, 180, 90, 255]))
            .save(&img_path)
            .unwrap();

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::None;
        app.messages.push(ChatMessage::new(
            "local",
            format!(
                "Generated 1 image(s) via Krea2 Turbo.\n\n  image: {}",
                img_path.display()
            ),
        ));

        let area = Rect::new(0, 0, 80, 30);
        app.chat_area = area;
        let avail_w = usize::from(app.chat_inner_area().width)
            .saturating_sub(MESSAGE_BODY_INDENT_WIDTH)
            .max(1);
        let bounds = images::target_image_bounds(avail_w, app.chat_view_height());
        assert!(app.inline_images.preload_sync(&img_path, bounds));

        let backend = ratatui::backend::TestBackend::new(area.width, area.height);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();

        assert_eq!(app.embedded_images.len(), 1);
        let placement = &app.embedded_images[0];
        let expected_x =
            MESSAGE_BODY_INDENT_WIDTH as u16 + bounds.width.saturating_sub(placement.width) / 2;
        assert_eq!(
            placement.x_offset, expected_x,
            "expected image centered within the message body width"
        );
        let inner = app.chat_inner_area();
        let screen_x = inner.x + placement.x_offset;
        let screen_y = inner.y + (placement.visual_y - app.chat_scroll) as u16;
        let cell = terminal
            .backend()
            .buffer()
            .cell((screen_x, screen_y))
            .unwrap();
        assert_eq!(
            cell.bg,
            Color::Rgb(30, 180, 90),
            "expected embedded green image pixel at ({screen_x}, {screen_y})"
        );
    }

    #[test]
    fn state_config_lines_include_active_background_tasks_when_present() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        // No background tasks → no BgJobs row.
        let (_, empty_lines) = app.build_state_config_lines(80);
        let empty_text: String = empty_lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!empty_text.contains("BgJobs:"), "{empty_text}");

        app.background_tasks.push(BackgroundTaskSnapshot {
            id: "bg-1".into(),
            session_id: "sess-1".into(),
            tool_name: "image_gen:txt2img".into(),
            label: "txt2img [a fox]".into(),
            status: "sampling... 5s elapsed".into(),
            elapsed_secs: 5,
        });
        let (_, active_lines) = app.build_state_config_lines(80);
        let active_text: String = active_lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(active_text.contains("BgJobs:"), "{active_text}");
        assert!(active_text.contains("1 running"), "{active_text}");
        assert!(active_text.contains("bg-1"), "{active_text}");
        assert!(active_text.contains("txt2img [a fox]"), "{active_text}");
        assert!(
            active_text.contains("sampling... 5s elapsed"),
            "{active_text}"
        );
    }

    #[test]
    fn render_message_block_does_not_emit_local_video_file_links() {
        let dir = tempfile::tempdir().unwrap();
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.msg_states.push(MsgUiState::default());

        let md = "Relative: out/clip.mp4\nAbsolute: /tmp/abs.mov\nMarkdown: [watch video](nested/demo.webm)";
        let opts = textwrap::Options::new(80).break_words(true);
        let rendered = render_markdown_with_links(md, &opts);

        let mut lines = Vec::new();
        let bounds = Size::new(80, 20);
        app.render_message_block(
            0,
            vec![Span::raw("▸ ARCHON ")],
            false,
            &rendered,
            &mut lines,
            false,
            bounds,
            dir.path(),
        );

        assert!(
            app.links.is_empty(),
            "got: {:?}",
            app.links.iter().map(|l| &l.target).collect::<Vec<_>>()
        );
        assert!(app.embedded_images.is_empty());
    }

    #[test]
    fn existing_local_video_schedules_inline_preview_and_respects_enabled_and_collapse() {
        let dir = tempfile::tempdir().unwrap();
        let vid_path = dir.path().join("MiniMax_H3_00001_.mp4");
        std::fs::write(&vid_path, b"fake mp4 bytes").unwrap();

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.inline_images
            .set_video_cache_dir(dir.path().join("vp-cache"));
        app.msg_states.push(MsgUiState::default());

        let md = format!("  video: {}", vid_path.display());
        let opts = textwrap::Options::new(120).break_words(true);
        let rendered = render_markdown_with_links(&md, &opts);

        let mut lines = Vec::new();
        let bounds = Size::new(80, 20);
        app.render_message_block(
            0,
            vec![Span::raw("  ⚙ video_gen ")],
            false,
            &rendered,
            &mut lines,
            false,
            bounds,
            dir.path(),
        );

        assert!(app.links.is_empty());
        assert_eq!(app.embedded_images.len(), 1);
        assert_eq!(app.embedded_images[0].path, vid_path);
        assert_eq!(
            app.embedded_images[0].kind,
            crate::ui::markdown::InlineMediaKind::Video
        );

        // Disabling video previews removes the embedded grid as well.
        app.links.clear();
        app.embedded_images.clear();
        app.inline_images
            .set_video_preview(crate::config::VideoPreviewSettings {
                enabled: false,
                ..Default::default()
            });
        let mut disabled_lines = Vec::new();
        app.render_message_block(
            0,
            vec![Span::raw("  ⚙ video_gen ")],
            false,
            &rendered,
            &mut disabled_lines,
            false,
            bounds,
            dir.path(),
        );
        assert!(app.links.is_empty());
        assert!(app.embedded_images.is_empty());
    }

    #[test]
    fn working_knowledge_brief_folds_independently_for_slash_tools_and_load_tools() {
        use crate::engine::EngineEvent;

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        let slash_tools_msg = ChatMessage {
            include_in_context: true,
            tool_name: Some("/tools".into()),
            ..ChatMessage::new(
                "local",
                "Loaded/enabled: image_gen\n\nWorking knowledge for `image_gen` (collection `image_gen`):\n- Playbook line\nhttps://example.com/brief",
            )
        };
        let load_tools_msg = ChatMessage::new_tool(
            tools::LOAD_TOOLS_NAME,
            "Activated tool schema(s) for next turn: image_gen.\n\nWorking knowledge for `image_gen` (collection `image_gen`):\n- Brief body line",
            false,
            false,
        );
        let read_file_msg = ChatMessage::new_tool(
            "read_file",
            "source code\n\nWorking knowledge for `image_gen` inside a string literal",
            false,
            false,
        );

        app.handle_engine_event(EngineEvent::ChatUpdated {
            session_id: "sess-fold".into(),
            session_title: "Fold".into(),
            is_fork: false,
            is_pinned: false,
            messages: vec![slash_tools_msg, load_tools_msg, read_file_msg],
            queued_messages: Vec::new(),
            num_ctx: 8192,
        });

        // `/tools`: outer message expanded, inner knowledge folded by default.
        assert!(!app.msg_states[0].collapsed);
        assert!(app.msg_states[0].knowledge_collapsed);
        // `load_tools`: outer tool message stays collapsed by default, inner knowledge also folded.
        assert!(app.msg_states[1].collapsed);
        assert!(app.msg_states[1].knowledge_collapsed);

        let opts = textwrap::Options::new(80).break_words(true);
        app.rebuild_styled_messages(80, &opts);
        assert!(app.styled_messages[0].knowledge.is_some());
        assert!(app.styled_messages[1].knowledge.is_some());
        // `read_file` must NOT be split/folded even if its content mentions the brief prefix.
        assert!(app.styled_messages[2].knowledge.is_none());

        let bounds = Size::new(80, 24);
        let ws = Path::new(".");

        // Render `/tools` with folded knowledge: shows fold button, hides brief link.
        let mut lines = Vec::new();
        app.knowledge_fold_buttons.clear();
        app.links.clear();
        let s0 = app.styled_messages[0].clone();
        app.render_message_block_with_knowledge(
            0,
            vec![Span::raw("▸ TOOL [/tools] ")],
            false,
            &s0.body,
            s0.knowledge.as_ref(),
            &mut lines,
            false,
            bounds,
            ws,
        );
        let rendered_folded: String = lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(rendered_folded.contains("Loaded/enabled: image_gen"));
        assert!(rendered_folded.contains("▸ Working knowledge +"));
        assert!(!rendered_folded.contains("Playbook line"));
        assert!(app.links.is_empty());
        assert_eq!(app.knowledge_fold_buttons.len(), 1);
        assert_eq!(app.knowledge_fold_buttons[0].msg_idx, 0);

        // Expand inner knowledge for `/tools`: shows brief body and registers its link.
        app.msg_states[0].knowledge_collapsed = false;
        lines.clear();
        app.knowledge_fold_buttons.clear();
        app.links.clear();
        app.render_message_block_with_knowledge(
            0,
            vec![Span::raw("▸ TOOL [/tools] ")],
            false,
            &s0.body,
            s0.knowledge.as_ref(),
            &mut lines,
            false,
            bounds,
            ws,
        );
        let rendered_expanded: String = lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(rendered_expanded.contains("▾ Working knowledge"));
        assert!(rendered_expanded.contains("Playbook line"));
        assert_eq!(app.links.len(), 1);
        assert_eq!(
            app.links[0].target,
            super::super::LinkTarget::Url("https://example.com/brief".to_string())
        );

        // `load_tools` collapsed badge counts both summary and brief lines.
        lines.clear();
        app.knowledge_fold_buttons.clear();
        let s1 = app.styled_messages[1].clone();
        let expected_total = s1.body.lines.len() + s1.knowledge.as_ref().unwrap().lines.len();
        app.render_message_block_with_knowledge(
            1,
            vec![Span::raw("  ⚙ load_tools image_gen ")],
            false,
            &s1.body,
            s1.knowledge.as_ref(),
            &mut lines,
            false,
            bounds,
            ws,
        );
        let header_line: String = lines[0].spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(
            header_line.contains(&format!("+{expected_total}")),
            "expected +{expected_total} in collapsed header: {header_line}"
        );
        assert!(app.knowledge_fold_buttons.is_empty());

        // Expanding `load_tools` reveals summary while keeping the brief folded.
        app.msg_states[1].collapsed = false;
        lines.clear();
        app.render_message_block_with_knowledge(
            1,
            vec![Span::raw("  ⚙ load_tools image_gen ")],
            false,
            &s1.body,
            s1.knowledge.as_ref(),
            &mut lines,
            false,
            bounds,
            ws,
        );
        let load_expanded: String = lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(load_expanded.contains("Activated tool schema(s) for next turn: image_gen."));
        assert!(load_expanded.contains("▸ Working knowledge +"));
        assert!(!load_expanded.contains("Brief body line"));
    }

    #[test]
    fn state_prompt_hint_skill_preview_and_wide_config_truncation() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut cfg = Config {
            workspace: Some("/tmp/a-much-longer-workspace-directory-name".into()),
            ..Default::default()
        };
        cfg.skills.push(SkillDefinition {
            name: "coder".into(),
            command: "code".into(),
            description: "Coding skill".into(),
            prompt: "Write code.".into(),
            tools: vec!["read_file".into()],
            ..Default::default()
        });
        let mut app = TuiApp::new("claude-sonnet-4-5-20250929".into(), cfg, cmd_tx);

        // Wide modal width preserves long workspace paths and model names (no 22/14-char clipping).
        let (cfg_title, cfg_lines) = app.build_state_config_lines(80);
        assert!(cfg_title.contains("Config (^B)"), "{cfg_title}");
        let cfg_text: String = cfg_lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            cfg_text.contains("/tmp/a-much-longer-workspace-directory-name"),
            "{cfg_text}"
        );
        assert!(
            cfg_text.contains("claude-sonnet-4-5-20250929"),
            "{cfg_text}"
        );

        // `/state tools @code` preview sets the active skill in the Tools panel title with (^T).
        app.state_tools_skill = Some("coder".into());
        let (tools_title, tool_lines) = app.build_state_tool_lines();
        assert!(tools_title.contains("@code"), "{tools_title}");
        assert!(tools_title.contains("(^T)"), "{tools_title}");
        let tools_text: String = tool_lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(tools_text.contains("[-@sk]"), "{tools_text}");
    }

    #[test]
    fn ctrl_slash_toggles_help_modal_and_esc_closes_it() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        // Ctrl+/ opens the help modal from reading mode.
        app.handle_key(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::Help);

        // Ctrl+/ again toggles it closed.
        app.handle_key(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::None);

        // It also works from inside another modal (e.g. State).
        app.modal = ActiveModal::State;
        app.handle_key(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::Help);

        // Esc closes it.
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::None);

        // The modal renders hotkeys and slash commands.
        app.modal = ActiveModal::Help;
        app.help_scroll = 999; // clamped to the bottom so command rows are visible
        let backend = ratatui::backend::TestBackend::new(100, 40);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw_help_modal(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            buf_text.contains("Keyboard Shortcuts & Commands"),
            "{buf_text}"
        );
        assert!(buf_text.contains("/auto_approve_all"), "{buf_text}");
    }

    #[test]
    fn state_modal_scrolls_all_panels_and_honors_shortcuts() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut cfg = Config::default();
        cfg.models.push(crate::config::ModelPreset {
            name: "test-model".into(),
            context: 32_768,
            max_tool_output_size: 16_384,
            base_url: None,
            api_model: None,
            num_predict: None,
            temperature: None,
            repeat_penalty: None,
            num_batch: None,
            think: None,
            cost_per_million_input: None,
            cost_per_million_output: None,
            provider: None,
        });
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);

        // Populate Pinned Pages with enough items to overflow a small terminal.
        for i in 1..=20 {
            app.pinned_pages.push(crate::session::PinnedPage {
                id: i.to_string(),
                title: format!("Pinned Page Number {i} With A Fairly Long Title"),
                url: format!("https://example.com/{i}"),
                captured_kind: "article".into(),
                content: "hello world".into(),
                pinned_at: "2026-12-26T00:00:00Z".into(),
            });
        }
        app.modal = ActiveModal::State;
        app.state_panel = super::super::StatePanel::Context;
        app.state_context_idx = 19;
        app.state_scroll = 999;

        let backend = ratatui::backend::TestBackend::new(80, 20);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw_state_modal(f)).unwrap();

        // Scroll is clamped to the valid range for Context (not left unclamped at 999),
        // and the footer displays the scroll hint when overflowing.
        assert!(
            app.state_scroll > 0 && app.state_scroll < 20,
            "scroll={}",
            app.state_scroll
        );
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(buf_text.contains("Context (20 pages)"), "{buf_text}");
        assert!(buf_text.contains("[↑/↓] Scroll"), "{buf_text}");
        assert!(
            !buf_text.contains("State (^B)"),
            "empty header box should be gone"
        );

        // `^T` toggles tools live without closing the modal.
        let before_tools = app.enable_tools;
        app.handle_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert_eq!(app.enable_tools, !before_tools);
        assert_eq!(app.modal, ActiveModal::State);

        // `^N` opens ModelSelect from inside State modal.
        app.handle_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::ModelSelect);

        // `^B` from reading mode opens Config and resets scroll + preview skill.
        app.modal = ActiveModal::None;
        app.state_scroll = 7;
        app.state_tools_skill = Some("coder".into());
        app.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::State);
        assert_eq!(app.state_panel, super::super::StatePanel::Config);
        assert_eq!(app.state_scroll, 0);
        assert_eq!(app.state_tools_skill, None);

        // `^B` while State modal is open toggles it closed.
        app.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::None);

        // `q` also closes State modal and clears preview skill.
        app.modal = ActiveModal::State;
        app.state_tools_skill = Some("coder".into());
        app.handle_key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::None);
        assert_eq!(app.state_tools_skill, None);

        // `^P` switches from State modal to Memory modal.
        app.modal = ActiveModal::State;
        app.handle_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::Memory);
    }

    #[test]
    fn images_state_modal_renders_split_preview_and_drives_interactive_actions() {
        use crate::attachments::{ImageAttachment, ImageKind};
        use crate::engine::EngineCommand;
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};

        let tmp = tempfile::tempdir().unwrap();
        let img1 = tmp.path().join("paste_0001.png");
        let img2 = tmp.path().join("Krea2_00001_.png");
        image::ImageBuffer::from_fn(16, 16, |_, _| image::Rgba([220u8, 40, 40, 255]))
            .save(&img1)
            .unwrap();
        image::ImageBuffer::from_fn(24, 16, |_, _| image::Rgba([40u8, 120, 220, 255]))
            .save(&img2)
            .unwrap();

        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new("qwen3.8:27b".into(), Config::default(), cmd_tx);
        app.attachments = vec![
            ImageAttachment {
                id: 1,
                path: img1,
                name: "paste_0001.png".into(),
                kind: ImageKind::Paste,
                mime: "image/png".into(),
                dimensions: (16, 16),
                size_kb: 2,
                parent_id: None,
                is_external: false,
                content_hash: "h1".into(),
                queued_for_prompt: true,
                sent: false,
                pinned: false,
            },
            ImageAttachment {
                id: 2,
                path: img2,
                name: "Krea2_00001_.png".into(),
                kind: ImageKind::Generated,
                mime: "image/png".into(),
                dimensions: (24, 16),
                size_kb: 4,
                parent_id: Some(1),
                is_external: true,
                content_hash: "h2".into(),
                queued_for_prompt: false,
                sent: false,
                pinned: false,
            },
        ];

        app.modal = ActiveModal::State;
        app.state_panel = super::super::StatePanel::Context;

        let backend = TestBackend::new(100, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            buf_text.contains("Context (2 img · 1 queued)"),
            "{buf_text}"
        );
        assert!(buf_text.contains("i#1 [queued] [paste]"), "{buf_text}");
        assert!(buf_text.contains("i#2 [ref] [generated]"), "{buf_text}");
        assert!(buf_text.contains("← i#1"), "{buf_text}");
        assert!(buf_text.contains("16x16 (2KB)"), "{buf_text}");
        assert!(
            !buf_text.contains("(preview unavailable)"),
            "expected valid PNG thumbnail preview to render"
        );

        // Down moves selection to #2.
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(app.state_context_idx, 1);

        // Space toggles prompt queue for #2.
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::ToggleImageQueued(2)
        ));
        assert!(
            app.state_status_msg
                .as_deref()
                .is_some_and(|s| s.contains("Queued i#2"))
        );

        // `d` emits RemoveImage for selected #2.
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::RemoveImage(2)
        ));

        // Enter inserts `#2 ` into the prompt composer and switches to Prompt modal.
        app.text_area = super::super::create_text_area_with("Edit");
        app.text_area.move_cursor(ratatui_textarea::CursorMove::End);
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(app.text_area.lines().join("\n"), "Edit i#2 ");

        // Prompt modal displays queued-images badge in its title when typing normally.
        terminal.draw(|f| app.draw(f)).unwrap();
        let prompt_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            prompt_buf.contains("1 image queued (i#1)") && prompt_buf.contains("Edit i#2"),
            "{prompt_buf}"
        );
    }

    #[test]
    fn images_modal_disallows_removing_visible_sent_image_and_chat_shows_handle_badges() {
        use crate::attachments::{ImageAttachment, ImageKind};
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};

        let tmp = tempfile::tempdir().unwrap();
        let img1 = tmp.path().join("paste_0001.png");
        image::ImageBuffer::from_fn(16, 16, |_, _| image::Rgba([40u8, 200, 120, 255]))
            .save(&img1)
            .unwrap();

        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new("qwen3.8:27b".into(), Config::default(), cmd_tx);
        app.messages = vec![ChatMessage {
            images: Some(vec![String::new()]),
            image_ids: Some(vec![1]),
            image_names: Some(vec!["paste_0001.png".into()]),
            ..ChatMessage::new("user", "Check this out")
        }];
        app.attachments = vec![ImageAttachment {
            id: 1,
            path: img1,
            name: "paste_0001.png".into(),
            kind: ImageKind::Paste,
            mime: "image/png".into(),
            dimensions: (16, 16),
            size_kb: 2,
            parent_id: None,
            is_external: false,
            content_hash: "h1".into(),
            queued_for_prompt: false,
            sent: true,
            pinned: false,
        }];

        // Chat badge shows `[i#1]` instead of `[+1 img]`.
        assert_eq!(image_badge(&app.messages[0]), " [i#1]");

        app.modal = ActiveModal::State;
        app.state_panel = super::super::StatePanel::Context;

        let backend = TestBackend::new(110, 32);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(buf_text.contains("Context (1 img)"), "{buf_text}");
        assert!(buf_text.contains("i#1 [visible] [paste]"), "{buf_text}");
        assert!(buf_text.contains("visible to model (turn 1"), "{buf_text}");
        assert!(
            !buf_text.contains("[d] Remove"),
            "footer must hide `[d] Remove` for visible sent images: {buf_text}"
        );

        // Pressing `d` on a visible sent image must be disallowed (no command emitted).
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert!(
            cmd_rx.try_recv().is_err(),
            "must not emit RemoveImage for a visible sent image"
        );
        assert!(
            app.state_status_msg
                .as_deref()
                .is_some_and(|s| s.contains("Cannot remove i#1 while visible")),
            "status message: {:?}",
            app.state_status_msg
        );
    }

    #[test]
    fn prompt_tray_displays_queued_videos_and_drag_drop_paste_emits_import_file() {
        use crate::engine::{EngineCommand, EngineEvent};
        use crate::video_registry::{VideoAttachment, VideoKind, VideoMetadata};
        use crossterm::event::Event;
        use ratatui::{Terminal, backend::TestBackend};

        let dir = tempfile::tempdir().unwrap();
        let vid = dir.path().join("demo clip.mp4");
        std::fs::write(&vid, b"mp4").unwrap();

        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new("qwen3.8:27b".into(), Config::default(), cmd_tx);

        // Drag-and-drop paste in reading mode emits `EngineCommand::ImportFile`.
        let uri = format!(
            "file://{}\r\n",
            vid.display().to_string().replace(' ', "%20")
        );
        app.handle_term_event(Event::Paste(uri));
        match cmd_rx
            .try_recv()
            .expect("expected ImportFile on video drop")
        {
            EngineCommand::ImportFile(p) => assert_eq!(p, vid),
            other => panic!("unexpected command: {other:?}"),
        }

        // Receiving `VideosUpdated` with a queued video renders it in the prompt tray title.
        app.handle_engine_event(EngineEvent::VideosUpdated(vec![VideoAttachment {
            id: 1,
            path: vid.clone(),
            name: "demo clip.mp4".into(),
            kind: VideoKind::Attached,
            parent_id: None,
            last_frame_path: None,
            meta: VideoMetadata {
                width: Some(1920),
                height: Some(1080),
                fps: Some(30.0),
                duration: Some(4.0),
                frame_count: Some(120),
                has_audio: Some(true),
                is_vfr: false,
            },
            queued_for_prompt: true,
            sent: false,
        }]));
        app.modal = ActiveModal::Prompt;

        let backend = TestBackend::new(110, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            buf_text.contains("1 video queued (v#1 demo clip.mp4 30fps)"),
            "{buf_text}"
        );
    }

    #[test]
    fn prompt_popover_chains_completions_supports_layered_esc_and_auto_grows() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::Prompt;

        let backend = TestBackend::new(110, 30);
        let mut terminal = Terminal::new(backend).unwrap();

        // Type `/st` -> completion popover appears with `/state` and shortcut `^B`.
        for ch in ['/', 's', 't'] {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(app.is_completion_popup_open());
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(buf_text.contains("Command"), "{buf_text}");
        assert!(buf_text.contains("/state"), "{buf_text}");
        assert!(buf_text.contains("^B"), "{buf_text}");

        // Tab accepts `/state ` and immediately chains into `/state` subcommands.
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.text_area.lines().join("\n"), "/state ");
        assert!(app.is_completion_popup_open());
        let sub_labels: Vec<&str> = app
            .prompt_completion
            .snapshot
            .candidates
            .iter()
            .map(|c| c.label.as_str())
            .collect();
        assert!(sub_labels.contains(&"config"), "{sub_labels:?}");
        assert!(sub_labels.contains(&"tools"), "{sub_labels:?}");

        // First Esc dismisses the completion popover (staying in Prompt modal) and
        // collapses to the 1-line Signature Bar.
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert!(!app.is_completion_popup_open());
        terminal.draw(|f| app.draw(f)).unwrap();
        let sig_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(sig_buf.contains("/state"), "{sig_buf}");
        assert!(
            sig_buf.contains("[config|tools|context|pinned|media|files|images|videos]"),
            "{sig_buf}"
        );

        // Second Esc closes the prompt overlay cleanly.
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::None);

        // Re-open with Tab, clear, and verify `::` +CTX tool mode + auto-growing multiline height.
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        for ch in [':', ':', 'g', 'i', 't'] {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        terminal.draw(|f| app.draw(f)).unwrap();
        let tool_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(tool_buf.contains("Tools (+CTX)"), "{tool_buf}");
        assert!(tool_buf.contains("::git"), "{tool_buf}");

        // Auto-grow check: multi-line prompt gets taller than single-line prompt.
        app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        let single_h =
            app.active_overlay_rects(ratatui::layout::Rect::new(0, 0, 110, 30))[0].height;
        for _ in 0..5 {
            app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        }
        let multi_h = app.active_overlay_rects(ratatui::layout::Rect::new(0, 0, 110, 30))[0].height;
        assert!(
            multi_h > single_h,
            "expected prompt box to auto-grow: single={single_h}, multi={multi_h}"
        );
    }

    #[test]
    fn enter_submits_after_tab_completes_tool_with_chained_arg_popup() {
        use crate::engine::EngineCommand;
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::Prompt;

        // Type `:todo li` -> popup offers the `list` subaction.
        for ch in [':', 't', 'o', 'd', 'o', ' ', 'l', 'i'] {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        // Tab accepts `list` + trailing space; the chained arg popup opens.
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.text_area.lines().join("\n"), ":todo list ");
        assert!(app.is_completion_popup_open());

        // Enter submits instead of pulling in the highlighted next-arg candidate.
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let mut got_manual = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            if matches!(cmd, EngineCommand::RunManualTool { .. }) {
                got_manual = true;
            }
        }
        assert!(got_manual, "expected RunManualTool to be dispatched");
        assert!(app.text_area.lines().join("\n").trim().is_empty());

        // Explicit popup navigation on an empty trailing-space token still confirms
        // the highlighted candidate on Enter instead of submitting the bare prefix.
        app.modal = ActiveModal::Prompt;
        for ch in ['/', 's', 't', 'a', 't', 'e', ' '] {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(app.is_completion_popup_open());
        assert!(!app.prompt_completion.user_navigated);
        let expected_sub = app.prompt_completion.snapshot.candidates[1]
            .insert_text
            .clone();
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert!(app.prompt_completion.user_navigated);
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(
            app.text_area.lines().join("\n"),
            format!("/state {expected_sub}")
        );
        assert!(!app.prompt_completion.user_navigated);
    }

    #[test]
    fn tabbed_inspector_switches_tabs_and_drives_unified_media_and_pinned_actions() {
        use crate::engine::EngineCommand;
        use crate::video_registry::{VideoAttachment, VideoKind, VideoMetadata};
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};
        use std::path::PathBuf;

        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.pinned_pages.push(crate::session::PinnedPage {
            id: "p1".into(),
            title: "Rust Async Book".into(),
            url: "https://rust-lang.github.io/async-book".into(),
            captured_kind: "article".into(),
            content: "async content".into(),
            pinned_at: "2026-12-28T00:00:00Z".into(),
        });
        app.video_attachments.push(VideoAttachment {
            id: 1,
            path: PathBuf::from("/tmp/scene.mp4"),
            name: "scene.mp4".into(),
            kind: VideoKind::Generated,
            parent_id: None,
            last_frame_path: None,
            meta: VideoMetadata {
                width: Some(1280),
                height: Some(720),
                fps: Some(24.0),
                duration: Some(5.0),
                ..Default::default()
            },
            queued_for_prompt: false,
            sent: false,
        });

        // Open State Inspector with ^B -> Config tab; Tab cycles through all 3 tabs.
        app.modal = ActiveModal::None;
        app.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL));
        assert_eq!(app.modal, ActiveModal::State);
        assert_eq!(app.state_panel, super::super::StatePanel::Config);

        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.state_panel, super::super::StatePanel::Tools);

        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.state_panel, super::super::StatePanel::Context);

        // `d` on index 0 (pinned page) emits UnpinPage for selected page.
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::UnpinPage(Some(ref id)) if id == "p1"
        ));

        // Down moves to index 1 (video v#1) in the unified Context tab.
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(app.state_context_idx, 1);

        let backend = TestBackend::new(110, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(buf_text.contains("[1] Config"), "{buf_text}");
        assert!(buf_text.contains("[3] Context (2)"), "{buf_text}");
        assert!(buf_text.contains("v#1"), "{buf_text}");
        assert!(buf_text.contains("scene.mp4"), "{buf_text}");

        // Space queues video v#1; `d` removes v#1; Enter inserts `v#1 ` into prompt.
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::ToggleVideoQueued(1)
        ));
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::RemoveVideo(1)
        ));
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(app.text_area.lines().join("\n"), "v#1 ");
    }

    #[test]
    fn prompt_renders_fish_style_history_ghost_and_accepts_word_or_full() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::Prompt;
        app.prompt_history = vec!["refactor the completion engine cleanly".into()];

        for ch in "refact".chars() {
            app.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }

        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let buf_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            buf_text.contains("refactor the completion engine cleanly"),
            "expected inline ghost suggestion rendered: {buf_text}"
        );

        // Alt+Right accepts just the next word (`or`).
        app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::ALT));
        assert_eq!(app.text_area.lines().join("\n"), "refactor");

        // Plain Right accepts the rest of the suggestion.
        app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(
            app.text_area.lines().join("\n"),
            "refactor the completion engine cleanly"
        );
    }

    #[test]
    fn state_media_and_prompt_tray_support_audio_attachments() {
        use crate::audio_registry::{AudioAttachment, AudioKind, AudioMetadata};
        use crate::engine::{EngineCommand, EngineEvent};
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};
        use std::path::PathBuf;

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        // AudiosUpdated populates the prompt tray badge when queued.
        app.handle_engine_event(EngineEvent::AudiosUpdated(vec![AudioAttachment {
            id: 1,
            path: PathBuf::from("/tmp/song.flac"),
            name: "song.flac".into(),
            kind: AudioKind::Attached,
            parent_id: None,
            meta: AudioMetadata {
                duration: Some(12.4),
                sample_rate: Some(48_000),
                channels: Some(2),
                codec: Some("flac".into()),
                bit_rate: Some(1_024_000),
            },
            queued_for_prompt: true,
            sent: false,
        }]));
        app.modal = ActiveModal::Prompt;

        let backend = TestBackend::new(110, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let prompt_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            prompt_buf.contains("1 audio queued (a#1 song.flac 12.4s)"),
            "{prompt_buf}"
        );

        // Open State -> Context panel and inspect audio entry + actions.
        app.modal = ActiveModal::State;
        app.state_panel = super::super::StatePanel::Context;
        app.state_context_idx = 0;

        terminal.draw(|f| app.draw(f)).unwrap();
        let media_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(media_buf.contains("[3] Context (1)"), "{media_buf}");
        assert!(media_buf.contains("a#1"), "{media_buf}");
        assert!(media_buf.contains("song.flac"), "{media_buf}");
        assert!(media_buf.contains("48 kHz"), "{media_buf}");

        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::ToggleAudioQueued(1)
        ));
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::RemoveAudio(1)
        ));
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(app.text_area.lines().join("\n"), "a#1 ");
    }

    #[test]
    fn context_tab_handles_attached_files_dirs_inline_toggle_and_chat_badge() {
        use crate::engine::{EngineCommand, EngineEvent};
        use crate::file_registry::FileAttachment;
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        use ratatui::{Terminal, backend::TestBackend};

        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("notes.md");
        let dir = tmp.path().join("external_proj");
        std::fs::write(&file, "# Architecture\nLine two\n").unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\n").unwrap();

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        app.handle_engine_event(EngineEvent::FilesUpdated(vec![
            FileAttachment {
                id: 1,
                path: file,
                name: "notes.md".into(),
                is_dir: false,
                size_bytes: 24,
                line_count: Some(2),
                is_binary: false,
                inline_pinned: false,
                pinned_at: "2026-12-28 12:00:00".into(),
            },
            FileAttachment {
                id: 1,
                path: dir,
                name: "external_proj".into(),
                is_dir: true,
                size_bytes: 0,
                line_count: None,
                is_binary: false,
                inline_pinned: false,
                pinned_at: "2026-12-28 12:00:01".into(),
            },
        ]));

        // Chat header badge surfaces attached file & dir counts.
        app.modal = ActiveModal::None;
        let backend = TestBackend::new(110, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.draw(f)).unwrap();
        let chat_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(chat_buf.contains("[1 file · 1 dir]"), "{chat_buf}");

        // Open State -> Context tab: shows f#1 [ref] with text preview and d#1 [dir].
        app.modal = ActiveModal::State;
        app.state_panel = super::super::StatePanel::Context;
        app.state_context_idx = 0;

        terminal.draw(|f| app.draw(f)).unwrap();
        let ctx_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(ctx_buf.contains("[3] Context (2)"), "{ctx_buf}");
        assert!(ctx_buf.contains("f#1 [ref] notes.md"), "{ctx_buf}");
        assert!(ctx_buf.contains("d#1 [dir] external_proj/"), "{ctx_buf}");
        assert!(ctx_buf.contains("# Architecture"), "{ctx_buf}");

        // Space toggles inline pin on f#1.
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::ToggleFileInline(1)
        ));

        // Down selects d#1 [dir]; Enter inserts `d#1 ` into prompt.
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(app.state_context_idx, 1);
        terminal.draw(|f| app.draw(f)).unwrap();
        let dir_buf: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(dir_buf.contains("Cargo.toml"), "{dir_buf}");

        // `d` emits RemoveFile for d#1.
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert!(matches!(
            cmd_rx.try_recv().unwrap(),
            EngineCommand::RemoveFile {
                id: 1,
                is_dir: true
            }
        ));

        // Enter inserts `d#1 ` into prompt modal.
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(app.text_area.lines().join("\n"), "d#1 ");
    }
}
