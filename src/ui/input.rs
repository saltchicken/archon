use super::{
    ActiveModal, ContextItemIdx, ContextMenu, ContextMenuAction, StatePanel, TuiApp,
    render::format_assistant_display,
};
use crate::attachments::{copy_image_to_clipboard, copy_text_to_clipboard};
use crate::engine::{EngineCommand, TruncatedToolAction};
use crate::session::ChatMessage;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Position;

impl TuiApp {
    fn find_msg_at(&self, visual_y: usize) -> Option<(usize, usize)> {
        self.msg_visual_ranges
            .iter()
            .find(|(_, start, end)| (*start..*end).contains(&visual_y))
            .map(|&(i, start, _)| (i, start))
    }

    fn find_sticky_header_msg(&self) -> Option<usize> {
        if self.chat_scroll == 0 {
            return None;
        }
        let first_is_body = self
            .msg_visual_ranges
            .iter()
            .find(|(_, start, end)| (*start..*end).contains(&self.chat_scroll))
            .is_some_and(|&(_, start, end)| self.chat_scroll > start && self.chat_scroll + 1 < end);
        if !first_is_body {
            return None;
        }
        self.msg_visual_ranges
            .iter()
            .rev()
            .find(|(_, start, _)| *start < self.chat_scroll)
            .map(|&(i, _, _)| i)
    }

    fn scroll_chat(&mut self, delta: isize) {
        if delta < 0 {
            self.follow_tail = false;
            self.chat_scroll = self.chat_scroll.saturating_sub(delta.unsigned_abs());
        } else {
            self.chat_scroll = self.chat_scroll.saturating_add(delta as usize);
            if self.chat_scroll >= self.max_chat_scroll() {
                self.follow_tail = true;
            }
        }
    }

    fn message_text_for(m: &ChatMessage) -> String {
        if !m.content.trim().is_empty() {
            return m.content.clone();
        }
        if m.role == "assistant" {
            return format_assistant_display(m);
        }
        m.content.clone()
    }

    fn message_block_text(&self, idx: usize) -> Option<String> {
        if idx < self.messages.len() {
            Some(Self::message_text_for(&self.messages[idx]))
        } else if idx == self.messages.len() {
            if self.is_streaming {
                if !self.streaming_text.is_empty() {
                    Some(self.streaming_text.clone())
                } else if !self.streaming_thought.is_empty() {
                    Some(self.streaming_thought.clone())
                } else {
                    None
                }
            } else {
                self.active_tool_status.clone()
            }
        } else {
            self.queued_messages
                .get(idx.saturating_sub(self.messages.len() + 1))
                .map(|m| m.content.clone())
        }
    }

    fn chat_msg_idx_at(&self, pos: Position) -> Option<usize> {
        let inner = self.chat_inner_area();
        let inner_y = usize::from(pos.y.saturating_sub(inner.y));
        let visual_y = inner_y + self.chat_scroll;

        if inner.contains(pos) && inner_y == 0 {
            self.find_sticky_header_msg()
                .or_else(|| self.find_msg_at(visual_y).map(|(i, _)| i))
        } else {
            self.find_msg_at(visual_y).map(|(i, _)| i)
        }
    }

    fn context_target_text(&self, x: u16, y: u16) -> String {
        match self.modal {
            ActiveModal::ToolApproval => {
                return self
                    .pending_tool
                    .as_ref()
                    .map(|(p, _, _)| p.clone())
                    .unwrap_or_default();
            }
            ActiveModal::TruncatedTool => {
                return self
                    .pending_truncated
                    .as_ref()
                    .map(|p| p.preview.clone())
                    .unwrap_or_default();
            }
            ActiveModal::Memory => return self.memory_area.lines().join("\n"),
            ActiveModal::AddFile => return self.file_path_input.clone(),
            ActiveModal::Sessions => {
                return self
                    .filtered_sessions()
                    .get(self.session_idx)
                    .map(|s| s.title.clone())
                    .unwrap_or_default();
            }
            ActiveModal::ModelSelect => {
                return self
                    .config
                    .models
                    .get(self.model_idx)
                    .map(|m| m.name.clone())
                    .unwrap_or_default();
            }
            ActiveModal::Prompt => return self.text_area.lines().join("\n"),
            ActiveModal::State => return String::new(),
            ActiveModal::ConfirmCancel => return String::new(),
            ActiveModal::Help => return String::new(),
            ActiveModal::Logs => return String::new(),
            ActiveModal::None => {}
        }

        let pos = Position::new(x, y);
        if self.chat_area.contains(pos) {
            let inner = self.chat_inner_area();
            let inner_x = usize::from(x.saturating_sub(inner.x));
            let inner_y = usize::from(y.saturating_sub(inner.y));
            let visual_y = inner_y + self.chat_scroll;

            if inner.contains(pos)
                && !(inner_y == 0 && self.find_sticky_header_msg().is_some())
                && let Some(btn) = self
                    .code_copy_buttons
                    .iter()
                    .find(|b| b.visual_y == visual_y && b.x_range.contains(&inner_x))
            {
                return btn.code.clone();
            }

            if let Some(idx) = self.chat_msg_idx_at(pos)
                && let Some(text) = self.message_block_text(idx)
            {
                return text;
            }
        }

        if self.is_streaming {
            if !self.streaming_text.is_empty() {
                return self.streaming_text.clone();
            }
            if !self.streaming_thought.is_empty() {
                return self.streaming_thought.clone();
            }
        }
        if let Some(last_msg) = self.messages.last() {
            return Self::message_text_for(last_msg);
        }
        self.text_area.lines().join("\n")
    }

    /// Returns the embedded media placement under `(x, y)`, if any.
    fn embedded_media_at(&self, x: u16, y: u16) -> Option<&super::images::EmbeddedImagePlacement> {
        if self.modal != ActiveModal::None || self.context_menu.is_some() {
            return None;
        }
        let inner = self.chat_inner_area();
        if !inner.contains(Position::new(x, y)) {
            return None;
        }
        let inner_x = usize::from(x.saturating_sub(inner.x));
        let inner_y = usize::from(y.saturating_sub(inner.y));
        let visual_y = inner_y + self.chat_scroll;
        self.embedded_images.iter().find(|p| {
            visual_y >= p.visual_y
                && visual_y < p.visual_y + p.height as usize
                && inner_x >= p.x_offset as usize
                && inner_x < (p.x_offset + p.width) as usize
        })
    }

    fn context_target_fork_idx(&self, x: u16, y: u16) -> Option<usize> {
        let pos = Position::new(x, y);
        if self.modal != ActiveModal::None || !self.chat_area.contains(pos) {
            return None;
        }
        let target_idx = self.chat_msg_idx_at(pos)?;
        self.messages
            .get(target_idx)
            .is_some_and(ChatMessage::is_forkable)
            .then_some(target_idx)
    }

    fn context_target_tool_call(&self, x: u16, y: u16) -> Option<String> {
        let pos = Position::new(x, y);
        if self.modal != ActiveModal::None || !self.chat_area.contains(pos) {
            return None;
        }
        let target_idx = self.chat_msg_idx_at(pos)?;
        let msg = self.messages.get(target_idx)?;
        if msg.role != "tool" {
            return None;
        }
        let call = super::render::find_associated_tool_call(&self.messages, target_idx)?;
        Some(crate::tools::format_manual_tool_call(call))
    }

    pub(super) fn header_msg_at(&self, pos: Position) -> Option<usize> {
        if self.modal != ActiveModal::None || self.context_menu.is_some() {
            return None;
        }
        let inner = self.chat_inner_area();
        if !inner.contains(pos) {
            return None;
        }
        let inner_y = usize::from(pos.y.saturating_sub(inner.y));
        let visual_y = inner_y + self.chat_scroll;

        let target_idx = if inner_y == 0
            && let Some(sticky_idx) = self.find_sticky_header_msg()
        {
            sticky_idx
        } else if let Some((i, start_y)) = self.find_msg_at(visual_y)
            && visual_y == start_y
        {
            i
        } else {
            return None;
        };

        // Report whichever message header is under the cursor, regardless of
        // role. Consumers apply their own eligibility filter (fork badges check
        // `is_forkable`, preserve badges check user/tool), so gating here to
        // forkable messages would make non-forkable headers (user/tool) unable
        // to ever become `hovered_header_msg` and hide the preserve icon.
        self.messages
            .get(target_idx)
            .is_some()
            .then_some(target_idx)
    }

    fn execute_context_menu_action(&mut self, action: ContextMenuAction, target_text: &str) {
        match action {
            ContextMenuAction::CopyToClipboard => {
                if let Err(e) = copy_text_to_clipboard(target_text) {
                    self.push_error_message(format!("Failed to copy to clipboard: {e}"));
                }
            }
            ContextMenuAction::ForkConversation(msg_idx) => {
                self.fork_from_message(msg_idx);
            }
            ContextMenuAction::StageToolCall(cmd) => {
                self.text_area = super::create_text_area_with(&cmd);
                self.prompt_history_idx = None;
                self.prompt_completion.dismissed = true;
                self.refresh_prompt_completion();
                self.modal = ActiveModal::Prompt;
            }
            ContextMenuAction::CopyImageToClipboard(path) => {
                if let Err(e) = copy_image_to_clipboard(&path) {
                    self.push_error_message(format!("Failed to copy image to clipboard: {e}"));
                }
            }
            ContextMenuAction::SaveMediaToOutput { path, kind } => {
                let _ = self.cmd_tx.send(EngineCommand::SaveMedia {
                    target: crate::engine::SaveMediaTarget::Path {
                        path,
                        kind: Some(kind),
                    },
                    custom_name: None,
                    from_modal: false,
                });
            }
        }
    }

    pub(super) fn handle_mouse(&mut self, mouse: MouseEvent) {
        let (x, y) = (mouse.column, mouse.row);
        self.last_mouse_pos = Some(Position::new(x, y));

        if matches!(mouse.kind, MouseEventKind::Down(MouseButton::Right)) {
            // Right-clicking directly on an embedded image or video preview
            // offers dedicated media actions (copy image/preview, save actual
            // media file to output folder) instead of copying message text.
            if let Some(placement) = self.embedded_media_at(x, y) {
                let media_path = placement.path.clone();
                let placement_kind = placement.kind;
                let copy_path = self
                    .inline_images
                    .copyable_image_path(&media_path, placement_kind);
                let save_kind = match placement_kind {
                    super::markdown::InlineMediaKind::Image => {
                        crate::external_files::MediaFileKind::Image
                    }
                    super::markdown::InlineMediaKind::Video => {
                        crate::external_files::MediaFileKind::Video
                    }
                };
                let mut actions = Vec::new();
                if let Some(img_path) = copy_path {
                    actions.push(ContextMenuAction::CopyImageToClipboard(img_path));
                }
                actions.push(ContextMenuAction::SaveMediaToOutput {
                    path: media_path,
                    kind: save_kind,
                });
                if let Some(cmd) = self.context_target_tool_call(x, y) {
                    actions.push(ContextMenuAction::StageToolCall(cmd));
                }
                self.context_menu = Some(ContextMenu {
                    x,
                    y,
                    selected: 0,
                    actions,
                    target_text: String::new(),
                });
                return;
            }
            let target_text = self.context_target_text(x, y);
            let mut actions = vec![ContextMenuAction::CopyToClipboard];
            if let Some(fork_idx) = self.context_target_fork_idx(x, y) {
                actions.push(ContextMenuAction::ForkConversation(fork_idx));
            }
            if let Some(cmd) = self.context_target_tool_call(x, y) {
                actions.push(ContextMenuAction::StageToolCall(cmd));
            }
            self.context_menu = Some(ContextMenu {
                x,
                y,
                selected: 0,
                actions,
                target_text,
            });
            return;
        }

        if self.context_menu.is_some() {
            let screen = self.term_area;
            match mouse.kind {
                MouseEventKind::Moved | MouseEventKind::Drag(_) => {
                    if let Some(menu) = self.context_menu.as_mut()
                        && let Some(idx) = menu.item_at(screen, x, y)
                    {
                        menu.selected = idx;
                    }
                }
                MouseEventKind::Down(MouseButton::Left) => {
                    if let Some(menu) = self.context_menu.take()
                        && let Some(idx) = menu.item_at(screen, x, y)
                        && let Some(action) = menu.actions.get(idx).cloned()
                    {
                        self.execute_context_menu_action(action, &menu.target_text);
                    }
                }
                MouseEventKind::ScrollUp => {
                    if let Some(menu) = self.context_menu.as_mut() {
                        menu.selected = menu.selected.saturating_sub(1);
                    }
                }
                MouseEventKind::ScrollDown => {
                    if let Some(menu) = self.context_menu.as_mut()
                        && menu.selected + 1 < menu.actions.len()
                    {
                        menu.selected += 1;
                    }
                }
                _ => {}
            }
            return;
        }

        match self.modal {
            ActiveModal::Sessions => {
                match mouse.kind {
                    MouseEventKind::ScrollUp => {
                        self.session_idx = self.session_idx.saturating_sub(1);
                    }
                    MouseEventKind::ScrollDown
                        if self.session_idx + 1 < self.filtered_sessions().len() =>
                    {
                        self.session_idx += 1;
                    }
                    _ => {}
                }
                return;
            }
            ActiveModal::ToolApproval => {
                match mouse.kind {
                    MouseEventKind::ScrollUp => {
                        self.tool_scroll = self.tool_scroll.saturating_sub(3);
                    }
                    MouseEventKind::ScrollDown => {
                        self.tool_scroll = self.tool_scroll.saturating_add(3);
                    }
                    _ => {}
                }
                return;
            }
            ActiveModal::TruncatedTool => {
                if let Some(ref mut pending) = self.pending_truncated {
                    match mouse.kind {
                        MouseEventKind::ScrollUp => {
                            pending.scroll = pending.scroll.saturating_sub(3);
                        }
                        MouseEventKind::ScrollDown => {
                            pending.scroll = pending.scroll.saturating_add(3);
                        }
                        MouseEventKind::Down(MouseButton::Left) => {
                            if pending.collapsed {
                                pending.collapsed = false;
                            } else {
                                pending.unfolded = !pending.unfolded;
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            // Scroll wheel navigates the completion popover when open; other pointer
            // events are absorbed so they don't fall through to chat hit-testing.
            ActiveModal::Prompt => {
                if self.is_completion_popup_open() {
                    let count = self.prompt_completion.snapshot.candidates.len();
                    match mouse.kind {
                        MouseEventKind::ScrollUp if count > 0 => {
                            self.prompt_completion.selected =
                                self.prompt_completion.selected.saturating_sub(1);
                            self.prompt_completion.user_navigated = true;
                        }
                        MouseEventKind::ScrollDown
                            if self.prompt_completion.selected + 1 < count =>
                        {
                            self.prompt_completion.selected += 1;
                            self.prompt_completion.user_navigated = true;
                        }
                        _ => {}
                    }
                }
                return;
            }
            ActiveModal::Help => return,
            ActiveModal::Logs => {
                match mouse.kind {
                    MouseEventKind::ScrollUp => {
                        self.logs.follow_tail = false;
                        self.logs.scroll = self.logs.scroll.saturating_sub(3);
                    }
                    MouseEventKind::ScrollDown => {
                        self.logs.follow_tail = false;
                        self.logs.scroll = self.logs.scroll.saturating_add(3);
                    }
                    _ => {}
                }
                return;
            }
            ActiveModal::State => {
                match mouse.kind {
                    MouseEventKind::ScrollUp => match self.state_panel {
                        StatePanel::Context => {
                            self.state_context_idx = self.state_context_idx.saturating_sub(1);
                            self.state_status_msg = None;
                        }
                        _ => {
                            self.state_scroll = self.state_scroll.saturating_sub(1);
                        }
                    },
                    MouseEventKind::ScrollDown => match self.state_panel {
                        StatePanel::Context => {
                            let total = self.total_context_count();
                            if total > 0 {
                                self.state_context_idx =
                                    (self.state_context_idx + 1).min(total - 1);
                            }
                            self.state_status_msg = None;
                        }
                        _ => {
                            self.state_scroll = self.state_scroll.saturating_add(1);
                        }
                    },
                    _ => {}
                }
                return;
            }
            _ => {}
        }

        let pos = Position::new(x, y);
        if !self.chat_area.contains(pos) {
            return;
        }

        let inner = self.chat_inner_area();
        let inner_y = usize::from(y.saturating_sub(inner.y));
        let visual_y = inner_y + self.chat_scroll;

        match mouse.kind {
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                let is_up = mouse.kind == MouseEventKind::ScrollUp;
                self.scroll_chat(if is_up { -3 } else { 3 });
            }

            MouseEventKind::Down(MouseButton::Left) if inner.contains(pos) => {
                let inner_x = usize::from(x.saturating_sub(inner.x));
                if inner_y == 0
                    && let Some(sticky_idx) = self.find_sticky_header_msg()
                {
                    if self
                        .fork_buttons
                        .iter()
                        .any(|b| b.msg_idx == sticky_idx && b.x_range.contains(&inner_x))
                    {
                        self.fork_from_message(sticky_idx);
                    } else if self
                        .preserve_buttons
                        .iter()
                        .any(|b| b.msg_idx == sticky_idx && b.x_range.contains(&inner_x))
                    {
                        self.toggle_preserve_on_compact(sticky_idx);
                    } else if let Some(state) = self.msg_states.get_mut(sticky_idx) {
                        state.collapsed = !state.collapsed;
                    }
                } else if let Some(link) = self
                    .links
                    .iter()
                    .find(|l| l.visual_y == visual_y && l.x_range.contains(&inner_x))
                {
                    let target = link.target.clone();
                    if let Err(e) = super::open::open_link(&target) {
                        self.push_error_message(format!("Failed to open: {e}"));
                    }
                } else if let Some(btn) = self
                    .fork_buttons
                    .iter()
                    .find(|b| b.visual_y == visual_y && b.x_range.contains(&inner_x))
                {
                    let target_idx = btn.msg_idx;
                    self.fork_from_message(target_idx);
                } else if let Some(btn) = self
                    .preserve_buttons
                    .iter()
                    .find(|b| b.visual_y == visual_y && b.x_range.contains(&inner_x))
                {
                    let target_idx = btn.msg_idx;
                    self.toggle_preserve_on_compact(target_idx);
                } else if let Some(btn) = self
                    .code_copy_buttons
                    .iter()
                    .find(|b| b.visual_y == visual_y && b.x_range.contains(&inner_x))
                {
                    let code = btn.code.clone();
                    let target = (btn.msg_idx, btn.content_idx);
                    match copy_text_to_clipboard(&code) {
                        Ok(()) => {
                            self.copied_code_flash = Some((
                                target,
                                std::time::Instant::now() + std::time::Duration::from_millis(1500),
                            ));
                        }
                        Err(e) => {
                            self.push_error_message(format!("Failed to copy to clipboard: {e}"));
                        }
                    }
                } else if let Some(btn) = self
                    .knowledge_fold_buttons
                    .iter()
                    .find(|b| b.visual_y == visual_y)
                {
                    if let Some(state) = self.msg_states.get_mut(btn.msg_idx) {
                        state.knowledge_collapsed = !state.knowledge_collapsed;
                    }
                } else if let Some((i, start_y)) = self.find_msg_at(visual_y)
                    && visual_y == start_y
                    && let Some(state) = self.msg_states.get_mut(i)
                {
                    state.collapsed = !state.collapsed;
                }
            }
            _ => {}
        }
    }

    pub(super) fn handle_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        if ctrl && key.code == KeyCode::Char('q') {
            return true;
        }

        // Ctrl+/ toggles the hotkey & command reference from anywhere.
        if ctrl && key.code == KeyCode::Char('/') {
            self.context_menu = None;
            self.modal = if self.modal == ActiveModal::Help {
                ActiveModal::None
            } else {
                self.help_scroll = 0;
                ActiveModal::Help
            };
            return false;
        }

        if self.context_menu.is_some() {
            self.handle_context_menu_key(key.code);
            return false;
        }

        match self.modal {
            ActiveModal::Prompt => return self.handle_prompt_modal_key(key, ctrl, shift),
            ActiveModal::AddFile => self.handle_add_file_key(key.code),
            ActiveModal::Sessions => self.handle_sessions_key(key.code, ctrl),
            ActiveModal::ToolApproval => self.handle_tool_approval_key(key.code, ctrl, shift),
            ActiveModal::TruncatedTool => self.handle_truncated_tool_key(key.code, ctrl, shift),
            ActiveModal::ModelSelect => self.handle_model_select_key(key.code),
            ActiveModal::Memory => self.handle_memory_key(key, ctrl, shift),
            ActiveModal::State => self.handle_state_key(key.code, ctrl),
            ActiveModal::ConfirmCancel => self.handle_confirm_cancel_key(key.code),
            ActiveModal::Help => self.handle_help_key(key.code),
            ActiveModal::Logs => self.handle_logs_key(key.code, ctrl),
            ActiveModal::None => return self.handle_reading_mode_key(key, ctrl),
        }
        false
    }

    fn handle_context_menu_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc => self.context_menu = None,
            KeyCode::Up | KeyCode::Char('k') => {
                if let Some(menu) = self.context_menu.as_mut() {
                    menu.selected = menu.selected.saturating_sub(1);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if let Some(menu) = self.context_menu.as_mut()
                    && menu.selected + 1 < menu.actions.len()
                {
                    menu.selected += 1;
                }
            }
            KeyCode::Enter | KeyCode::Char(' ' | 'c') => {
                if let Some(menu) = self.context_menu.take()
                    && let Some(action) = menu.actions.get(menu.selected).cloned()
                {
                    self.execute_context_menu_action(action, &menu.target_text);
                }
            }
            _ => {}
        }
    }

    fn handle_add_file_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc => self.modal = ActiveModal::None,
            KeyCode::Enter => {
                let paths =
                    crate::external_files::parse_file_paths_from_text(&self.file_path_input);
                for path in paths {
                    let _ = self.cmd_tx.send(EngineCommand::ImportFile(path));
                }
                self.file_path_input.clear();
                self.modal = ActiveModal::None;
            }
            KeyCode::Backspace => {
                self.file_path_input.pop();
            }
            KeyCode::Char(c) => self.file_path_input.push(c),
            _ => {}
        }
    }

    fn selected_session_id(&self) -> Option<String> {
        self.filtered_sessions()
            .get(self.session_idx)
            .map(|s| s.id.clone())
    }

    fn handle_sessions_key(&mut self, code: KeyCode, ctrl: bool) {
        match code {
            KeyCode::Esc => self.modal = ActiveModal::None,
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Left | KeyCode::Right => {
                self.toggle_session_view();
            }
            KeyCode::Char('s' | 't') if ctrl => {
                self.toggle_session_view();
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.session_idx = self.session_idx.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.session_idx + 1 < self.filtered_sessions().len() {
                    self.session_idx += 1;
                }
            }
            KeyCode::Enter => {
                if let Some(id) = self.selected_session_id() {
                    self.fork_flash = None;
                    let _ = self.cmd_tx.send(EngineCommand::LoadSession(id));
                    self.modal = ActiveModal::None;
                }
            }
            KeyCode::Char('p' | 'P') => {
                if let Some(id) = self.selected_session_id() {
                    let _ = self.cmd_tx.send(EngineCommand::TogglePinSession(Some(id)));
                }
            }
            KeyCode::Char('d' | 'D') | KeyCode::Delete => {
                if let Some(id) = self.selected_session_id() {
                    let _ = self.cmd_tx.send(EngineCommand::DeleteSession(id));
                }
            }
            _ => {}
        }
    }

    /// Help modal: close on Esc / `q` / `^B`, scroll with j/k/arrows/PgUp/PgDn.
    fn handle_help_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('b') => {
                self.modal = ActiveModal::None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.help_scroll = self.help_scroll.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.help_scroll = self.help_scroll.saturating_add(1);
            }
            KeyCode::PageUp => {
                self.help_scroll = self.help_scroll.saturating_sub(10);
            }
            KeyCode::PageDown => {
                self.help_scroll = self.help_scroll.saturating_add(10);
            }
            _ => {}
        }
    }

    fn handle_confirm_cancel_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Enter | KeyCode::Char('y' | 'Y') => {
                self.modal = ActiveModal::None;
                self.active_turn_skill = None;
                self.follow_tail = true;
                let _ = self.cmd_tx.send(EngineCommand::CancelStream);
            }
            KeyCode::Esc | KeyCode::Char('n' | 'N') => {
                self.modal = ActiveModal::None;
            }
            _ => {}
        }
    }

    fn handle_tool_approval_key(&mut self, code: KeyCode, ctrl: bool, shift: bool) {
        match code {
            KeyCode::Enter => self.resolve_modal_tool(true, false),
            KeyCode::Char('a') if ctrl => self.resolve_modal_tool(true, true),
            KeyCode::Esc if shift => {
                self.pending_tool = None;
                self.tool_feedback.clear();
                self.modal = ActiveModal::None;
                self.follow_tail = true;
                let _ = self.cmd_tx.send(EngineCommand::CancelStream);
            }
            KeyCode::Esc => self.resolve_modal_tool(false, false),
            KeyCode::Up => self.tool_scroll = self.tool_scroll.saturating_sub(1),
            KeyCode::Down => self.tool_scroll = self.tool_scroll.saturating_add(1),
            KeyCode::PageUp => self.tool_scroll = self.tool_scroll.saturating_sub(10),
            KeyCode::PageDown => self.tool_scroll = self.tool_scroll.saturating_add(10),
            KeyCode::Backspace => {
                self.tool_feedback.pop();
            }
            KeyCode::Char(c) if !ctrl => self.tool_feedback.push(c),
            _ => {}
        }
    }

    fn handle_truncated_tool_key(&mut self, code: KeyCode, ctrl: bool, shift: bool) {
        match code {
            KeyCode::Enter => {
                self.resolve_truncated_modal(TruncatedToolAction::ProceedTruncated);
            }
            KeyCode::Char('f') if ctrl => {
                self.resolve_truncated_modal(TruncatedToolAction::ProceedFull);
            }
            KeyCode::Char('c') if ctrl => {
                self.resolve_truncated_modal(TruncatedToolAction::CondenseTruncated);
            }
            KeyCode::Char('g') if ctrl => {
                self.resolve_truncated_modal(TruncatedToolAction::CondenseFull);
            }
            KeyCode::Delete => {
                self.resolve_truncated_modal(TruncatedToolAction::Discard);
            }
            KeyCode::Char('x') if ctrl => {
                self.truncated_guide_prompt.clear();
            }
            KeyCode::Tab => {
                if let Some(ref mut pending) = self.pending_truncated {
                    if pending.collapsed {
                        pending.collapsed = false;
                    } else if !pending.unfolded {
                        pending.unfolded = true;
                    } else {
                        pending.collapsed = true;
                        pending.unfolded = false;
                        pending.scroll = 0;
                    }
                }
            }
            KeyCode::Esc if shift => {
                self.pending_truncated = None;
                self.truncated_guide_prompt.clear();
                self.modal = ActiveModal::None;
                self.follow_tail = true;
                let _ = self.cmd_tx.send(EngineCommand::CancelStream);
            }
            KeyCode::Esc => {
                self.resolve_truncated_modal(TruncatedToolAction::Discard);
            }
            KeyCode::Up => {
                if let Some(ref mut pending) = self.pending_truncated {
                    pending.scroll = pending.scroll.saturating_sub(1);
                }
            }
            KeyCode::Down => {
                if let Some(ref mut pending) = self.pending_truncated {
                    pending.scroll = pending.scroll.saturating_add(1);
                }
            }
            KeyCode::PageUp => {
                if let Some(ref mut pending) = self.pending_truncated {
                    pending.scroll = pending.scroll.saturating_sub(10);
                }
            }
            KeyCode::PageDown => {
                if let Some(ref mut pending) = self.pending_truncated {
                    pending.scroll = pending.scroll.saturating_add(10);
                }
            }
            KeyCode::Backspace => {
                self.truncated_guide_prompt.pop();
            }
            KeyCode::Char(c) if !ctrl => {
                self.truncated_guide_prompt.push(c);
            }
            _ => {}
        }
    }

    fn handle_model_select_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Esc => self.modal = ActiveModal::None,
            KeyCode::Up => self.model_idx = self.model_idx.saturating_sub(1),
            KeyCode::Down if self.model_idx + 1 < self.config.models.len() => {
                self.model_idx += 1;
            }
            KeyCode::Enter => {
                if let Some(preset) = self.config.models.get(self.model_idx) {
                    let _ = self.cmd_tx.send(EngineCommand::SwitchModel {
                        model: preset.name.clone(),
                        num_ctx: preset.context,
                        max_tool_output_size: preset.max_tool_output_size,
                    });
                }
                self.modal = ActiveModal::None;
            }
            _ => {}
        }
    }

    fn handle_memory_key(&mut self, key: KeyEvent, ctrl: bool, shift: bool) {
        match key.code {
            KeyCode::Esc => self.modal = ActiveModal::None,
            KeyCode::Char('e') if ctrl => {
                self.memory_enabled_draft = !self.memory_enabled_draft;
            }
            KeyCode::Char('x') if ctrl => {
                self.memory_area = super::create_memory_area("");
            }
            KeyCode::Enter if shift => {
                self.memory_area.insert_newline();
            }
            KeyCode::Enter => {
                self.save_memory_modal();
            }
            _ => {
                self.memory_area.input(key);
            }
        }
    }

    /// Handles tab switching shared across all panels of the unified State Inspector (`^B`).
    fn try_switch_state_tab(&mut self, code: KeyCode, ctrl: bool) -> bool {
        if ctrl {
            return false;
        }
        match code {
            KeyCode::Tab | KeyCode::Right => {
                self.switch_state_panel(self.state_panel.next());
                true
            }
            KeyCode::BackTab | KeyCode::Left => {
                self.switch_state_panel(self.state_panel.prev());
                true
            }
            KeyCode::Char('1') => {
                self.switch_state_panel(StatePanel::Config);
                true
            }
            KeyCode::Char('2') => {
                self.switch_state_panel(StatePanel::Tools);
                true
            }
            KeyCode::Char('3') => {
                self.switch_state_panel(StatePanel::Context);
                true
            }
            _ => false,
        }
    }

    /// Unified tabbed State Inspector (`^B`): Tab/Left/Right/1-3 switches tabs;
    /// Esc/q/^B closes; honors ^N/^P/^T shortcuts; drives interactive Context tab.
    fn handle_state_key(&mut self, code: KeyCode, ctrl: bool) {
        if self.try_switch_state_tab(code, ctrl) {
            return;
        }
        if self.state_panel == StatePanel::Context {
            self.handle_context_state_key(code, ctrl);
            return;
        }
        match code {
            KeyCode::Esc => {
                self.modal = ActiveModal::None;
                self.state_tools_skill = None;
                self.state_status_msg = None;
            }
            KeyCode::Char('q') if !ctrl => {
                self.modal = ActiveModal::None;
                self.state_tools_skill = None;
                self.state_status_msg = None;
            }
            KeyCode::Char('b') if ctrl => {
                self.modal = ActiveModal::None;
                self.state_tools_skill = None;
                self.state_status_msg = None;
            }
            KeyCode::Char('t') if ctrl => {
                self.enable_tools = !self.enable_tools;
            }
            KeyCode::Char('n') if ctrl => {
                self.state_tools_skill = None;
                self.state_status_msg = None;
                if self.config.models.is_empty() {
                    self.modal = ActiveModal::None;
                    self.scroll_to_bottom();
                }
                self.handle_global_shortcut(KeyCode::Char('n'));
            }
            KeyCode::Char('p') if ctrl => {
                self.state_tools_skill = None;
                self.state_status_msg = None;
                self.open_memory_modal();
            }
            KeyCode::Up => {
                self.state_scroll = self.state_scroll.saturating_sub(1);
            }
            KeyCode::Char('k') if !ctrl => {
                self.state_scroll = self.state_scroll.saturating_sub(1);
            }
            KeyCode::Down => {
                self.state_scroll = self.state_scroll.saturating_add(1);
            }
            KeyCode::Char('j') if !ctrl => {
                self.state_scroll = self.state_scroll.saturating_add(1);
            }
            KeyCode::PageUp => self.state_scroll = self.state_scroll.saturating_sub(10),
            KeyCode::PageDown => self.state_scroll = self.state_scroll.saturating_add(10),
            _ => {}
        }
    }

    fn handle_context_state_key(&mut self, code: KeyCode, ctrl: bool) {
        let close_context_modal = |app: &mut Self| {
            app.modal = ActiveModal::None;
            app.state_tools_skill = None;
            app.state_status_msg = None;
            app.inline_images.clear_modal_preview();
        };

        let total = self.total_context_count();
        let selected_item = self.context_item_at(self.state_context_idx);

        match code {
            KeyCode::Esc => close_context_modal(self),
            KeyCode::Char('q') if !ctrl => close_context_modal(self),
            KeyCode::Char('b') if ctrl => close_context_modal(self),
            KeyCode::Char('t') if ctrl => {
                self.enable_tools = !self.enable_tools;
            }
            KeyCode::Char('n') if ctrl => {
                self.inline_images.clear_modal_preview();
                self.state_tools_skill = None;
                self.state_status_msg = None;
                if self.config.models.is_empty() {
                    self.modal = ActiveModal::None;
                    self.scroll_to_bottom();
                }
                self.handle_global_shortcut(KeyCode::Char('n'));
            }
            KeyCode::Char('p') if ctrl => {
                self.inline_images.clear_modal_preview();
                self.state_tools_skill = None;
                self.state_status_msg = None;
                self.open_memory_modal();
            }
            KeyCode::Char('v') if ctrl => {
                self.state_status_msg = None;
                let _ = self.cmd_tx.send(EngineCommand::PasteClipboard);
            }
            KeyCode::Char('f') if ctrl => {
                self.state_status_msg = None;
                self.inline_images.clear_modal_preview();
                self.file_path_input.clear();
                self.modal = ActiveModal::AddFile;
            }
            KeyCode::Char('x') if ctrl => {
                let max_turns = self.config.app.max_inline_image_turns;
                let has_protected = self.attachments.iter().any(|a| {
                    a.pinned
                        || crate::attachments::is_image_visible_to_model(
                            a.id,
                            &a.name,
                            &self.messages,
                            max_turns,
                        )
                });
                self.state_status_msg = Some(
                    if has_protected {
                        "Cleared removable media (kept pinned/visible images)"
                    } else {
                        "Cleared session media queue"
                    }
                    .into(),
                );
                self.inline_images.clear_modal_preview();
                let _ = self.cmd_tx.send(EngineCommand::ClearImages);
            }
            KeyCode::Up => {
                self.state_context_idx = self.state_context_idx.saturating_sub(1);
                self.state_status_msg = None;
            }
            KeyCode::Char('k') if !ctrl => {
                self.state_context_idx = self.state_context_idx.saturating_sub(1);
                self.state_status_msg = None;
            }
            KeyCode::Down => {
                if total > 0 {
                    self.state_context_idx = (self.state_context_idx + 1).min(total - 1);
                }
                self.state_status_msg = None;
            }
            KeyCode::Char('j') if !ctrl => {
                if total > 0 {
                    self.state_context_idx = (self.state_context_idx + 1).min(total - 1);
                }
                self.state_status_msg = None;
            }
            KeyCode::PageUp => {
                self.state_context_idx = self.state_context_idx.saturating_sub(10);
                self.state_status_msg = None;
            }
            KeyCode::PageDown => {
                if total > 0 {
                    self.state_context_idx = (self.state_context_idx + 10).min(total - 1);
                }
                self.state_status_msg = None;
            }
            KeyCode::Char(' ') if !ctrl => match selected_item {
                Some(ContextItemIdx::File(i)) => {
                    if let Some(f) = self.file_attachments.get(i) {
                        if f.is_dir {
                            self.state_status_msg =
                                Some(format!("{} is a directory (always ref root)", f.handle()));
                        } else if f.is_binary {
                            self.state_status_msg =
                                Some(format!("Cannot inline binary file {}", f.handle()));
                        } else {
                            let id = f.id;
                            let will_inline = !f.inline_pinned;
                            self.state_status_msg = Some(if will_inline {
                                format!("Pinned f#{id} inline (live content in context)")
                            } else {
                                format!("Switched f#{id} back to ref mode")
                            });
                            let _ = self.cmd_tx.send(EngineCommand::ToggleFileInline(id));
                        }
                    }
                }
                Some(ContextItemIdx::Image(i)) => {
                    if let Some(selected) = self.attachments.get(i) {
                        let id = selected.id;
                        let will_queue = !selected.queued_for_prompt;
                        self.state_status_msg = Some(if will_queue {
                            format!("Queued i#{id} for next prompt")
                        } else {
                            format!("Removed i#{id} from prompt queue")
                        });
                        let _ = self.cmd_tx.send(EngineCommand::ToggleImageQueued(id));
                    }
                }
                Some(ContextItemIdx::Video(i)) => {
                    if let Some(vid) = self.video_attachments.get(i) {
                        let id = vid.id;
                        let will_queue = !vid.queued_for_prompt;
                        self.state_status_msg = Some(if will_queue {
                            format!("Queued v#{id} for next prompt")
                        } else {
                            format!("Removed v#{id} from prompt queue")
                        });
                        let _ = self.cmd_tx.send(EngineCommand::ToggleVideoQueued(id));
                    }
                }
                Some(ContextItemIdx::Audio(i)) => {
                    if let Some(aud) = self.audio_attachments.get(i) {
                        let id = aud.id;
                        let will_queue = !aud.queued_for_prompt;
                        self.state_status_msg = Some(if will_queue {
                            format!("Queued a#{id} for next prompt")
                        } else {
                            format!("Removed a#{id} from prompt queue")
                        });
                        let _ = self.cmd_tx.send(EngineCommand::ToggleAudioQueued(id));
                    }
                }
                Some(ContextItemIdx::Page(_)) => {
                    self.state_status_msg = Some("Web pages are always pinned inline".into());
                }
                None => {}
            },
            KeyCode::Char('p') if !ctrl => match selected_item {
                Some(ContextItemIdx::File(i)) => {
                    if let Some(f) = self.file_attachments.get(i) {
                        if f.is_dir {
                            self.state_status_msg =
                                Some(format!("{} is a directory (always ref root)", f.handle()));
                        } else if f.is_binary {
                            self.state_status_msg =
                                Some(format!("Cannot inline binary file {}", f.handle()));
                        } else {
                            let id = f.id;
                            let will_inline = !f.inline_pinned;
                            self.state_status_msg = Some(if will_inline {
                                format!("Pinned f#{id} inline (live content in context)")
                            } else {
                                format!("Switched f#{id} back to ref mode")
                            });
                            let _ = self.cmd_tx.send(EngineCommand::ToggleFileInline(id));
                        }
                    }
                }
                Some(ContextItemIdx::Image(i)) => {
                    if let Some(selected) = self.attachments.get(i) {
                        let id = selected.id;
                        let will_pin = !selected.pinned;
                        self.state_status_msg = Some(if will_pin {
                            format!("Pinned i#{id} (pixels stay visible across turns)")
                        } else {
                            format!("Unpinned i#{id}")
                        });
                        let _ = self.cmd_tx.send(EngineCommand::ToggleImagePinned(id));
                    }
                }
                _ => {}
            },
            KeyCode::Enter => match selected_item {
                Some(ContextItemIdx::Page(i)) => {
                    if let Some(page) = self.pinned_pages.get(i) {
                        let target = super::LinkTarget::Url(page.url.clone());
                        let id = page.id.clone();
                        match super::open::open_link(&target) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Opened pinned page [{id}]"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Open failed: {e}"));
                            }
                        }
                    }
                }
                other => {
                    let handle = match other {
                        Some(ContextItemIdx::File(i)) => {
                            self.file_attachments.get(i).map(|f| f.handle())
                        }
                        Some(ContextItemIdx::Image(i)) => {
                            self.attachments.get(i).map(|a| format!("i#{}", a.id))
                        }
                        Some(ContextItemIdx::Video(i)) => {
                            self.video_attachments.get(i).map(|v| format!("v#{}", v.id))
                        }
                        Some(ContextItemIdx::Audio(i)) => {
                            self.audio_attachments.get(i).map(|a| format!("a#{}", a.id))
                        }
                        Some(ContextItemIdx::Page(_)) | None => None,
                    };
                    if let Some(handle) = handle {
                        let cursor = self.text_area.cursor();
                        let (row, col) = (cursor.0, cursor.1);
                        let needs_space = self
                            .text_area
                            .lines()
                            .get(row)
                            .and_then(|l| l.chars().take(col).last())
                            .is_some_and(|ch| !ch.is_whitespace());
                        let token = if needs_space {
                            format!(" {handle} ")
                        } else {
                            format!("{handle} ")
                        };
                        self.text_area.insert_str(&token);
                        self.state_status_msg = None;
                        self.inline_images.clear_modal_preview();
                        self.modal = ActiveModal::Prompt;
                        self.prompt_completion.dismissed = false;
                        self.refresh_prompt_completion();
                    }
                }
            },
            KeyCode::Char('y' | 'c') if !ctrl => match selected_item {
                Some(ContextItemIdx::Page(i)) => {
                    if let Some(page) = self.pinned_pages.get(i) {
                        let id = page.id.clone();
                        match copy_text_to_clipboard(&page.url) {
                            Ok(()) => {
                                self.state_status_msg =
                                    Some(format!("Copied page [{id}] URL to clipboard"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Copy failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::File(i)) => {
                    if let Some(f) = self.file_attachments.get(i) {
                        let handle = f.handle();
                        match copy_text_to_clipboard(&f.path.to_string_lossy()) {
                            Ok(()) => {
                                self.state_status_msg =
                                    Some(format!("Copied {handle} path to clipboard"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Copy failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::Image(i)) => {
                    if let Some(selected) = self.attachments.get(i) {
                        let id = selected.id;
                        match copy_image_to_clipboard(&selected.path) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Copied i#{id} to clipboard"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Copy failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::Video(i)) => {
                    if let Some(vid) = self.video_attachments.get(i) {
                        let id = vid.id;
                        let preview_path = self.inline_images.copyable_image_path(
                            &vid.path,
                            super::markdown::InlineMediaKind::Video,
                        );
                        match preview_path {
                            Some(p) => match copy_image_to_clipboard(&p) {
                                Ok(()) => {
                                    self.state_status_msg =
                                        Some(format!("Copied v#{id} preview to clipboard"));
                                }
                                Err(e) => {
                                    self.state_status_msg = Some(format!("Copy failed: {e}"));
                                }
                            },
                            None => match copy_text_to_clipboard(&vid.path.to_string_lossy()) {
                                Ok(()) => {
                                    self.state_status_msg =
                                        Some(format!("Copied v#{id} path to clipboard"));
                                }
                                Err(e) => {
                                    self.state_status_msg = Some(format!("Copy failed: {e}"));
                                }
                            },
                        }
                    }
                }
                Some(ContextItemIdx::Audio(i)) => {
                    if let Some(aud) = self.audio_attachments.get(i) {
                        let id = aud.id;
                        match copy_text_to_clipboard(&aud.path.to_string_lossy()) {
                            Ok(()) => {
                                self.state_status_msg =
                                    Some(format!("Copied a#{id} path to clipboard"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Copy failed: {e}"));
                            }
                        }
                    }
                }
                None => {}
            },
            KeyCode::Char('o') if !ctrl => match selected_item {
                Some(ContextItemIdx::Page(i)) => {
                    if let Some(page) = self.pinned_pages.get(i) {
                        let target = super::LinkTarget::Url(page.url.clone());
                        let id = page.id.clone();
                        match super::open::open_link(&target) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Opened pinned page [{id}]"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Open failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::File(i)) => {
                    if let Some(f) = self.file_attachments.get(i) {
                        let handle = f.handle();
                        let target =
                            super::LinkTarget::LocalFile(f.path.to_string_lossy().into_owned());
                        match super::open::open_link(&target) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Opened {handle}"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Open failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::Image(i)) => {
                    if let Some(selected) = self.attachments.get(i) {
                        let id = selected.id;
                        match super::open::open_image_file(&selected.path) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Opened i#{id} in viewer"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Open failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::Video(i)) => {
                    if let Some(vid) = self.video_attachments.get(i) {
                        let id = vid.id;
                        let target =
                            super::LinkTarget::LocalFile(vid.path.to_string_lossy().into_owned());
                        match super::open::open_link(&target) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Opened v#{id} in viewer"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Open failed: {e}"));
                            }
                        }
                    }
                }
                Some(ContextItemIdx::Audio(i)) => {
                    if let Some(aud) = self.audio_attachments.get(i) {
                        let id = aud.id;
                        let target =
                            super::LinkTarget::LocalFile(aud.path.to_string_lossy().into_owned());
                        match super::open::open_link(&target) {
                            Ok(()) => {
                                self.state_status_msg = Some(format!("Opened a#{id} in viewer"));
                            }
                            Err(e) => {
                                self.state_status_msg = Some(format!("Open failed: {e}"));
                            }
                        }
                    }
                }
                None => {}
            },
            KeyCode::Char('s') if !ctrl => match selected_item {
                Some(ContextItemIdx::Image(i)) => {
                    if let Some(selected) = self.attachments.get(i) {
                        let id = selected.id;
                        self.state_status_msg = Some(format!("Saving i#{id}..."));
                        let _ = self.cmd_tx.send(EngineCommand::SaveMedia {
                            target: crate::engine::SaveMediaTarget::ImageHandle(id),
                            custom_name: None,
                            from_modal: true,
                        });
                    }
                }
                Some(ContextItemIdx::Video(i)) => {
                    if let Some(vid) = self.video_attachments.get(i) {
                        let id = vid.id;
                        self.state_status_msg = Some(format!("Saving v#{id}..."));
                        let _ = self.cmd_tx.send(EngineCommand::SaveMedia {
                            target: crate::engine::SaveMediaTarget::VideoHandle(id),
                            custom_name: None,
                            from_modal: true,
                        });
                    }
                }
                Some(ContextItemIdx::Audio(i)) => {
                    if let Some(aud) = self.audio_attachments.get(i) {
                        let id = aud.id;
                        self.state_status_msg = Some(format!("Saving a#{id}..."));
                        let _ = self.cmd_tx.send(EngineCommand::SaveMedia {
                            target: crate::engine::SaveMediaTarget::AudioHandle(id),
                            custom_name: None,
                            from_modal: true,
                        });
                    }
                }
                _ => {}
            },
            KeyCode::Char('d') if !ctrl => self.remove_selected_context_item(),
            KeyCode::Delete | KeyCode::Backspace => self.remove_selected_context_item(),
            _ => {}
        }
    }

    fn remove_selected_context_item(&mut self) {
        match self.context_item_at(self.state_context_idx) {
            Some(ContextItemIdx::Page(i)) => {
                if let Some(page) = self.pinned_pages.get(i) {
                    let id = page.id.clone();
                    self.state_status_msg = Some(format!("Unpinned [{id}]"));
                    let _ = self.cmd_tx.send(EngineCommand::UnpinPage(Some(id)));
                }
            }
            Some(ContextItemIdx::File(i)) => {
                if let Some(f) = self.file_attachments.get(i) {
                    let handle = f.handle();
                    let id = f.id;
                    let is_dir = f.is_dir;
                    self.state_status_msg = Some(format!("Removed {handle}"));
                    let _ = self.cmd_tx.send(EngineCommand::RemoveFile { id, is_dir });
                }
            }
            Some(ContextItemIdx::Image(i)) => {
                if let Some(selected) = self.attachments.get(i) {
                    let id = selected.id;
                    if crate::attachments::is_image_visible_to_model(
                        id,
                        &selected.name,
                        &self.messages,
                        self.config.app.max_inline_image_turns,
                    ) {
                        self.state_status_msg =
                            Some(format!("Cannot remove i#{id} while visible to the model"));
                        return;
                    }
                    self.state_status_msg = Some(format!("Removed i#{id}"));
                    let _ = self.cmd_tx.send(EngineCommand::RemoveImage(id));
                }
            }
            Some(ContextItemIdx::Video(i)) => {
                if let Some(vid) = self.video_attachments.get(i) {
                    let id = vid.id;
                    self.state_status_msg = Some(format!("Removed v#{id}"));
                    let _ = self.cmd_tx.send(EngineCommand::RemoveVideo(id));
                }
            }
            Some(ContextItemIdx::Audio(i)) => {
                if let Some(aud) = self.audio_attachments.get(i) {
                    let id = aud.id;
                    self.state_status_msg = Some(format!("Removed a#{id}"));
                    let _ = self.cmd_tx.send(EngineCommand::RemoveAudio(id));
                }
            }
            None => {}
        }
    }

    /// Handles mode-independent global shortcuts (open other modals / toggle state).
    /// Returns `true` if the key was consumed.
    fn handle_global_shortcut(&mut self, code: KeyCode) -> bool {
        match code {
            KeyCode::Char('v') => {
                let _ = self.cmd_tx.send(EngineCommand::PasteClipboard);
                true
            }
            KeyCode::Char('f') => {
                self.file_path_input.clear();
                self.modal = ActiveModal::AddFile;
                true
            }
            KeyCode::Char('x') => {
                let _ = self.cmd_tx.send(EngineCommand::ClearImages);
                true
            }
            KeyCode::Char('s') => {
                self.sessions_modal_just_opened = true;
                let _ = self.cmd_tx.send(EngineCommand::RefreshSessions);
                self.modal = ActiveModal::Sessions;
                true
            }
            KeyCode::Char('n') => {
                if self.config.models.is_empty() {
                    self.push_error_message(
                        "No model presets configured in config.toml (`[[models]]`).".into(),
                    );
                } else {
                    if let Some(idx) = self.config.models.iter().position(|m| m.name == self.model)
                    {
                        self.model_idx = idx;
                    }
                    self.modal = ActiveModal::ModelSelect;
                }
                true
            }
            KeyCode::Char('r') => {
                let _ = self.cmd_tx.send(EngineCommand::ResetChat);
                true
            }
            KeyCode::Char('t') => {
                self.enable_tools = !self.enable_tools;
                true
            }
            KeyCode::Char('b') => {
                self.state_panel = StatePanel::Config;
                self.state_tools_skill = None;
                self.state_scroll = 0;
                self.modal = ActiveModal::State;
                true
            }
            KeyCode::Char('p') => {
                self.open_memory_modal();
                true
            }
            KeyCode::Char('l') => {
                self.toggle_logs_modal();
                true
            }
            KeyCode::Char('g') => {
                self.toggle_voice_hotkey();
                true
            }
            _ => false,
        }
    }

    /// Reading mode (no modal open): scroll the conversation and open the prompt.
    fn handle_reading_mode_key(&mut self, key: KeyEvent, ctrl: bool) -> bool {
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let page_step = self.chat_view_height().saturating_sub(2).max(3) as isize;

        // Global shortcuts (open other modals / toggle state) work in reading mode too.
        if ctrl && self.handle_global_shortcut(key.code) {
            return false;
        }

        match key.code {
            // Escape asks for confirmation before cancelling an in-flight
            // stream/tool/queue. When idle it is a no-op — Tab is the key that
            // opens the prompt overlay.
            KeyCode::Esc
                if self.is_streaming
                    || self.active_tool_status.is_some()
                    || !self.queued_messages.is_empty() =>
            {
                self.modal = ActiveModal::ConfirmCancel;
            }
            // Tab opens the prompt overlay (works even mid-stream to allow interjections).
            KeyCode::Tab if !ctrl && !shift && !alt => {
                self.modal = ActiveModal::Prompt;
                self.refresh_skills_for_prompt();
                self.prompt_completion.dismissed = false;
                self.refresh_prompt_completion();
                if self.prompt_history_idx.is_none() {
                    let _ = self.cmd_tx.send(EngineCommand::RefreshPromptHistory);
                }
            }
            KeyCode::PageUp => self.scroll_chat(-page_step),
            KeyCode::PageDown => self.scroll_chat(page_step),
            KeyCode::Up if alt => self.scroll_chat(-3),
            KeyCode::Down if alt => self.scroll_chat(3),
            KeyCode::Up if shift && !alt && !ctrl => self.scroll_chat(isize::MIN),
            KeyCode::Down if shift && !alt && !ctrl => self.scroll_to_bottom(),
            _ => {}
        }
        false
    }

    /// Prompt modal (composing): text input, history, completion, and submit.
    fn handle_prompt_modal_key(&mut self, key: KeyEvent, ctrl: bool, shift: bool) -> bool {
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        // Layered Escape: dismiss the completion popover first; a second Esc
        // closes the prompt overlay.
        if key.code == KeyCode::Esc {
            if self.is_completion_popup_open() {
                self.prompt_completion.dismissed = true;
            } else {
                self.modal = ActiveModal::None;
            }
            return false;
        }

        // Global shortcuts still work while composing (e.g. ^S for sessions).
        if ctrl && self.handle_global_shortcut(key.code) {
            return false;
        }

        match key.code {
            KeyCode::BackTab => {
                if self.is_completion_popup_open() {
                    let count = self.prompt_completion.snapshot.candidates.len();
                    if count > 0 {
                        self.prompt_completion.selected = if self.prompt_completion.selected == 0 {
                            count - 1
                        } else {
                            self.prompt_completion.selected - 1
                        };
                        self.prompt_completion.user_navigated = true;
                    }
                }
            }
            KeyCode::Tab if !ctrl && !shift && !alt => {
                if self.is_completion_popup_open() {
                    let sel = self.prompt_completion.selected;
                    self.accept_completion_candidate(sel, true);
                } else {
                    self.prompt_completion.dismissed = false;
                    self.refresh_prompt_completion();
                    let count = self.prompt_completion.snapshot.candidates.len();
                    if count == 1 {
                        self.accept_completion_candidate(0, true);
                    } else if count == 0 {
                        self.prompt_history_idx = None;
                        self.text_area.input(key);
                        self.refresh_prompt_completion();
                    }
                }
            }
            KeyCode::Enter if shift => {
                self.prompt_history_idx = None;
                self.text_area.insert_newline();
                self.prompt_completion.dismissed = false;
                self.refresh_prompt_completion();
            }
            KeyCode::Enter => {
                if self.is_completion_popup_open() {
                    let sel = self.prompt_completion.selected;
                    if let Some(cand) = self.prompt_completion.snapshot.candidates.get(sel).cloned()
                    {
                        let row = self.prompt_completion.snapshot.replace_row;
                        let start_col = self.prompt_completion.snapshot.replace_start_col;
                        let end_col = self.prompt_completion.snapshot.replace_end_col;
                        let cur_token = self
                            .text_area
                            .lines()
                            .get(row)
                            .map(|l| {
                                let sb = super::completion::char_to_byte_idx(l, start_col);
                                let eb = super::completion::char_to_byte_idx(l, end_col);
                                &l[sb..eb]
                            })
                            .unwrap_or("");

                        let already_exact = cur_token.eq_ignore_ascii_case(&cand.insert_text);
                        // An empty token means the current stage is already fully typed
                        // (e.g. Tab accepted `:todo list ` and the chained arg popup is
                        // open). Enter should submit instead of pulling in the highlighted
                        // next-arg candidate, unless the user explicitly navigated to one.
                        let nothing_to_complete =
                            cur_token.trim().is_empty() && !self.prompt_completion.user_navigated;
                        if !already_exact && !nothing_to_complete {
                            if cand.submit_on_enter {
                                self.accept_completion_candidate(sel, false);
                                // Fall through to submit immediately below.
                            } else {
                                self.accept_completion_candidate(sel, true);
                                return false;
                            }
                        }
                    }
                }

                let should_exit = self.submit_prompt();
                // Return to reading mode unless a slash command opened another modal.
                if !should_exit && self.modal == ActiveModal::Prompt {
                    self.modal = ActiveModal::None;
                }
                return should_exit;
            }
            KeyCode::Up if !ctrl && !shift => {
                if self.is_completion_popup_open() {
                    let count = self.prompt_completion.snapshot.candidates.len();
                    if count > 0 {
                        self.prompt_completion.selected = if self.prompt_completion.selected == 0 {
                            count - 1
                        } else {
                            self.prompt_completion.selected - 1
                        };
                        self.prompt_completion.user_navigated = true;
                    }
                } else if self.is_prompt_empty() {
                    if let Some(idx) = self.prompt_history.len().checked_sub(1) {
                        self.prompt_history_idx = Some(idx);
                        self.text_area = super::create_text_area_with(&self.prompt_history[idx]);
                        self.prompt_completion.dismissed = true;
                        self.refresh_prompt_completion();
                    }
                } else if let Some(idx) = self.prompt_history_idx {
                    let prev_idx = idx.saturating_sub(1);
                    self.prompt_history_idx = Some(prev_idx);
                    self.text_area = super::create_text_area_with(&self.prompt_history[prev_idx]);
                    self.prompt_completion.dismissed = true;
                    self.refresh_prompt_completion();
                } else {
                    self.text_area.input(key);
                    self.refresh_prompt_completion();
                }
            }
            KeyCode::Down if !ctrl && !shift => {
                if self.is_completion_popup_open() {
                    let count = self.prompt_completion.snapshot.candidates.len();
                    if count > 0 {
                        self.prompt_completion.selected =
                            (self.prompt_completion.selected + 1) % count;
                        self.prompt_completion.user_navigated = true;
                    }
                } else if !self.is_prompt_empty()
                    && let Some(idx) = self.prompt_history_idx
                {
                    if idx + 1 < self.prompt_history.len() {
                        let next_idx = idx + 1;
                        self.prompt_history_idx = Some(next_idx);
                        self.text_area =
                            super::create_text_area_with(&self.prompt_history[next_idx]);
                        self.prompt_completion.dismissed = true;
                        self.refresh_prompt_completion();
                    } else {
                        self.prompt_history_idx = None;
                        self.text_area = super::create_text_area();
                        self.reset_prompt_completion();
                    }
                } else {
                    self.text_area.input(key);
                    self.refresh_prompt_completion();
                }
            }
            KeyCode::Right if !ctrl && !shift && !alt => {
                if let Some(ghost) = self.active_history_ghost() {
                    self.prompt_history_idx = None;
                    self.text_area.insert_str(&ghost);
                    self.prompt_completion.dismissed = true;
                    self.refresh_prompt_completion();
                } else {
                    self.prompt_history_idx = None;
                    self.text_area.input(key);
                    self.refresh_prompt_completion();
                }
            }
            KeyCode::Right if alt && !ctrl && !shift => {
                if let Some(ghost) = self.active_history_ghost() {
                    let word = super::completion::next_ghost_word(&ghost).to_string();
                    self.prompt_history_idx = None;
                    self.text_area.insert_str(&word);
                    self.prompt_completion.dismissed = true;
                    self.refresh_prompt_completion();
                } else {
                    self.prompt_history_idx = None;
                    self.text_area.input(key);
                    self.refresh_prompt_completion();
                }
            }
            KeyCode::Char('f') if alt && !ctrl => {
                if let Some(ghost) = self.active_history_ghost() {
                    let word = super::completion::next_ghost_word(&ghost).to_string();
                    self.prompt_history_idx = None;
                    self.text_area.insert_str(&word);
                    self.prompt_completion.dismissed = true;
                    self.refresh_prompt_completion();
                } else {
                    self.prompt_history_idx = None;
                    self.text_area.input(key);
                    self.refresh_prompt_completion();
                }
            }
            KeyCode::Char('c') if ctrl => {
                self.text_area = super::create_text_area();
                self.reset_prompt_completion();
            }
            _ => {
                self.prompt_history_idx = None;
                self.text_area.input(key);
                self.prompt_completion.dismissed = false;
                self.refresh_prompt_completion();
            }
        }
        false
    }
}
