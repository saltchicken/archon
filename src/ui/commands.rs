use super::{ActiveModal, TuiApp, create_text_area, create_text_area_with};
use crate::{
    config::{Memory, MemoryScope, clean_memory_item, load_scoped_memory},
    engine::{EngineCommand, PlanSource, SessionToolsAction},
    session::ChatMessage,
    skills,
    tools::browser::CaptureMode,
    voice::{VoiceEvent, VoiceSession, VoiceState, format_voice_status},
};
use ratatui_textarea::CursorMove;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum SlashCommand {
    AutoApproveAll,
    Compact,
    Exit,
    Fork,
    Memory,
    Pin,
    Pins,
    Plan,
    Rename,
    Reset,
    Run,
    Tools,
    Unpin,
    Voice,
    Workspace,
}

impl SlashCommand {
    pub const ALL: &[(&str, Self)] = &[
        ("auto_approve_all", Self::AutoApproveAll),
        ("cd", Self::Workspace),
        ("compact", Self::Compact),
        ("exit", Self::Exit),
        ("fork", Self::Fork),
        ("memory", Self::Memory),
        ("pin", Self::Pin),
        ("pins", Self::Pins),
        ("plan", Self::Plan),
        ("rename", Self::Rename),
        ("reset", Self::Reset),
        ("run", Self::Run),
        ("tools", Self::Tools),
        ("unpin", Self::Unpin),
        ("voice", Self::Voice),
        ("workspace", Self::Workspace),
    ];

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|(cmd, _)| cmd.eq_ignore_ascii_case(name))
            .map(|(_, variant)| *variant)
    }

    pub fn matching_triggers(prefix: &str) -> Vec<String> {
        let lower = prefix.to_ascii_lowercase();
        Self::ALL
            .iter()
            .filter(|(cmd, _)| cmd.starts_with(&lower))
            .map(|(cmd, _)| format!("/{cmd}"))
            .collect()
    }
}

impl TuiApp {
    pub(super) fn is_prompt_empty(&self) -> bool {
        self.text_area.lines().iter().all(String::is_empty)
    }

    fn record_prompt_and_clear(&mut self, raw_prompt: &str) {
        self.prompt_history_idx = None;
        if !raw_prompt.is_empty()
            && self
                .prompt_history
                .last()
                .is_none_or(|last| last != raw_prompt)
        {
            self.prompt_history.push(raw_prompt.to_string());
        }
        self.text_area = create_text_area();
    }

    fn dispatch_shell_command(
        &mut self,
        raw_prompt: &str,
        command: &str,
        include_in_context: bool,
    ) {
        if command.is_empty() {
            return;
        }
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();
        let _ = self.cmd_tx.send(EngineCommand::RunShellCommand {
            command: command.to_string(),
            include_in_context,
        });
    }

    fn dispatch_manual_tool(
        &mut self,
        raw_prompt: &str,
        tool_input: &str,
        include_in_context: bool,
    ) {
        if tool_input.is_empty() {
            return;
        }
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();
        let _ = self.cmd_tx.send(EngineCommand::RunManualTool {
            raw_input: tool_input.to_string(),
            include_in_context,
        });
    }

    pub(super) fn try_tab_complete_prompt(&mut self) -> bool {
        if self.text_area.lines().len() != 1 {
            return false;
        }
        let line = self.text_area.lines()[0].trim_start();
        if line.is_empty() {
            return false;
        }

        if let Some((cmd_token, arg_rest)) = line.split_once(char::is_whitespace) {
            if let Some(cmd_name) = cmd_token.strip_prefix('/')
                && SlashCommand::from_name(cmd_name) == Some(SlashCommand::Workspace)
            {
                let arg_prefix = arg_rest.trim_start();
                if !arg_prefix.contains(char::is_whitespace)
                    && let Ok(workspaces) = crate::config::list_configured_workspaces()
                {
                    let lower = arg_prefix.to_ascii_lowercase();
                    if let Some(ws_name) = workspaces
                        .iter()
                        .filter_map(|w| w.name.as_deref())
                        .find(|name| name.to_ascii_lowercase().starts_with(&lower))
                    {
                        let new_text = format!("{cmd_token} {ws_name}");
                        self.prompt_history_idx = None;
                        self.text_area = create_text_area_with(&new_text);
                        return true;
                    }
                }
            }
            return false;
        }

        let completed = if let Some(cmd_prefix) = line.strip_prefix('/') {
            SlashCommand::matching_triggers(cmd_prefix)
                .into_iter()
                .next()
                .map(|m| format!("{m} "))
        } else if let Some(rest) = line.strip_prefix('@') {
            self.config
                .skills
                .iter()
                .find(|s| {
                    !s.is_abstract
                        && ((!s.command.is_empty() && s.command.starts_with(rest))
                            || s.name.starts_with(rest))
                })
                .map(|s| format!("@{} ", s.trigger()))
        } else if !line.starts_with("###")
            && let Some((prefix_mark, rest)) = line
                .strip_prefix("##")
                .map(|r| ("##", r))
                .or_else(|| line.strip_prefix('#').map(|r| ("#", r)))
        {
            crate::tools::matching_tool_triggers(prefix_mark, rest)
                .into_iter()
                .next()
                .map(|m| format!("{m} "))
        } else {
            None
        };

        if let Some(new_text) = completed {
            self.prompt_history_idx = None;
            self.text_area = create_text_area_with(&new_text);
            true
        } else {
            false
        }
    }

    fn handle_memory_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        if args.is_empty() {
            self.open_memory_modal();
            return;
        }
        let lower_args = args.to_ascii_lowercase();
        if matches!(lower_args.as_str(), "global") {
            self.memory_scope = MemoryScope::Global;
            self.open_memory_modal();
            return;
        }
        if matches!(lower_args.as_str(), "workspace" | "ws") {
            self.memory_scope = MemoryScope::Workspace;
            self.open_memory_modal();
            return;
        }

        let (scope, sub_args) = if let Some(rest_args) = args
            .strip_prefix("workspace ")
            .or_else(|| args.strip_prefix("ws "))
        {
            (MemoryScope::Workspace, rest_args.trim())
        } else if let Some(rest_args) = args.strip_prefix("global ") {
            (MemoryScope::Global, rest_args.trim())
        } else {
            (MemoryScope::Global, args)
        };

        let ws_key = self.config.workspace_key();
        let mut mem = load_scoped_memory(scope, &self.config.app.history_dir, &ws_key)
            .unwrap_or_else(|_| self.config.scoped_memory(scope).clone());
        match sub_args.to_ascii_lowercase().as_str() {
            "clear" => {
                mem.items.clear();
            }
            "on" | "enable" => {
                mem.enabled = true;
            }
            "off" | "disable" => {
                mem.enabled = false;
            }
            _ => {
                let fact = clean_memory_item(sub_args.strip_prefix("add ").unwrap_or(sub_args));
                if !fact.is_empty() {
                    let mut items = mem.items;
                    items.push(fact.to_string());
                    mem = Memory::new(items, true);
                }
            }
        }
        self.config.set_scoped_memory(scope, mem.clone());
        let _ = self
            .cmd_tx
            .send(EngineCommand::SetMemory { scope, memory: mem });
    }

    fn handle_tools_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        let trimmed = args.trim();
        let action = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
            SessionToolsAction::List
        } else if trimmed.eq_ignore_ascii_case("reset") {
            SessionToolsAction::Reset
        } else {
            let mut add = Vec::new();
            let mut remove = Vec::new();
            let mut valid = true;

            for raw_tok in trimmed.split_whitespace() {
                if let Some(rest) = raw_tok.strip_prefix('+') {
                    let items: Vec<&str> = rest
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    if items.is_empty() {
                        valid = false;
                        break;
                    }
                    add.extend(items.into_iter().map(String::from));
                } else if let Some(rest) = raw_tok.strip_prefix('-') {
                    let items: Vec<&str> = rest
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    if items.is_empty() {
                        valid = false;
                        break;
                    }
                    remove.extend(items.into_iter().map(String::from));
                } else {
                    valid = false;
                    break;
                }
            }

            if !valid || (add.is_empty() && remove.is_empty()) {
                self.push_error_message(
                    "Usage: /tools [list | +<name|@group> | -<name|@group> | reset]".into(),
                );
                return;
            }
            SessionToolsAction::Update { add, remove }
        };

        let _ = self.cmd_tx.send(EngineCommand::ManageSessionTools(action));
    }

    fn handle_auto_approve_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        let trimmed = args.trim();
        let new_val = if trimmed.is_empty() {
            // No argument: toggle the current value (mirrors the old ^A hotkey).
            !self.config.app.auto_approve_all
        } else {
            match trimmed.to_ascii_lowercase().as_str() {
                "on" | "enable" | "enabled" | "true" | "yes" => true,
                "off" | "disable" | "disabled" | "false" | "no" => false,
                _ => {
                    self.push_error_message(
                        "Usage: /auto_approve_all [on|off]  (no argument toggles)".into(),
                    );
                    return;
                }
            }
        };

        self.config.app.auto_approve_all = new_val;
        let _ = self.cmd_tx.send(EngineCommand::SetAutoApproveAll(new_val));
        let state = if new_val { "ON" } else { "OFF" };
        self.push_local_message("/auto_approve_all", format!("Auto-approve-all: {state}"));
    }

    fn handle_pin_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        match parse_pin_slash_args(args) {
            Ok(PinSlashAction::ToggleSession) => {
                let _ = self.cmd_tx.send(EngineCommand::TogglePinSession(None));
            }
            Ok(PinSlashAction::PinPage {
                url,
                tab_id,
                mode,
                selector,
            }) => {
                let _ = self.cmd_tx.send(EngineCommand::PinPage {
                    url,
                    tab_id,
                    mode,
                    selector,
                });
            }
            Err(err) => {
                self.push_error_message(err);
            }
        }
    }

    fn handle_unpin_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();
        let trimmed = args.trim();
        let target = (!trimmed.is_empty()).then(|| trimmed.to_string());
        let _ = self.cmd_tx.send(EngineCommand::UnpinPage(target));
    }

    fn handle_workspace_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        let target = args.trim();
        if target.is_empty() {
            let report = format_workspace_list_report(
                &self.config,
                &crate::config::workspaces_config_path(),
            );
            self.push_local_message("/workspace", report);
            return;
        }

        let _ = self
            .cmd_tx
            .send(EngineCommand::SwitchWorkspace(target.to_string()));
    }

    fn handle_plan_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        match parse_plan_slash_args(args) {
            Ok((source, replace)) => {
                let _ = self
                    .cmd_tx
                    .send(EngineCommand::ImportPlan { source, replace });
            }
            Err(err) => {
                self.push_error_message(err);
            }
        }
    }

    fn handle_slash_command(&mut self, raw_prompt: &str, rest: &str) -> bool {
        let (cmd_token, args) = match rest.find(char::is_whitespace) {
            Some(idx) => (&rest[..idx], rest[idx..].trim()),
            None => (rest, ""),
        };
        match SlashCommand::from_name(cmd_token) {
            Some(SlashCommand::Workspace) => {
                self.handle_workspace_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Plan) => {
                self.handle_plan_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Tools) => {
                self.handle_tools_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::AutoApproveAll) => {
                self.handle_auto_approve_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Run) => {
                let (include_in_context, cmd_args) = if let Some(rest_args) = args
                    .strip_prefix("-c ")
                    .or_else(|| args.strip_prefix("--context "))
                {
                    (true, rest_args.trim())
                } else {
                    (false, args)
                };
                self.dispatch_shell_command(raw_prompt, cmd_args, include_in_context);
                false
            }
            Some(SlashCommand::Memory) => {
                self.handle_memory_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Compact) => {
                self.record_prompt_and_clear(raw_prompt);
                self.scroll_to_bottom();
                // `/compact @name [focus]` uses a compaction-guide skill; `/compact [focus]`
                // falls back to the `[app] compact_skill` default (if configured).
                let (skill, instructions) = match skills::parse_at_command(args) {
                    Some((tok, rest)) => (
                        Some(tok.to_string()),
                        (!rest.is_empty()).then(|| rest.to_string()),
                    ),
                    None => (None, (!args.is_empty()).then(|| args.to_string())),
                };
                let _ = self.cmd_tx.send(EngineCommand::CompactChat {
                    skill,
                    instructions,
                });
                false
            }
            Some(SlashCommand::Rename) => {
                self.record_prompt_and_clear(raw_prompt);
                if args.is_empty() {
                    self.push_error_message("Usage: /rename <new_title>".into());
                } else {
                    let _ = self
                        .cmd_tx
                        .send(EngineCommand::RenameSession(args.to_string()));
                }
                false
            }
            Some(SlashCommand::Pin) => {
                self.handle_pin_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Unpin) => {
                self.handle_unpin_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Voice) => {
                self.handle_voice_slash_command(raw_prompt, args);
                false
            }
            Some(_) if !args.is_empty() => false,
            Some(SlashCommand::Exit) => true,
            Some(SlashCommand::Fork) => {
                self.record_prompt_and_clear(raw_prompt);
                if let Some(last_assistant_idx) =
                    self.messages.iter().rposition(ChatMessage::is_forkable)
                {
                    self.fork_from_message(last_assistant_idx);
                } else {
                    self.push_error_message("No assistant response available to fork from.".into());
                }
                false
            }
            Some(SlashCommand::Pins) => {
                self.record_prompt_and_clear(raw_prompt);
                self.scroll_to_bottom();
                let _ = self.cmd_tx.send(EngineCommand::ListPinnedPages);
                false
            }
            Some(SlashCommand::Reset) => {
                self.record_prompt_and_clear(raw_prompt);
                self.scroll_to_bottom();
                let _ = self.cmd_tx.send(EngineCommand::ResetChat);
                false
            }
            None => false,
        }
    }

    pub(super) fn submit_prompt(&mut self) -> bool {
        let raw_prompt = self.text_area.lines().join("\n").trim().to_string();
        if raw_prompt.is_empty() {
            return false;
        }

        if let Some((include_in_context, tool_input)) =
            crate::tools::parse_hash_tool_prefix(&raw_prompt)
        {
            self.dispatch_manual_tool(&raw_prompt, tool_input, include_in_context);
            return false;
        }

        if let Some(rest) = raw_prompt.strip_prefix('!') {
            let (include_in_context, shell_cmd) = match rest.strip_prefix('!') {
                Some(ctx_cmd) => (true, ctx_cmd.trim()),
                None => (false, rest.trim()),
            };
            self.dispatch_shell_command(&raw_prompt, shell_cmd, include_in_context);
            return false;
        }

        if let Some(rest) = raw_prompt.strip_prefix('/') {
            return self.handle_slash_command(&raw_prompt, rest);
        }

        let mut turn = self.current_turn_config();
        let prompt = if let Some((cmd_token, args_str)) = skills::parse_at_command(&raw_prompt) {
            self.config.skills = skills::discover_skills_with_groups(
                &self.config.app.skills_dir,
                &self.config.tool_groups,
            );
            match skills::apply_at_skill_to_turn(&raw_prompt, &mut turn, &self.config) {
                Ok(p) => p,
                Err(_) => {
                    turn.skill.name = Some(cmd_token.to_string());
                    turn.skill.args = (!args_str.is_empty()).then(|| args_str.to_string());
                    let _ = self.cmd_tx.send(EngineCommand::SendPrompt {
                        prompt: raw_prompt,
                        turn,
                    });
                    return false;
                }
            }
        } else {
            raw_prompt.clone()
        };

        self.active_turn_skill = turn.skill.name.clone();
        self.record_prompt_and_clear(&raw_prompt);
        self.scroll_to_bottom();
        let _ = self.cmd_tx.send(EngineCommand::SendPrompt { prompt, turn });
        false
    }

    /// Handles `/voice [on|start|off|stop|status]`.
    fn handle_voice_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        match args.trim().to_ascii_lowercase().as_str() {
            "" | "toggle" => self.toggle_voice(),
            "on" | "start" => self.start_voice(),
            "off" | "stop" => self.stop_voice(),
            "status" => {
                let report = format_voice_status(&self.config.voice, self.voice_state);
                self.push_local_message("/voice", report);
            }
            _ => {
                self.push_error_message("Usage: /voice [on|off|status]".into());
            }
        }
    }

    /// Starts the managed `archon-voice` dictation sidecar.
    pub(super) fn start_voice(&mut self) {
        if self
            .voice_session
            .as_ref()
            .is_some_and(|s| !s.is_stopping())
        {
            return;
        }
        // Drop any prior stopping session cleanly before starting a fresh one.
        self.voice_session = None;
        self.voice_rx = None;
        self.voice_auto_stop_at = None;
        match VoiceSession::start(&self.config.voice) {
            Ok((session, rx)) => {
                self.voice_session = Some(session);
                self.voice_rx = Some(rx);
                self.voice_state = VoiceState::Loading;
                if self.modal == ActiveModal::None {
                    self.modal = ActiveModal::Prompt;
                }
            }
            Err(err) => {
                self.voice_state = VoiceState::Off;
                self.push_error_message(format!("Voice dictation unavailable: {err}"));
            }
        }
    }

    /// Requests a graceful stop of the active voice sidecar (releases the mic
    /// immediately and flushes any in-progress utterance). Calling again while
    /// already stopping force-aborts immediately.
    pub(super) fn stop_voice(&mut self) {
        self.voice_auto_stop_at = None;
        if let Some(session) = self.voice_session.as_mut() {
            if session.is_stopping() {
                self.voice_session = None;
                self.voice_rx = None;
                self.voice_state = VoiceState::Off;
            } else {
                session.request_stop();
                self.voice_state = VoiceState::Stopping;
            }
        } else {
            self.voice_state = VoiceState::Off;
        }
    }

    /// Toggles voice dictation on or off (bound to `^D` and `/voice`).
    pub(super) fn toggle_voice(&mut self) {
        if self.voice_state.is_active() {
            self.stop_voice();
        } else {
            self.start_voice();
        }
    }

    /// Processes a structured event from the managed `archon-voice` sidecar.
    pub(super) fn handle_voice_event(&mut self, ev: VoiceEvent) {
        let is_stopping = self
            .voice_session
            .as_ref()
            .is_some_and(VoiceSession::is_stopping);
        match ev {
            VoiceEvent::Loading { .. } => {
                if !is_stopping {
                    self.voice_state = VoiceState::Loading;
                }
            }
            VoiceEvent::Listening => {
                if !is_stopping {
                    self.voice_state = VoiceState::Listening;
                }
            }
            VoiceEvent::Speaking => {
                // The user resumed speaking — cancel any pending auto-stop so a
                // multi-sentence dictation is not cut off mid-thought.
                self.voice_auto_stop_at = None;
                if !is_stopping {
                    self.voice_state = VoiceState::Speaking;
                }
            }
            VoiceEvent::Transcribing => {
                self.voice_state = VoiceState::Transcribing;
            }
            VoiceEvent::Transcript { text } => {
                self.handle_dictated_text(&text);
                if self.config.voice.one_shot {
                    // One-shot dictation: we just captured the single utterance
                    // the user asked for. Release the microphone and close the
                    // session instead of looping back to listen for more.
                    self.stop_voice();
                } else if self.config.voice.auto_stop {
                    // Continuous dictation: we just captured a sentence. Start
                    // (or refresh) the grace window — if no further speech
                    // arrives within `auto_stop_delay_secs`, close the mic
                    // instead of holding it open indefinitely.
                    let delay =
                        std::time::Duration::from_secs(self.config.voice.auto_stop_delay_secs);
                    self.voice_auto_stop_at = Some(tokio::time::Instant::now() + delay);
                }
            }
            VoiceEvent::Error { message } => {
                self.push_error_message(format!("Voice: {message}"));
            }
            VoiceEvent::Stopped => {
                self.voice_session = None;
                self.voice_rx = None;
                self.voice_state = VoiceState::Off;
                self.voice_auto_stop_at = None;
            }
        }
    }

    /// Stages text in the prompt box without clobbering blocking confirmation
    /// or other open modals. Opens `ActiveModal::Prompt` only when in reading
    /// mode (`ActiveModal::None`).
    fn stage_text_in_prompt(&mut self, text: &str, separator: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }

        if self.modal == ActiveModal::None {
            self.modal = ActiveModal::Prompt;
        }

        self.prompt_history_idx = None;
        let existing = self.text_area.lines().join("\n");
        if existing.is_empty() {
            self.text_area = create_text_area_with(trimmed);
        } else {
            self.text_area.move_cursor(CursorMove::Bottom);
            self.text_area.move_cursor(CursorMove::End);
            if existing.ends_with(|c: char| c.is_whitespace()) {
                self.text_area.insert_str(trimmed);
            } else {
                self.text_area.insert_str(format!("{separator}{trimmed}"));
            }
        }
    }

    /// Handles a transcribed voice utterance.
    ///
    /// By default (`voice.auto_submit == false`), text is staged in the prompt
    /// box for review/editing and never clobbers blocking modals.
    pub(super) fn handle_dictated_text(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }

        if self.config.voice.auto_submit {
            let can_submit =
                !self.is_streaming && matches!(self.modal, ActiveModal::None | ActiveModal::Prompt);
            if can_submit {
                self.stage_text_in_prompt(trimmed, " ");
                self.submit_prompt();
                if self.modal == ActiveModal::Prompt {
                    self.modal = ActiveModal::None;
                }
                return;
            }
        }

        self.stage_text_in_prompt(trimmed, " ");
    }

    /// Handles an injected message from the IPC listener (e.g. `archon send`).
    ///
    /// - `submit: true` + idle (and no blocking modal) → sets the text and immediately
    ///   submits. If the prompt window was not already open, it is closed again after
    ///   submission so auto-injection (e.g. `archon-voice --inject --submit`) never
    ///   leaves an empty prompt box on screen.
    /// - `submit: true` + busy (streaming or blocking modal) → falls back to
    ///   staging in the prompt box for manual review without clobbering the modal.
    /// - `submit: false` → always stages in the prompt box without clobbering modals.
    pub(super) fn handle_inject_message(&mut self, msg: crate::ipc::InjectMessage) {
        if msg.text.is_empty() {
            return;
        }

        if msg.submit {
            let can_submit =
                !self.is_streaming && matches!(self.modal, ActiveModal::None | ActiveModal::Prompt);
            if can_submit {
                let prompt_was_open = self.modal == ActiveModal::Prompt;
                self.text_area = create_text_area_with(&msg.text);
                self.modal = ActiveModal::Prompt;
                self.submit_prompt();
                // Auto-submitted without user interaction: don't leave the prompt
                // window open (e.g. `archon-voice --inject --submit`). Only reset if
                // we're still on the prompt modal, so slash commands that open other
                // modals (e.g. `/memory`) are preserved.
                if !prompt_was_open && self.modal == ActiveModal::Prompt {
                    self.modal = ActiveModal::None;
                }
                return;
            }
        }

        // Stage in the prompt box for review (or busy fallback) without
        // clobbering active confirmation or utility modals.
        self.stage_text_in_prompt(&msg.text, "\n");
    }
}

fn format_workspace_list_report(
    config: &crate::config::Config,
    workspaces_path: &std::path::Path,
) -> String {
    use std::fmt::Write as _;

    let current_key = config.workspace_key();
    let current_path = std::path::Path::new(&current_key);
    let current_display = if current_key.is_empty() {
        "unknown".to_string()
    } else {
        crate::config::format_tilde_path(current_path)
    };

    let mut out = String::new();
    match config.workspace_name.as_deref() {
        Some(name) => {
            let _ = writeln!(out, "Current workspace: {name} ({current_display})");
        }
        None => {
            let _ = writeln!(out, "Current workspace: {current_display}");
        }
    }

    let ws_cfg_display = crate::config::format_tilde_path(workspaces_path);
    match crate::config::list_configured_workspaces_from(workspaces_path) {
        Ok(list) => {
            let named: Vec<_> = list.iter().filter(|w| w.name.is_some()).collect();
            let unnamed: Vec<_> = list.iter().filter(|w| w.name.is_none()).collect();
            if named.is_empty() && unnamed.is_empty() {
                let _ = writeln!(out, "\nNo workspaces configured in {ws_cfg_display}.");
            } else {
                let _ = writeln!(out, "\nConfigured workspaces ({ws_cfg_display}):");
                for ws in &named {
                    let name = ws.name.as_deref().unwrap_or("");
                    let path_disp = crate::config::format_tilde_path(&ws.path);
                    let active = if ws.path == current_path {
                        " [active]"
                    } else {
                        ""
                    };
                    let _ = writeln!(out, "  • {name}  {path_disp}{active}");
                }
                for ws in &unnamed {
                    let path_disp = crate::config::format_tilde_path(&ws.path);
                    let active = if ws.path == current_path {
                        " [active]"
                    } else {
                        ""
                    };
                    let _ = writeln!(out, "  • {path_disp}{active}");
                }
            }
        }
        Err(e) => {
            let _ = writeln!(out, "\nFailed to read {ws_cfg_display}: {e}");
        }
    }

    let _ = write!(out, "\nUsage: /workspace <name|path>  (alias: /cd)");
    out
}

#[derive(Debug, PartialEq, Eq)]
enum PinSlashAction {
    ToggleSession,
    PinPage {
        url: Option<String>,
        tab_id: Option<String>,
        mode: Option<CaptureMode>,
        selector: Option<String>,
    },
}

fn looks_like_css_selector(tok: &str) -> bool {
    tok.starts_with(['#', '.', '['])
        || tok.contains(|c: char| {
            c.is_whitespace() || matches!(c, '>' | '+' | '~' | ':' | ',' | '[' | ']')
        })
}

fn split_pin_args(input: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\'
                    && let Some(&next) = chars.peek()
                    && matches!(next, '"' | '\\')
                {
                    cur.push(chars.next().unwrap_or('\\'));
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    if in_token {
                        tokens.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    in_token = true;
                } else if ch == '\\'
                    && let Some(next) = chars.next()
                {
                    cur.push(next);
                    in_token = true;
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
            Some(_) => unreachable!(),
        }
    }

    if quote.is_some() {
        return Err("Unmatched quotes in /pin arguments.".to_string());
    }
    if in_token {
        tokens.push(cur);
    }
    Ok(tokens)
}

fn parse_pin_slash_args(args: &str) -> Result<PinSlashAction, String> {
    let trimmed = args.trim();
    if trimmed.eq_ignore_ascii_case("session") {
        return Ok(PinSlashAction::ToggleSession);
    }
    if trimmed.is_empty() {
        return Ok(PinSlashAction::PinPage {
            url: None,
            tab_id: None,
            mode: None,
            selector: None,
        });
    }

    let tokens = split_pin_args(trimmed)?;

    let mut url: Option<String> = None;
    let mut tab_id: Option<String> = None;
    let mut mode: Option<CaptureMode> = None;
    let mut selector: Option<String> = None;

    for tok in tokens {
        if let Some(sel) = tok.strip_prefix("selector=") {
            if !sel.is_empty() {
                selector = Some(sel.to_string());
            }
        } else if let Some(u) = tok.strip_prefix("url=") {
            if !u.is_empty() {
                url = Some(u.to_string());
            }
        } else if let Some(tid) = tok.strip_prefix("tab=") {
            if !tid.is_empty() {
                tab_id = Some(tid.to_string());
            }
        } else if tok.starts_with("http://") || tok.starts_with("https://") {
            url = Some(tok);
        } else {
            match tok.to_ascii_lowercase().as_str() {
                "auto" => mode = Some(CaptureMode::Auto),
                "selection" => mode = Some(CaptureMode::Selection),
                "article" => mode = Some(CaptureMode::Article),
                "full" => mode = Some(CaptureMode::Full),
                _ => {
                    if looks_like_css_selector(&tok) {
                        if selector.is_none() {
                            selector = Some(tok);
                        }
                    } else if url.is_none() && tab_id.is_none() {
                        tab_id = Some(tok);
                    } else if selector.is_none() {
                        selector = Some(tok);
                    }
                }
            }
        }
    }

    if url.is_some() && tab_id.is_some() {
        return Err("Cannot specify both a URL and a tab ID for /pin.".to_string());
    }

    Ok(PinSlashAction::PinPage {
        url,
        tab_id,
        mode,
        selector,
    })
}

/// Parses `/plan <file.md> [--replace]` arguments.
///
/// Supports `--replace` in any position and quoted paths containing spaces
/// (delegating tokenization to [`split_pin_args`], which handles quoting).
fn parse_plan_slash_args(args: &str) -> Result<(PlanSource, bool), String> {
    let usage = "Usage: /plan <file.md|clipboard> [--replace]";
    let mut replace = false;
    let mut source: Option<PlanSource> = None;

    for tok in split_pin_args(args)? {
        if tok == "--replace" {
            replace = true;
        } else if tok.eq_ignore_ascii_case("clipboard") {
            source = Some(PlanSource::Clipboard);
        } else if source.is_none() && !tok.trim().is_empty() {
            source = Some(PlanSource::File(std::path::PathBuf::from(tok)));
        } else {
            return Err(usage.to_string());
        }
    }

    let source = source.ok_or_else(|| usage.to_string())?;
    Ok((source, replace))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn parse_pin_slash_args_handles_url_selector_and_quotes() {
        assert_eq!(
            parse_pin_slash_args("session"),
            Ok(PinSlashAction::ToggleSession)
        );

        assert_eq!(
            parse_pin_slash_args("https://example.com #main"),
            Ok(PinSlashAction::PinPage {
                url: Some("https://example.com".into()),
                tab_id: None,
                mode: None,
                selector: Some("#main".into()),
            })
        );

        assert_eq!(
            parse_pin_slash_args("https://example.com article main"),
            Ok(PinSlashAction::PinPage {
                url: Some("https://example.com".into()),
                tab_id: None,
                mode: Some(CaptureMode::Article),
                selector: Some("main".into()),
            })
        );

        assert_eq!(
            parse_pin_slash_args(r#"https://example.com selector="main > article""#),
            Ok(PinSlashAction::PinPage {
                url: Some("https://example.com".into()),
                tab_id: None,
                mode: None,
                selector: Some("main > article".into()),
            })
        );

        assert_eq!(
            parse_pin_slash_args("1 'div .body'"),
            Ok(PinSlashAction::PinPage {
                url: None,
                tab_id: Some("1".into()),
                mode: None,
                selector: Some("div .body".into()),
            })
        );

        assert_eq!(
            parse_pin_slash_args("#content"),
            Ok(PinSlashAction::PinPage {
                url: None,
                tab_id: None,
                mode: None,
                selector: Some("#content".into()),
            })
        );

        assert!(parse_pin_slash_args("https://example.com tab=1").is_err());
        assert!(parse_pin_slash_args(r#"selector="unclosed"#).is_err());
    }

    #[test]
    fn parse_plan_slash_args_handles_path_replace_and_quotes() {
        assert_eq!(
            parse_plan_slash_args("plans/todo.md"),
            Ok((
                PlanSource::File(std::path::PathBuf::from("plans/todo.md")),
                false
            ))
        );
        assert_eq!(
            parse_plan_slash_args("plans/todo.md --replace"),
            Ok((
                PlanSource::File(std::path::PathBuf::from("plans/todo.md")),
                true
            ))
        );
        // `--replace` may appear before the path.
        assert_eq!(
            parse_plan_slash_args("--replace plans/todo.md"),
            Ok((
                PlanSource::File(std::path::PathBuf::from("plans/todo.md")),
                true
            ))
        );
        // Quoted paths with spaces are preserved as a single token.
        assert_eq!(
            parse_plan_slash_args(r#""my plans/big plan.md" --replace"#),
            Ok((
                PlanSource::File(std::path::PathBuf::from("my plans/big plan.md")),
                true
            ))
        );

        // The `clipboard` keyword selects the system clipboard as the source.
        assert_eq!(
            parse_plan_slash_args("clipboard"),
            Ok((PlanSource::Clipboard, false))
        );
        assert_eq!(
            parse_plan_slash_args("clipboard --replace"),
            Ok((PlanSource::Clipboard, true))
        );
        assert_eq!(
            parse_plan_slash_args("--replace clipboard"),
            Ok((PlanSource::Clipboard, true))
        );

        // Missing source is rejected.
        assert!(parse_plan_slash_args("").is_err());
        assert!(parse_plan_slash_args("--replace").is_err());
        // Extra positional args are rejected.
        assert!(parse_plan_slash_args("a.md b.md").is_err());
    }

    #[test]
    fn workspace_slash_command_aliases_and_listing_report() {
        assert_eq!(
            SlashCommand::from_name("workspace"),
            Some(SlashCommand::Workspace)
        );
        assert_eq!(SlashCommand::from_name("cd"), Some(SlashCommand::Workspace));
        assert_eq!(SlashCommand::from_name("CD"), Some(SlashCommand::Workspace));
        assert!(SlashCommand::matching_triggers("work").contains(&"/workspace".to_string()));
        assert!(SlashCommand::matching_triggers("cd").contains(&"/cd".to_string()));

        let root = tempfile::tempdir().unwrap();
        let ws_a = root.path().join("alpha");
        let ws_b = root.path().join("beta");
        std::fs::create_dir_all(&ws_a).unwrap();
        std::fs::create_dir_all(&ws_b).unwrap();
        let canon_a = dunce::canonicalize(&ws_a).unwrap();
        let canon_b = dunce::canonicalize(&ws_b).unwrap();
        let ws_toml = root.path().join("workspaces.toml");
        std::fs::write(
            &ws_toml,
            format!(
                "[insight]\nworkspace = \"{}\"\n\n[fractals]\nworkspace = \"{}\"\n",
                canon_a.display(),
                canon_b.display()
            ),
        )
        .unwrap();

        let cfg = crate::config::Config {
            workspace: Some(canon_a.to_string_lossy().into_owned()),
            workspace_name: Some("insight".into()),
            ..Default::default()
        };

        let report = format_workspace_list_report(&cfg, &ws_toml);
        assert!(report.contains("Current workspace: insight"), "{report}");
        assert!(report.contains("• fractals"), "{report}");
        assert!(report.contains("• insight"), "{report}");
        assert!(report.contains("[active]"), "{report}");
        assert!(report.contains("/cd"), "{report}");
    }

    #[test]
    fn voice_slash_command_is_registered_and_completable() {
        assert_eq!(SlashCommand::from_name("voice"), Some(SlashCommand::Voice));
        assert_eq!(SlashCommand::from_name("VOICE"), Some(SlashCommand::Voice));
        assert!(SlashCommand::matching_triggers("vo").contains(&"/voice".to_string()));
    }

    #[test]
    fn dictated_text_stages_by_default_and_joins_utterances_with_spaces() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        // Continuous mode: multi-utterance joining is only reachable when the
        // one-shot auto-close is disabled.
        cfg.voice.one_shot = false;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);
        app.modal = ActiveModal::None;

        app.handle_voice_event(VoiceEvent::Listening);
        assert_eq!(app.voice_state, VoiceState::Listening);

        app.handle_voice_event(VoiceEvent::Transcript {
            text: "fix the borrow checker error".into(),
        });
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(
            app.text_area.lines().join("\n"),
            "fix the borrow checker error"
        );
        assert!(
            cmd_rx.try_recv().is_err(),
            "stage-only default must not submit"
        );

        // Second utterance appends naturally with a space.
        app.handle_voice_event(VoiceEvent::Transcript {
            text: "in src/voice.rs".into(),
        });
        assert_eq!(
            app.text_area.lines().join("\n"),
            "fix the borrow checker error in src/voice.rs"
        );
        assert!(cmd_rx.try_recv().is_err());
    }

    #[test]
    fn dictated_text_does_not_clobber_blocking_modals() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        cfg.voice.auto_submit = true;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);
        app.modal = ActiveModal::ToolApproval;

        app.handle_voice_event(VoiceEvent::Transcript {
            text: "after that run clippy".into(),
        });
        assert_eq!(
            app.modal,
            ActiveModal::ToolApproval,
            "blocking ToolApproval modal must remain active"
        );
        assert_eq!(app.text_area.lines().join("\n"), "after that run clippy");
        assert!(
            cmd_rx.try_recv().is_err(),
            "must not auto-submit during ToolApproval"
        );

        // IPC injection also preserves blocking modals.
        app.modal = ActiveModal::TruncatedTool;
        app.handle_inject_message(crate::ipc::InjectMessage {
            text: "from ipc".into(),
            submit: true,
        });
        assert_eq!(
            app.modal,
            ActiveModal::TruncatedTool,
            "blocking TruncatedTool modal must remain active"
        );
        assert_eq!(
            app.text_area.lines().join("\n"),
            "after that run clippy\nfrom ipc"
        );
    }

    #[test]
    fn inject_submit_from_reading_mode_submits_without_leaving_prompt_open() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );
        app.modal = ActiveModal::None;

        app.handle_inject_message(crate::ipc::InjectMessage {
            text: "run the tests".into(),
            submit: true,
        });

        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::SendPrompt { prompt, .. }) if prompt == "run the tests"
        ));
        assert!(app.is_prompt_empty());
        assert_eq!(
            app.modal,
            ActiveModal::None,
            "auto-submit must not leave the prompt window open"
        );
    }

    #[test]
    fn inject_submit_with_prompt_already_open_keeps_prompt_open() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );
        app.modal = ActiveModal::Prompt;

        app.handle_inject_message(crate::ipc::InjectMessage {
            text: "from the voice bridge".into(),
            submit: true,
        });

        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::SendPrompt { prompt, .. }) if prompt == "from the voice bridge"
        ));
        assert_eq!(
            app.modal,
            ActiveModal::Prompt,
            "prompt window the user already had open must stay open"
        );
    }

    #[test]
    fn inject_submit_of_modal_opening_slash_command_preserves_new_modal() {
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );
        app.modal = ActiveModal::None;

        // `/memory` with no args opens the Memory modal during submission.
        app.handle_inject_message(crate::ipc::InjectMessage {
            text: "/memory".into(),
            submit: true,
        });

        assert_eq!(
            app.modal,
            ActiveModal::Memory,
            "slash command that opens a modal must not be clobbered by the post-submit reset"
        );
    }

    #[test]
    fn voice_state_transitions_and_auto_submit_when_idle() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        cfg.voice.auto_submit = true;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);
        app.modal = ActiveModal::None;

        app.handle_voice_event(VoiceEvent::Loading {
            model_dir: "/tmp/m".into(),
        });
        assert_eq!(app.voice_state, VoiceState::Loading);

        app.handle_voice_event(VoiceEvent::Speaking);
        assert_eq!(app.voice_state, VoiceState::Speaking);

        app.handle_voice_event(VoiceEvent::Transcribing);
        assert_eq!(app.voice_state, VoiceState::Transcribing);

        app.handle_voice_event(VoiceEvent::Transcript {
            text: "run tests".into(),
        });
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::SendPrompt { prompt, .. }) if prompt == "run tests"
        ));
        assert!(app.is_prompt_empty());
        assert_eq!(app.modal, ActiveModal::None);

        app.handle_voice_event(VoiceEvent::Stopped);
        assert_eq!(app.voice_state, VoiceState::Off);
    }

    #[test]
    fn voice_auto_stop_deadline_arms_on_transcript_and_cancels_on_speech_or_stop() {
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        cfg.voice.one_shot = false;
        cfg.voice.auto_stop = true;
        cfg.voice.auto_stop_delay_secs = 3;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);
        app.modal = ActiveModal::None;

        // No transcript yet → no deadline (mic stays open while idle).
        app.handle_voice_event(VoiceEvent::Listening);
        assert!(app.voice_auto_stop_at.is_none());

        // A transcribed sentence arms the grace window.
        app.handle_voice_event(VoiceEvent::Transcript {
            text: "fix the bug".into(),
        });
        let deadline = app
            .voice_auto_stop_at
            .expect("transcript should arm auto-stop");
        let now = tokio::time::Instant::now();
        assert!(deadline > now, "deadline must be in the future");
        let delta = deadline - now;
        let expected = std::time::Duration::from_secs(3);
        let tol = std::time::Duration::from_millis(500);
        assert!(
            delta >= expected.saturating_sub(tol) && delta <= expected + tol,
            "grace window should be ~3s, got {delta:?}"
        );

        // Resuming speech cancels the pending auto-stop.
        app.handle_voice_event(VoiceEvent::Speaking);
        assert!(app.voice_auto_stop_at.is_none());

        // A new transcript re-arms it; Stopped clears it.
        app.handle_voice_event(VoiceEvent::Transcript {
            text: "and run the tests".into(),
        });
        assert!(app.voice_auto_stop_at.is_some());
        app.handle_voice_event(VoiceEvent::Stopped);
        assert!(app.voice_auto_stop_at.is_none());
        assert_eq!(app.voice_state, VoiceState::Off);
    }

    #[test]
    fn voice_auto_stop_disabled_never_arms_deadline() {
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        cfg.voice.one_shot = false;
        cfg.voice.auto_stop = false;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);
        app.modal = ActiveModal::None;

        app.handle_voice_event(VoiceEvent::Transcript {
            text: "hello".into(),
        });
        assert!(
            app.voice_auto_stop_at.is_none(),
            "auto_stop=false must never arm the deadline"
        );
    }

    #[test]
    fn voice_one_shot_closes_session_after_first_transcript() {
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        // one_shot defaults to true; also enable auto_stop to prove one-shot
        // takes precedence and does NOT arm the continuous grace window.
        let mut cfg = crate::config::Config::default();
        cfg.voice.one_shot = true;
        cfg.voice.auto_stop = true;
        cfg.voice.auto_stop_delay_secs = 3;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);
        app.modal = ActiveModal::None;

        app.handle_voice_event(VoiceEvent::Listening);
        assert_eq!(app.voice_state, VoiceState::Listening);

        // The single utterance is delivered and staged...
        app.handle_voice_event(VoiceEvent::Transcript {
            text: "fix the bug".into(),
        });
        assert_eq!(app.text_area.lines().join("\n"), "fix the bug");

        // ...and one-shot immediately closes the session instead of arming the
        // continuous auto-stop grace window. With no live sidecar, stop_voice()
        // resets state to Off and leaves the deadline unset.
        assert!(
            app.voice_auto_stop_at.is_none(),
            "one-shot must not arm the continuous auto-stop deadline"
        );
        assert_eq!(
            app.voice_state,
            VoiceState::Off,
            "one-shot must close the session after the first transcript"
        );
    }
}
