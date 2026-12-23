use super::{ActiveModal, TuiApp, create_text_area, create_text_area_with};
use crate::{
    config::{Memory, MemoryScope, clean_memory_item, load_scoped_memory},
    engine::{EngineCommand, PlanSource, SessionKnowledgeAction, SessionToolsAction},
    session::ChatMessage,
    skills,
    tools::browser::CaptureMode,
};
use ratatui_textarea::CursorMove;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum SlashCommand {
    AutoApproveAll,
    Compact,
    Exit,
    Fork,
    Jobs,
    Knowledge,
    Memory,
    Pin,
    Pins,
    Plan,
    Rename,
    Reset,
    Run,
    Tools,
    Unpin,
    Workspace,
}

impl SlashCommand {
    pub const ALL: &[(&str, Self)] = &[
        ("auto_approve_all", Self::AutoApproveAll),
        ("cd", Self::Workspace),
        ("compact", Self::Compact),
        ("exit", Self::Exit),
        ("fork", Self::Fork),
        ("jobs", Self::Jobs),
        ("knowledge", Self::Knowledge),
        ("memory", Self::Memory),
        ("pin", Self::Pin),
        ("pins", Self::Pins),
        ("plan", Self::Plan),
        ("rename", Self::Rename),
        ("reset", Self::Reset),
        ("run", Self::Run),
        ("tools", Self::Tools),
        ("unpin", Self::Unpin),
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

    fn handle_knowledge_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        match parse_knowledge_slash_args(args) {
            Ok(action) => {
                let _ = self.cmd_tx.send(EngineCommand::ManageKnowledge(action));
            }
            Err(err) => {
                self.push_error_message(err);
            }
        }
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

    fn handle_jobs_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        let trimmed = args.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
            let _ = self.cmd_tx.send(EngineCommand::ListBackgroundTasks);
            return;
        }
        if trimmed.eq_ignore_ascii_case("clear") {
            let _ = self.cmd_tx.send(EngineCommand::CancelBackgroundTask(None));
            return;
        }
        if let Some((sub, rest)) = trimmed.split_once(char::is_whitespace)
            && sub.eq_ignore_ascii_case("cancel")
        {
            let target = rest.trim();
            if target.eq_ignore_ascii_case("all") {
                let _ = self.cmd_tx.send(EngineCommand::CancelBackgroundTask(None));
            } else if !target.is_empty() && !target.contains(char::is_whitespace) {
                let _ = self.cmd_tx.send(EngineCommand::CancelBackgroundTask(Some(
                    target.to_string(),
                )));
            } else {
                self.push_error_message("Usage: /jobs [list | cancel <id|all> | clear]".into());
            }
            return;
        }
        self.push_error_message("Usage: /jobs [list | cancel <id|all> | clear]".into());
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
            Some(SlashCommand::Knowledge) => {
                self.handle_knowledge_slash_command(raw_prompt, args);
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
            Some(SlashCommand::Jobs) => {
                self.handle_jobs_slash_command(raw_prompt, args);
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

fn parse_knowledge_slash_args(args: &str) -> Result<SessionKnowledgeAction, String> {
    const USAGE: &str =
        "Usage: /knowledge [status | on | off | +<tool>[=<col1,col2>] | -<tool> | reload | reset]";
    let trimmed = args.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("status")
        || trimmed.eq_ignore_ascii_case("list")
    {
        return Ok(SessionKnowledgeAction::Status);
    }
    if trimmed.eq_ignore_ascii_case("on") || trimmed.eq_ignore_ascii_case("enable") {
        return Ok(SessionKnowledgeAction::SetMaster(true));
    }
    if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("disable") {
        return Ok(SessionKnowledgeAction::SetMaster(false));
    }
    if trimmed.eq_ignore_ascii_case("reload") || trimmed.eq_ignore_ascii_case("refresh") {
        return Ok(SessionKnowledgeAction::Reload);
    }
    if trimmed.eq_ignore_ascii_case("reset") {
        return Ok(SessionKnowledgeAction::Reset);
    }

    let mut enable = Vec::new();
    let mut disable = Vec::new();
    for tok in trimmed.split_whitespace() {
        if let Some(rest) = tok.strip_prefix('+') {
            if let Some((tool_part, cols_part)) = rest.split_once('=') {
                let tool = tool_part.trim();
                let cols: Vec<String> = cols_part
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
                if tool.is_empty() || cols.is_empty() {
                    return Err(USAGE.to_string());
                }
                enable.push((tool.to_string(), cols));
            } else {
                let tool = rest.trim();
                if tool.is_empty() {
                    return Err(USAGE.to_string());
                }
                enable.push((tool.to_string(), Vec::new()));
            }
        } else if let Some(rest) = tok.strip_prefix('-') {
            let tool = rest.trim();
            if tool.is_empty() {
                return Err(USAGE.to_string());
            }
            disable.push(tool.to_string());
        } else {
            return Err(USAGE.to_string());
        }
    }

    if enable.is_empty() && disable.is_empty() {
        return Err(USAGE.to_string());
    }
    Ok(SessionKnowledgeAction::UpdateTools { enable, disable })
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

    /*
    #[test]
    fn jobs_slash_command_dispatches_list_cancel_and_clear() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );

        app.handle_jobs_slash_command("/jobs", "");
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::ListBackgroundTasks)
        ));

        app.handle_jobs_slash_command("/jobs list", "list");
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::ListBackgroundTasks)
        ));

        app.handle_jobs_slash_command("/jobs cancel bg-1", "cancel bg-1");
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::CancelBackgroundTask(Some(ref id))) if id == "bg-1"
        ));

        app.handle_jobs_slash_command("/jobs cancel all", "cancel all");
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::CancelBackgroundTask(None))
        ));

        app.handle_jobs_slash_command("/jobs clear", "clear");
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(EngineCommand::CancelBackgroundTask(None))
        ));

        // Bare `/jobs cancel` or invalid args emits a local usage error without sending a command.
        app.handle_jobs_slash_command("/jobs cancel", "cancel");
        assert!(cmd_rx.try_recv().is_err());
        assert!(
            app.messages
                .last()
                .is_some_and(|m| m.role == "error" && m.content.contains("Usage: /jobs"))
        );
    }

    #[test]
    fn knowledge_slash_command_parses_all_forms_and_rejects_invalid() {
        assert_eq!(
            parse_knowledge_slash_args("").unwrap(),
            SessionKnowledgeAction::Status
        );
        assert_eq!(
            parse_knowledge_slash_args("status").unwrap(),
            SessionKnowledgeAction::Status
        );
        assert_eq!(
            parse_knowledge_slash_args("list").unwrap(),
            SessionKnowledgeAction::Status
        );
        assert_eq!(
            parse_knowledge_slash_args("on").unwrap(),
            SessionKnowledgeAction::SetMaster(true)
        );
        assert_eq!(
            parse_knowledge_slash_args("off").unwrap(),
            SessionKnowledgeAction::SetMaster(false)
        );
        assert_eq!(
            parse_knowledge_slash_args("reload").unwrap(),
            SessionKnowledgeAction::Reload
        );
        assert_eq!(
            parse_knowledge_slash_args("reset").unwrap(),
            SessionKnowledgeAction::Reset
        );
        assert_eq!(
            parse_knowledge_slash_args("+cargo=rust-ecosystem,cargo +image_gen -browser").unwrap(),
            SessionKnowledgeAction::UpdateTools {
                enable: vec![
                    (
                        "cargo".into(),
                        vec!["rust-ecosystem".into(), "cargo".into()]
                    ),
                    ("image_gen".into(), vec![]),
                ],
                disable: vec!["browser".into()],
            }
        );
        assert!(parse_knowledge_slash_args("bogus").is_err());
        assert!(parse_knowledge_slash_args("+").is_err());
        assert!(parse_knowledge_slash_args("+cargo=").is_err());
        assert!(parse_knowledge_slash_args("-").is_err());
    }
    */
}
