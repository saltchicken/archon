use super::{TuiApp, create_text_area, create_text_area_with};
use crate::{
    config::{Memory, MemoryScope, clean_memory_item, load_scoped_memory},
    engine::{EngineCommand, SessionToolsAction},
    session::ChatMessage,
    skills,
    tools::browser::CaptureMode,
};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum SlashCommand {
    Compact,
    Exit,
    Fork,
    Memory,
    Pin,
    Pins,
    Rename,
    Reset,
    Run,
    Tools,
    Unpin,
}

impl SlashCommand {
    pub const ALL: &[(&str, Self)] = &[
        ("compact", Self::Compact),
        ("exit", Self::Exit),
        ("fork", Self::Fork),
        ("memory", Self::Memory),
        ("pin", Self::Pin),
        ("pins", Self::Pins),
        ("rename", Self::Rename),
        ("reset", Self::Reset),
        ("run", Self::Run),
        ("tools", Self::Tools),
        ("unpin", Self::Unpin),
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
        if line.is_empty() || line.contains(char::is_whitespace) {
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

    fn handle_slash_command(&mut self, raw_prompt: &str, rest: &str) -> bool {
        let (cmd_token, args) = match rest.find(char::is_whitespace) {
            Some(idx) => (&rest[..idx], rest[idx..].trim()),
            None => (rest, ""),
        };
        match SlashCommand::from_name(cmd_token) {
            Some(SlashCommand::Tools) => {
                self.handle_tools_slash_command(raw_prompt, args);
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
                    turn.active_skill = Some(cmd_token.to_string());
                    turn.skill_args = (!args_str.is_empty()).then(|| args_str.to_string());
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

        self.active_turn_skill = turn.active_skill.clone();
        self.record_prompt_and_clear(&raw_prompt);
        self.scroll_to_bottom();
        let _ = self.cmd_tx.send(EngineCommand::SendPrompt { prompt, turn });
        false
    }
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
                    cur.push(chars.next().unwrap());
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

#[cfg(test)]
mod tests {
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
}
