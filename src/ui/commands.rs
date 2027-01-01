use super::{
    ActiveModal, StatePanel, TuiApp,
    command_spec::{SlashCommand, parse_slash_command_prefix},
    create_text_area, create_text_area_with,
};
use crate::{
    config::{Memory, clean_memory_item, load_memory},
    engine::{EngineCommand, PlanSource, SessionKnowledgeAction, SessionToolsAction},
    session::ChatMessage,
    skills,
    tools::browser::CaptureMode,
};
use ratatui_textarea::CursorMove;

fn strip_plan_import_prefix(args: &str) -> &str {
    let trimmed = args.trim();
    if let Some((first, rest)) = trimmed.split_once(char::is_whitespace)
        && first.eq_ignore_ascii_case("import")
    {
        return rest.trim();
    }
    if trimmed.eq_ignore_ascii_case("import") {
        return "";
    }
    trimmed
}

impl TuiApp {
    pub(super) fn is_prompt_empty(&self) -> bool {
        self.text_area.lines().iter().all(String::is_empty)
    }

    fn record_prompt_and_clear(&mut self, raw_prompt: &str) {
        self.prompt_history_idx = None;
        if !raw_prompt.trim().is_empty() {
            // Once manually submitted, this entry lives in the persisted
            // prompt history rather than the session-only model tool overlay.
            self.session_tool_history
                .retain(|entry| entry.command != raw_prompt);
            self.prompt_history.retain(|entry| entry != raw_prompt);
            self.prompt_history.push(raw_prompt.to_string());
            let limit = self.config.app.prompt_history_limit;
            if limit > 0 && self.prompt_history.len() > limit {
                let excess = self.prompt_history.len() - limit;
                self.prompt_history.drain(..excess);
            }
            if limit > 0 {
                let _ = self
                    .cmd_tx
                    .send(EngineCommand::RecordPromptHistory(raw_prompt.to_string()));
            }
        }
        self.text_area = create_text_area();
        self.reset_prompt_completion();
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

    fn handle_model_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        let trimmed = args.trim();
        if self.config.models.is_empty() {
            self.scroll_to_bottom();
            self.push_error_message(
                "No model presets configured in config.toml (`[[models]]`).".into(),
            );
            return;
        }
        if trimmed.is_empty() {
            if let Some(idx) = self.config.models.iter().position(|m| m.name == self.model) {
                self.model_idx = idx;
            }
            self.modal = ActiveModal::ModelSelect;
            return;
        }
        if let Some(preset) = self
            .config
            .models
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(trimmed))
        {
            let _ = self.cmd_tx.send(EngineCommand::SwitchModel {
                model: preset.name.clone(),
                num_ctx: preset.context,
                max_tool_output_size: preset.max_tool_output_size,
            });
            self.scroll_to_bottom();
        } else {
            self.scroll_to_bottom();
            let available: Vec<&str> = self.config.models.iter().map(|m| m.name.as_str()).collect();
            self.push_error_message(format!(
                "Unknown model preset '{trimmed}'. Available: {}",
                available.join(", ")
            ));
        }
    }

    fn handle_memory_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        if args.is_empty() {
            self.open_memory_modal();
            return;
        }

        let mut mem = load_memory();
        match args.to_ascii_lowercase().as_str() {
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
                let stripped = args
                    .split_once(char::is_whitespace)
                    .filter(|(first, _)| first.eq_ignore_ascii_case("add"))
                    .map_or(args, |(_, rest)| rest);
                let fact = clean_memory_item(stripped);
                if !fact.is_empty() {
                    let mut items = mem.items;
                    items.push(fact.to_string());
                    mem = Memory::new(items, true);
                }
            }
        }
        self.config.memory = mem.clone();
        let _ = self.cmd_tx.send(EngineCommand::SetMemory(mem));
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

    pub(super) fn handle_logs_slash_command(&mut self, raw_prompt: &str, args: &str) {
        const USAGE: &str =
            "Usage: /logs [notices | runtime | errors | warn | level <lvl> | open | clear]";
        self.record_prompt_and_clear(raw_prompt);
        let trimmed = args.trim();
        if trimmed.is_empty() {
            self.open_logs_modal(super::logs::LogsTab::Notices, None);
            return;
        }
        let (head, tail) = match trimmed.split_once(char::is_whitespace) {
            Some((h, t)) => (h, t.trim()),
            None => (trimmed, ""),
        };
        match head.to_ascii_lowercase().as_str() {
            "notices" | "notice" if tail.is_empty() => {
                self.open_logs_modal(
                    super::logs::LogsTab::Notices,
                    Some(super::logs::LogsLevelFilter::All),
                );
            }
            "runtime" | "all" if tail.is_empty() => {
                self.open_logs_modal(
                    super::logs::LogsTab::Runtime,
                    Some(super::logs::LogsLevelFilter::All),
                );
            }
            "errors" | "error" | "err" if tail.is_empty() => {
                self.open_logs_modal(
                    super::logs::LogsTab::Notices,
                    Some(super::logs::LogsLevelFilter::Error),
                );
            }
            "warn" | "warnings" if tail.is_empty() => {
                self.open_logs_modal(
                    super::logs::LogsTab::Notices,
                    Some(super::logs::LogsLevelFilter::Warn),
                );
            }
            "clear" if tail.is_empty() => {
                self.logs.clear();
            }
            "open" if tail.is_empty() => {
                let path = crate::logger::log_file_path(&self.config.app.history_dir);
                if let Err(e) = super::open::open_with_system(&path) {
                    self.push_error_message(format!("Failed to open {}: {e}", path.display()));
                }
            }
            "level" => {
                if tail.is_empty() {
                    let cur = crate::logger::current_log_filter();
                    crate::logger::notice(
                        crate::logger::LogLevel::Info,
                        "logs",
                        format!("Current log filter: {cur}"),
                    );
                    self.open_logs_modal(super::logs::LogsTab::Notices, None);
                    self.logs.status_msg = Some(format!("Current log filter: {cur}"));
                    return;
                }
                match crate::logger::set_log_filter(tail) {
                    Ok(active) => {
                        crate::logger::notice(
                            crate::logger::LogLevel::Info,
                            "logs",
                            format!("Live log filter set to: {active}"),
                        );
                        self.open_logs_modal(super::logs::LogsTab::Runtime, None);
                        self.logs.status_msg = Some(format!("Live log filter set to: {active}"));
                    }
                    Err(e) => {
                        self.push_error_message(e);
                    }
                }
            }
            _ => {
                self.push_error_message(USAGE.into());
            }
        }
    }

    /// Opens the floating state panel for a specific `/state <panel>` view.
    /// Bare `/state` defaults to the Config overview; `/state tools @<skill>`
    /// previews the effective tool set for a specific skill.
    fn handle_state_slash_command(&mut self, raw_prompt: &str, args: &str) {
        const USAGE: &str = "Usage: /state [config | tools [@skill] | context]";
        self.record_prompt_and_clear(raw_prompt);
        let trimmed = args.trim();
        let (first, rest) = match trimmed.split_once(char::is_whitespace) {
            Some((head, tail)) => (head, tail.trim()),
            None => (trimmed, ""),
        };

        let (panel, preview_skill) = match first.to_ascii_lowercase().as_str() {
            "" | "config" | "cfg" if rest.is_empty() => (StatePanel::Config, None),
            "context" | "ctx" | "pinned" | "pins" | "media" | "files" | "images" | "img"
            | "videos" | "vid" | "audio"
                if rest.is_empty() =>
            {
                (StatePanel::Context, None)
            }
            "tools" => {
                if rest.is_empty() {
                    (StatePanel::Tools, None)
                } else if let Some((skill_tok, trailing)) = skills::parse_at_command(rest)
                    && trailing.is_empty()
                {
                    if let Some(sk) = skills::find_skill(&self.config, skill_tok) {
                        (StatePanel::Tools, Some(sk.name.clone()))
                    } else {
                        self.scroll_to_bottom();
                        self.push_error_message(format!("Unknown skill '@{skill_tok}'. {USAGE}"));
                        return;
                    }
                } else {
                    self.scroll_to_bottom();
                    self.push_error_message(format!(
                        "Invalid /state tools argument '{rest}'. {USAGE}"
                    ));
                    return;
                }
            }
            other => {
                self.scroll_to_bottom();
                if rest.is_empty() {
                    self.push_error_message(format!("Unknown state panel '{other}'. {USAGE}"));
                } else {
                    self.push_error_message(format!(
                        "Unexpected arguments for '/state {other}'. {USAGE}"
                    ));
                }
                return;
            }
        };
        self.switch_state_panel(panel);
        self.state_tools_skill = preview_skill;
        self.state_context_idx = 0;
        self.modal = ActiveModal::State;
    }

    fn handle_cd_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        let target = args.trim();
        if target.is_empty() {
            let current = self
                .config
                .workspace
                .as_deref()
                .map(|p| crate::config::format_tilde_path(std::path::Path::new(p)))
                .unwrap_or_else(|| {
                    std::env::current_dir()
                        .map(|p| crate::config::format_tilde_path(&p))
                        .unwrap_or_else(|_| "unknown".into())
                });
            self.push_local_message(
                "/cd",
                format!("Current directory: {current}\nUsage: /cd <path>"),
            );
            return;
        }

        let _ = self
            .cmd_tx
            .send(EngineCommand::ChangeDir(target.to_string()));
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

    fn handle_attach_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();
        let trimmed = args.trim();

        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
            if self.file_attachments.is_empty() {
                self.push_local_message(
                    "/attach",
                    "No files or directories attached in this session.\nAttach any path via `/attach <path>`, drag-and-drop, Ctrl+V (copied file), or Ctrl+F.".to_string(),
                );
                return;
            }
            use std::fmt::Write as _;
            let mut out = format!(
                "Attached files & directories ({}) — press ^B → [3] Context to inspect or toggle inline:\n",
                self.file_attachments.len()
            );
            for f in &self.file_attachments {
                let mode = if f.is_dir {
                    "dir"
                } else if f.inline_pinned {
                    "inline"
                } else {
                    "ref"
                };
                let meta = f.format_compact_meta();
                let meta_part = if f.is_dir || meta.is_empty() {
                    String::new()
                } else {
                    format!(" ({meta})")
                };
                let _ = writeln!(
                    out,
                    "  {} [{mode}] {}{meta_part} -> {}",
                    f.handle(),
                    f.name,
                    f.path.display()
                );
            }
            self.push_local_message("/attach", out.trim_end().to_string());
            return;
        }

        let paths = crate::external_files::parse_file_paths_from_text(trimmed);
        if paths.is_empty() {
            self.push_error_message("Usage: /attach [path ...]".into());
            return;
        }
        for path in paths {
            let _ = self.cmd_tx.send(EngineCommand::ImportFile(path));
        }
    }

    fn handle_videos_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();
        let trimmed = args.trim();

        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
            if self.video_attachments.is_empty() {
                self.push_local_message(
                    "/videos",
                    "No videos tracked in this session.\nAttach a video via drag-and-drop, Ctrl+V (copied file), or Ctrl+F, or create one with `video_ops` / `video_gen`.".to_string(),
                );
                return;
            }
            use std::fmt::Write as _;
            let mut out = format!(
                "Session videos ({}) — run `/videos v#N` to open in mpv:\n",
                self.video_attachments.len()
            );
            for v in &self.video_attachments {
                let queued = if v.queued_for_prompt { " [queued]" } else { "" };
                let lineage = v.parent_id.map(|p| format!(" ← v#{p}")).unwrap_or_default();
                let meta = v.meta.format_compact();
                let meta_part = if meta.is_empty() {
                    String::new()
                } else {
                    format!(" ({meta})")
                };
                let _ = writeln!(
                    out,
                    "\nv#{} [{}]{queued} {}{lineage}{meta_part}",
                    v.id,
                    v.kind.as_str(),
                    v.name
                );
                if !v.path.as_os_str().is_empty() {
                    let _ = writeln!(out, "  video: {}", v.path.display());
                }
            }
            self.push_local_message("/videos", out.trim_end().to_string());
            return;
        }

        let target_tok = trimmed
            .strip_prefix("open ")
            .or_else(|| trimmed.strip_prefix("OPEN "))
            .map(str::trim)
            .unwrap_or(trimmed);
        let id_str = target_tok.strip_prefix('@').unwrap_or(target_tok).trim();
        let parsed_id = id_str
            .strip_prefix("v#")
            .or_else(|| id_str.strip_prefix("V#"))
            .or_else(|| id_str.strip_prefix("video#"))
            .or_else(|| id_str.strip_prefix("VIDEO#"))
            .unwrap_or(id_str)
            .parse::<u64>()
            .ok()
            .filter(|&n| n >= 1);

        let Some(id) = parsed_id else {
            self.push_error_message("Usage: /videos [list | v#N | open <v#N>]".into());
            return;
        };

        let Some(entry) = self.video_attachments.iter().find(|v| v.id == id) else {
            self.push_error_message(format!(
                "Video `v#{id}` not found in this session. Run `/videos` to list tracked videos."
            ));
            return;
        };
        if entry.path.as_os_str().is_empty() || !entry.path.is_file() {
            self.push_error_message(format!(
                "Video `v#{id}` file is missing on disk: {}",
                entry.path.display()
            ));
            return;
        }
        let target = super::LinkTarget::LocalFile(entry.path.to_string_lossy().into_owned());
        if let Err(e) = super::open::open_link(&target) {
            self.push_error_message(format!("Failed to open v#{id}: {e}"));
        }
    }

    fn handle_audio_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();
        let trimmed = args.trim();

        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
            if self.audio_attachments.is_empty() {
                self.push_local_message(
                    "/audio",
                    "No audio files tracked in this session.\nAttach an audio file via drag-and-drop, Ctrl+V (copied file), or Ctrl+F, process one with `audio_ops`, extract one with `video_ops`, or generate one with `audio_gen`.".to_string(),
                );
                return;
            }
            use std::fmt::Write as _;
            let mut out = format!(
                "Session audio ({}) — run `/audio a#N` to play in mpv:\n",
                self.audio_attachments.len()
            );
            for a in &self.audio_attachments {
                let queued = if a.queued_for_prompt { " [queued]" } else { "" };
                let lineage = a.parent_id.map(|p| format!(" ← a#{p}")).unwrap_or_default();
                let meta = a.meta.format_compact();
                let meta_part = if meta.is_empty() {
                    String::new()
                } else {
                    format!(" ({meta})")
                };
                let _ = writeln!(
                    out,
                    "\na#{} [{}]{queued} {}{lineage}{meta_part}",
                    a.id,
                    a.kind.as_str(),
                    a.name
                );
                if !a.path.as_os_str().is_empty() {
                    let _ = writeln!(out, "  audio: {}", a.path.display());
                }
            }
            self.push_local_message("/audio", out.trim_end().to_string());
            return;
        }

        let target_tok = trimmed
            .strip_prefix("open ")
            .or_else(|| trimmed.strip_prefix("OPEN "))
            .map(str::trim)
            .unwrap_or(trimmed);
        let id_str = target_tok.strip_prefix('@').unwrap_or(target_tok).trim();
        let parsed_id = id_str
            .strip_prefix("a#")
            .or_else(|| id_str.strip_prefix("A#"))
            .or_else(|| id_str.strip_prefix("audio#"))
            .or_else(|| id_str.strip_prefix("AUDIO#"))
            .unwrap_or(id_str)
            .parse::<u64>()
            .ok()
            .filter(|&n| n >= 1);

        let Some(id) = parsed_id else {
            self.push_error_message("Usage: /audio [list | a#N | open <a#N>]".into());
            return;
        };

        let Some(entry) = self.audio_attachments.iter().find(|a| a.id == id) else {
            self.push_error_message(format!(
                "Audio `a#{id}` not found in this session. Run `/audio` to list tracked audio files."
            ));
            return;
        };
        if entry.path.as_os_str().is_empty() || !entry.path.is_file() {
            self.push_error_message(format!(
                "Audio `a#{id}` file is missing on disk: {}",
                entry.path.display()
            ));
            return;
        }
        let target = super::LinkTarget::LocalFile(entry.path.to_string_lossy().into_owned());
        if let Err(e) = super::open::open_link(&target) {
            self.push_error_message(format!("Failed to open a#{id}: {e}"));
        }
    }

    fn latest_session_media_target(&self) -> Option<crate::engine::SaveMediaTarget> {
        use crate::engine::SaveMediaTarget;
        use std::time::SystemTime;

        let mut best: Option<(SystemTime, SaveMediaTarget)> = None;
        let mut consider = |path: &std::path::Path, target: SaveMediaTarget| {
            let mtime = std::fs::metadata(path)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(best_t, _)| mtime >= *best_t) {
                best = Some((mtime, target));
            }
        };

        if let Some(img) = self.attachments.iter().rev().find(|a| a.path.is_file()) {
            consider(&img.path, SaveMediaTarget::ImageHandle(img.id));
        }
        if let Some(vid) = self
            .video_attachments
            .iter()
            .rev()
            .find(|v| v.path.is_file())
        {
            consider(&vid.path, SaveMediaTarget::VideoHandle(vid.id));
        }
        if let Some(aud) = self
            .audio_attachments
            .iter()
            .rev()
            .find(|a| a.path.is_file())
        {
            consider(&aud.path, SaveMediaTarget::AudioHandle(aud.id));
        }
        best.map(|(_, t)| t)
    }

    fn handle_save_slash_command(&mut self, raw_prompt: &str, args: &str) {
        use crate::engine::SaveMediaTarget;

        self.record_prompt_and_clear(raw_prompt);
        self.scroll_to_bottom();

        let trimmed = args.trim();
        let (target_tok, custom_name) = if trimmed.is_empty() {
            (None, None)
        } else {
            match trimmed.find(char::is_whitespace) {
                Some(idx) => {
                    let first = trimmed[..idx].trim();
                    let rest = trimmed[idx..]
                        .trim()
                        .trim_matches(|c| c == '"' || c == '\'')
                        .trim();
                    let name = (!rest.is_empty()).then(|| rest.to_string());
                    (Some(first), name)
                }
                None => (Some(trimmed), None),
            }
        };

        let target = match target_tok {
            None => match self.latest_session_media_target() {
                Some(t) => t,
                None => {
                    self.push_error_message(
                        "No media tracked in this session to save. Usage: /save [i#N | v#N | a#N] [name]"
                            .into(),
                    );
                    return;
                }
            },
            Some(raw_tok) => {
                let tok = raw_tok.strip_prefix('@').unwrap_or(raw_tok).trim();
                let lower = tok.to_ascii_lowercase();
                if let Some(id_str) = lower
                    .strip_prefix("i#")
                    .or_else(|| lower.strip_prefix("img#"))
                    .or_else(|| lower.strip_prefix("image#"))
                    .or_else(|| lower.strip_prefix("img:"))
                    .or_else(|| lower.strip_prefix("image:"))
                {
                    let Some(id) = id_str.trim().parse::<u64>().ok().filter(|&n| n >= 1) else {
                        self.push_error_message(format!(
                            "Invalid image handle `{raw_tok}`. Usage: /save [i#N | v#N | a#N] [name]"
                        ));
                        return;
                    };
                    SaveMediaTarget::ImageHandle(id)
                } else if let Some(id_str) = lower
                    .strip_prefix("v#")
                    .or_else(|| lower.strip_prefix("vid#"))
                    .or_else(|| lower.strip_prefix("video#"))
                {
                    let Some(id) = id_str.trim().parse::<u64>().ok().filter(|&n| n >= 1) else {
                        self.push_error_message(format!(
                            "Invalid video handle `{raw_tok}`. Usage: /save [i#N | v#N | a#N] [name]"
                        ));
                        return;
                    };
                    SaveMediaTarget::VideoHandle(id)
                } else if let Some(id_str) = lower
                    .strip_prefix("a#")
                    .or_else(|| lower.strip_prefix("audio#"))
                {
                    let Some(id) = id_str.trim().parse::<u64>().ok().filter(|&n| n >= 1) else {
                        self.push_error_message(format!(
                            "Invalid audio handle `{raw_tok}`. Usage: /save [i#N | v#N | a#N] [name]"
                        ));
                        return;
                    };
                    SaveMediaTarget::AudioHandle(id)
                } else {
                    let expanded = crate::config::expand_tilde(tok);
                    let resolved = if expanded.is_absolute() {
                        expanded
                    } else {
                        self.workspace_root().join(expanded)
                    };
                    if let Some(kind) = crate::external_files::classify_media_path(&resolved) {
                        SaveMediaTarget::Path {
                            path: resolved,
                            kind: Some(kind),
                        }
                    } else {
                        self.push_error_message(format!(
                            "Unrecognized media handle or file `{raw_tok}`. Usage: /save [i#N | v#N | a#N] [name]"
                        ));
                        return;
                    }
                }
            }
        };

        let _ = self.cmd_tx.send(EngineCommand::SaveMedia {
            target,
            custom_name,
            from_modal: false,
        });
    }

    pub(super) fn handle_slash_command(&mut self, raw_prompt: &str, rest: &str) -> bool {
        let (cmd_token, args) = match rest.find(char::is_whitespace) {
            Some(idx) => (&rest[..idx], rest[idx..].trim()),
            None => (rest, ""),
        };
        match SlashCommand::from_name(cmd_token) {
            Some(SlashCommand::Cd) => {
                self.handle_cd_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Plan) => {
                if args.is_empty() || args.eq_ignore_ascii_case("list") {
                    self.dispatch_manual_tool(raw_prompt, "plan list", false);
                } else {
                    self.handle_plan_slash_command(raw_prompt, strip_plan_import_prefix(args));
                }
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
            Some(SlashCommand::Model) => {
                self.handle_model_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Sessions) => {
                self.record_prompt_and_clear(raw_prompt);
                self.sessions_modal_just_opened = true;
                let _ = self.cmd_tx.send(EngineCommand::RefreshSessions);
                self.modal = ActiveModal::Sessions;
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
            Some(SlashCommand::Logs) => {
                self.handle_logs_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::State) => {
                self.handle_state_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Attach) => {
                self.handle_attach_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Images) => {
                self.record_prompt_and_clear(raw_prompt);
                self.switch_state_panel(StatePanel::Context);
                self.state_context_idx = self.pinned_pages.len() + self.file_attachments.len();
                let total = self.total_context_count();
                if total == 0 {
                    self.state_context_idx = 0;
                } else {
                    self.state_context_idx = self.state_context_idx.min(total - 1);
                }
                self.modal = ActiveModal::State;
                false
            }
            Some(SlashCommand::Videos) => {
                self.handle_videos_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Audio) => {
                self.handle_audio_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Save) => {
                self.handle_save_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Voice) => {
                self.handle_voice_slash_command(raw_prompt, args);
                false
            }
            Some(SlashCommand::Help) => {
                self.record_prompt_and_clear(raw_prompt);
                self.help_scroll = 0;
                self.modal = ActiveModal::Help;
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
            None => {
                if !cmd_token.is_empty() {
                    self.record_prompt_and_clear(raw_prompt);
                    let base = cmd_token.split_once(':').map_or(cmd_token, |(n, _)| n);
                    let hint = if crate::tools::is_known_tool_token(base) {
                        format!(
                            "Unknown command '/{cmd_token}'. Use ':{cmd_token}' for local tool calls or '::{cmd_token}' to add output to context."
                        )
                    } else {
                        format!(
                            "Unknown command '/{cmd_token}'. Type / for app commands or : for manual tools."
                        )
                    };
                    self.push_error_message(hint);
                }
                false
            }
        }
    }

    pub(super) fn submit_prompt(&mut self) -> bool {
        let raw_prompt = self.text_area.lines().join("\n").trim().to_string();
        if raw_prompt.is_empty() {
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

        if matches!(raw_prompt.as_str(), "/" | ":" | "::") {
            return false;
        }

        if let Some((include_in_context, tool_input)) =
            crate::tools::parse_colon_tool_prefix(&raw_prompt)
        {
            let first_tok = tool_input.split_whitespace().next().unwrap_or("");
            if crate::tools::is_known_tool_token(first_tok) {
                self.dispatch_manual_tool(&raw_prompt, tool_input, include_in_context);
            } else {
                let base = first_tok.split_once(':').map_or(first_tok, |(n, _)| n);
                let sigil = if include_in_context { "::" } else { ":" };
                self.record_prompt_and_clear(&raw_prompt);
                self.push_error_message(format!(
                    "Unknown tool '{base}' for {sigil}. Type {sigil} to browse available tools."
                ));
            }
            return false;
        }

        if let Some(cmd_rest) = parse_slash_command_prefix(&raw_prompt) {
            return self.handle_slash_command(&raw_prompt, cmd_rest);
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
                    self.record_prompt_and_clear(&raw_prompt);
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
        self.prompt_completion.dismissed = false;
        self.refresh_prompt_completion();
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

    fn handle_voice_slash_command(&mut self, raw_prompt: &str, args: &str) {
        self.record_prompt_and_clear(raw_prompt);
        let trimmed = args.trim();
        let (sub, rest) = match trimmed.split_once(char::is_whitespace) {
            Some((s, r)) => (s.to_ascii_lowercase(), r.trim()),
            None => (trimmed.to_ascii_lowercase(), ""),
        };

        match sub.as_str() {
            "" => {
                if self.voice_state == crate::voice::VoiceState::Off {
                    self.start_voice(self.voice_mode);
                } else {
                    self.stop_voice();
                }
            }
            "on" | "start" | "oneshot" => {
                self.voice_mode = crate::config::VoiceMode::Oneshot;
                self.start_voice(crate::config::VoiceMode::Oneshot);
            }
            "loop" | "continuous" => {
                self.voice_mode = crate::config::VoiceMode::Continuous;
                self.start_voice(crate::config::VoiceMode::Continuous);
            }
            "off" | "stop" => {
                self.stop_voice();
            }
            "submit" => {
                match rest.to_ascii_lowercase().as_str() {
                    "" => self.voice_submit = !self.voice_submit,
                    "on" | "true" | "1" => self.voice_submit = true,
                    "off" | "false" | "0" => self.voice_submit = false,
                    _ => {
                        self.push_error_message("Usage: /voice submit [on|off]".into());
                        return;
                    }
                }
                let state = if self.voice_submit { "ON" } else { "OFF" };
                self.push_local_message("voice", format!("Voice auto-submit: {state}"));
            }
            "lang" | "language" => {
                if rest.is_empty() {
                    let display = if self.voice_language.trim().is_empty() {
                        "auto"
                    } else {
                        self.voice_language.trim()
                    };
                    self.push_local_message("voice", format!("Voice language: {display}"));
                } else {
                    self.voice_language = rest.to_string();
                    self.push_local_message(
                        "voice",
                        format!("Voice language set to: {}", self.voice_language),
                    );
                }
            }
            "status" => {
                let mode_str = match self.voice_mode {
                    crate::config::VoiceMode::Oneshot => "oneshot",
                    crate::config::VoiceMode::Continuous => "continuous",
                };
                let lang_str = if self.voice_language.trim().is_empty() {
                    "auto".to_string()
                } else {
                    self.voice_language.trim().to_string()
                };
                let submit_str = if self.voice_submit { "on" } else { "off" };
                let state_str = self.voice_state.label();
                let url = self.config.voice.resolved_server_url().to_string();
                let model = self.config.voice.resolved_model().to_string();

                let config_clone = self.config.clone();
                let tx = self.voice_tx.clone();
                tokio::spawn(async move {
                    let mic_line = match tokio::task::spawn_blocking(
                        crate::voice::MicCapture::check_default_device,
                    )
                    .await
                    {
                        Ok(Ok(desc)) => format!("Mic:      {desc}"),
                        Ok(Err(e)) => format!("Mic:      unavailable ({e})"),
                        Err(e) => format!("Mic:      check failed ({e})"),
                    };

                    let server_line = match crate::voice::SpeachesClient::from_config(
                        &config_clone,
                        None,
                        None,
                        None,
                    )
                    .await
                    {
                        Ok(client) => match client.health_check().await {
                            Ok(()) => match client.list_models().await {
                                Ok(models) if !models.is_empty() => {
                                    let loaded = models.iter().any(|m| m == client.model());
                                    let preview: Vec<&str> =
                                        models.iter().take(5).map(String::as_str).collect();
                                    let more = if models.len() > 5 {
                                        format!(" (+{} more)", models.len() - 5)
                                    } else {
                                        String::new()
                                    };
                                    let warn = if loaded {
                                        ""
                                    } else {
                                        " [configured model not installed!]"
                                    };
                                    format!(
                                        "Server:   OK ({url}){warn}\nInstalled: {}{more}",
                                        preview.join(", ")
                                    )
                                }
                                _ => format!("Server:   OK ({url})"),
                            },
                            Err(e) => format!("Server:   UNREACHABLE ({url}) — {e}"),
                        },
                        Err(e) => format!("Server:   CONFIG ERROR ({url}) — {e}"),
                    };

                    let report = format!(
                        "State:    {state_str}\n\
                         Mode:     {mode_str} (submit: {submit_str}, lang: {lang_str})\n\
                         Model:    {model}\n\
                         {mic_line}\n\
                         {server_line}"
                    );
                    let _ = tx.send(crate::voice::VoiceEvent::Info(report));
                });
            }
            _ => {
                self.push_error_message(
                    "Usage: /voice [on | off | loop | status | submit [on|off] | lang <code>]"
                        .into(),
                );
            }
        }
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
    let usage = "Usage: /plan [import] <file.md|clipboard> [--replace]";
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
    const USAGE: &str = "Usage: /knowledge [status | on | off | +<tool|archon>[=<col1,col2>] | -<tool|archon> | reload | reset]";
    let trimmed = args.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("status") {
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
    fn cd_slash_command_is_registered() {
        assert_eq!(SlashCommand::from_name("cd"), Some(SlashCommand::Cd));
        assert_eq!(SlashCommand::from_name("CD"), Some(SlashCommand::Cd));
        assert_eq!(SlashCommand::from_name("workspace"), None);
        assert!(SlashCommand::spec_by_name("cd").is_some());
    }

    fn next_action_cmd(
        cmd_rx: &mut tokio::sync::mpsc::UnboundedReceiver<EngineCommand>,
    ) -> Result<EngineCommand, tokio::sync::mpsc::error::TryRecvError> {
        loop {
            match cmd_rx.try_recv()? {
                EngineCommand::RecordPromptHistory(_) => continue,
                other => return Ok(other),
            }
        }
    }

    #[test]
    fn record_prompt_moves_duplicates_to_end_enforces_cap_and_persists() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        cfg.app.prompt_history_limit = 3;
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);

        for p in ["first", "second", "third", "first"] {
            app.record_prompt_and_clear(p);
        }
        assert_eq!(app.prompt_history, vec!["second", "third", "first"]);

        app.record_prompt_and_clear("fourth");
        assert_eq!(app.prompt_history, vec!["third", "first", "fourth"]);

        let mut recorded = Vec::new();
        while let Ok(cmd) = cmd_rx.try_recv() {
            if let EngineCommand::RecordPromptHistory(p) = cmd {
                recorded.push(p);
            }
        }
        assert_eq!(
            recorded,
            vec!["first", "second", "third", "first", "fourth"]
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
            next_action_cmd(&mut cmd_rx),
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
            next_action_cmd(&mut cmd_rx),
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
    fn jobs_slash_command_dispatches_list_cancel_and_clear() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );

        app.handle_jobs_slash_command("/jobs", "");
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::ListBackgroundTasks)
        ));
        app.handle_jobs_slash_command("/jobs list", "list");
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::ListBackgroundTasks)
        ));
        app.handle_jobs_slash_command("/jobs cancel bg-1", "cancel bg-1");
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::CancelBackgroundTask(Some(ref id))) if id == "bg-1"
        ));
        app.handle_jobs_slash_command("/jobs cancel all", "cancel all");
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::CancelBackgroundTask(None))
        ));
        app.handle_jobs_slash_command("/jobs clear", "clear");
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::CancelBackgroundTask(None))
        ));

        // Bare `/jobs cancel` or invalid args emits a local usage error without sending a command.
        app.handle_jobs_slash_command("/jobs cancel", "cancel");
        assert!(next_action_cmd(&mut cmd_rx).is_err());
        assert!(
            app.messages
                .last()
                .is_some_and(|m| m.role == "error" && m.content.contains("Usage: /jobs"))
        );
    }

    #[test]
    fn state_slash_command_opens_panel_and_rejects_unknown() {
        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut cfg = crate::config::Config::default();
        cfg.skills.push(crate::skills::SkillDefinition {
            name: "coder".into(),
            command: "code".into(),
            description: "Coding skill".into(),
            prompt: "Write code.".into(),
            ..Default::default()
        });
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);

        // Bare /state routed through submit_prompt() defaults to Config and transitions Prompt -> State.
        app.modal = ActiveModal::Prompt;
        app.state_scroll = 5;
        app.text_area = create_text_area_with("/state");
        assert!(!app.submit_prompt());
        assert_eq!(app.modal, ActiveModal::State);
        assert_eq!(app.state_panel, StatePanel::Config);
        assert_eq!(app.state_scroll, 0);
        assert_eq!(app.state_tools_skill, None);

        // Each panel is selectable by name, alias, and case-insensitively, resetting scroll.
        for (input, panel) in [
            ("/state config", StatePanel::Config),
            ("/state cfg", StatePanel::Config),
            ("/state TOOLS", StatePanel::Tools),
            ("/state context", StatePanel::Context),
            ("/state ctx", StatePanel::Context),
            ("/state pinned", StatePanel::Context),
            ("/state pins", StatePanel::Context),
            ("/state files", StatePanel::Context),
            ("/state images", StatePanel::Context),
            ("/state img", StatePanel::Context),
            ("/state media", StatePanel::Context),
            ("/state videos", StatePanel::Context),
            ("/images", StatePanel::Context),
        ] {
            app.modal = ActiveModal::Prompt;
            app.state_scroll = 4;
            app.text_area = create_text_area_with(input);
            assert!(!app.submit_prompt());
            assert_eq!(
                app.modal,
                ActiveModal::State,
                "modal not opened for `{input}`"
            );
            assert_eq!(app.state_panel, panel, "wrong panel for `{input}`");
            assert_eq!(app.state_scroll, 0, "scroll not reset for `{input}`");
            assert_eq!(app.state_tools_skill, None);
        }

        // `/state tools @<skill>` (by name or command alias) previews that skill's tools.
        app.modal = ActiveModal::Prompt;
        app.text_area = create_text_area_with("/state tools @code");
        assert!(!app.submit_prompt());
        assert_eq!(app.modal, ActiveModal::State);
        assert_eq!(app.state_panel, StatePanel::Tools);
        assert_eq!(app.state_tools_skill.as_deref(), Some("coder"));

        // Re-running bare `/state tools` clears the skill preview.
        app.text_area = create_text_area_with("/state tools");
        assert!(!app.submit_prompt());
        assert_eq!(app.state_panel, StatePanel::Tools);
        assert_eq!(app.state_tools_skill, None);

        // Unknown panels, unknown skills, and unexpected extra args emit a usage error,
        // scroll to bottom so the error is visible, and do not open the modal.
        for bad in [
            "/state bogus",
            "/state config extra",
            "/state tools bogus",
            "/state tools @nope",
        ] {
            app.modal = ActiveModal::None;
            app.follow_tail = false;
            app.text_area = create_text_area_with(bad);
            assert!(!app.submit_prompt());
            assert_eq!(app.modal, ActiveModal::None, "modal opened for `{bad}`");
            assert!(
                app.follow_tail,
                "expected scroll_to_bottom on error for `{bad}`"
            );
            assert!(
                app.messages
                    .last()
                    .is_some_and(|m| m.role == "error" && m.content.contains("Usage: /state")),
                "expected usage error for `{bad}`"
            );
        }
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
        assert!(parse_knowledge_slash_args("list").is_err());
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

    #[test]
    fn colon_sigil_dispatches_manual_tools_separately_from_slash_commands() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );

        app.text_area = create_text_area_with(":read_file src/main.rs");
        assert!(!app.submit_prompt());
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::RunManualTool { ref raw_input, include_in_context: false })
                if raw_input == "read_file src/main.rs"
        ));

        app.text_area = create_text_area_with("::read_file src/main.rs");
        assert!(!app.submit_prompt());
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::RunManualTool { ref raw_input, include_in_context: true })
                if raw_input == "read_file src/main.rs"
        ));

        // `#`, `//`, and `:)` pass through as normal prompts.
        for prose in ["#read_file src/main.rs", "// code comment", ":) hello"] {
            app.text_area = create_text_area_with(prose);
            assert!(!app.submit_prompt());
            assert!(
                matches!(
                    next_action_cmd(&mut cmd_rx),
                    Ok(EngineCommand::SendPrompt { ref prompt, .. }) if prompt == prose
                ),
                "expected normal SendPrompt for `{prose}`"
            );
        }

        // `/` on a tool name suggests the new `:` / `::` sigil.
        app.text_area = create_text_area_with("/read_file src/main.rs");
        assert!(!app.submit_prompt());
        assert!(next_action_cmd(&mut cmd_rx).is_err());
        assert!(
            app.messages
                .last()
                .is_some_and(|m| m.role == "error" && m.content.contains(":read_file"))
        );

        // `:` and `::` reject non-tool names with an error.
        app.text_area = create_text_area_with("::tools +git");
        assert!(!app.submit_prompt());
        assert!(next_action_cmd(&mut cmd_rx).is_err());
        assert!(
            app.messages
                .last()
                .is_some_and(|m| m.role == "error" && m.content.contains("Unknown tool 'tools'"))
        );

        // Unknown `/command` emits an error and clears the prompt.
        app.text_area = create_text_area_with("/not_a_real_cmd");
        assert!(!app.submit_prompt());
        assert!(next_action_cmd(&mut cmd_rx).is_err());
        assert!(app.is_prompt_empty());
        assert!(
            app.messages
                .last()
                .is_some_and(|m| m.role == "error" && m.content.contains("/not_a_real_cmd"))
        );

        // Bare `/`, `:`, and `::` do not submit to the model.
        for bare in ["/", ":", "::"] {
            app.text_area = create_text_area_with(bare);
            assert!(!app.submit_prompt());
            assert!(
                next_action_cmd(&mut cmd_rx).is_err(),
                "bare `{bare}` must not emit an engine command"
            );
        }
    }

    #[test]
    fn slash_commands_and_colon_tools_never_collide_on_knowledge_memory_plan() {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );

        // `/knowledge` purely manages hooks; `:knowledge` / `::knowledge` invoke the tool.
        app.text_area = create_text_area_with("/knowledge");
        app.submit_prompt();
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::ManageKnowledge(
                SessionKnowledgeAction::Status
            ))
        ));

        for (cmd, expected_action, expected_ctx) in [
            (":knowledge list", "list", false),
            (":knowledge query fts5", "query", false),
            ("::knowledge query fts5", "query", true),
            (":knowledge:get 123", "get", false),
        ] {
            app.text_area = create_text_area_with(cmd);
            app.submit_prompt();
            let Ok(EngineCommand::RunManualTool {
                raw_input,
                include_in_context,
            }) = next_action_cmd(&mut cmd_rx)
            else {
                panic!("expected RunManualTool for {cmd}");
            };
            assert_eq!(include_in_context, expected_ctx);
            let (call, _) = crate::tools::parse_manual_tool_call(&raw_input)
                .unwrap_or_else(|e| panic!("failed to parse `{cmd}`: {e}"));
            assert_eq!(call.function.arguments["action"], expected_action);
        }

        // `/memory` purely controls app persistent memory; `:memory` / `::memory` invoke the tool.
        app.text_area = create_text_area_with("/memory");
        app.submit_prompt();
        assert_eq!(app.modal, ActiveModal::Memory);
        assert!(next_action_cmd(&mut cmd_rx).is_err());

        for cmd in [
            "/memory Set default editor to helix",
            "/memory Read the README first",
            "/memory ADD Uses Fish shell",
        ] {
            app.text_area = create_text_area_with(cmd);
            app.submit_prompt();
            assert!(
                matches!(
                    next_action_cmd(&mut cmd_rx),
                    Ok(EngineCommand::SetMemory(_))
                ),
                "expected SetMemory for `{cmd}`"
            );
        }

        for (cmd, expected_action, expected_ctx) in [
            (":memory list", "list", false),
            (":memory remove 1", "remove", false),
            (":memory:set only fact", "set", false),
            ("::memory list", "list", true),
        ] {
            app.text_area = create_text_area_with(cmd);
            app.submit_prompt();
            let Ok(EngineCommand::RunManualTool {
                raw_input,
                include_in_context,
            }) = next_action_cmd(&mut cmd_rx)
            else {
                panic!("expected RunManualTool for {cmd}");
            };
            assert_eq!(include_in_context, expected_ctx);
            let (call, _) = crate::tools::parse_manual_tool_call(&raw_input)
                .unwrap_or_else(|e| panic!("failed to parse `{cmd}`: {e}"));
            assert_eq!(call.function.arguments["action"], expected_action);
        }

        // `/plan` shows/imports plan; `:plan` runs plan CRUD directly.
        app.text_area = create_text_area_with("/plan");
        app.submit_prompt();
        assert!(matches!(
            next_action_cmd(&mut cmd_rx),
            Ok(EngineCommand::RunManualTool { ref raw_input, include_in_context: false })
                if raw_input == "plan list"
        ));

        for cmd in ["/plan todo.md --replace", "/plan import todo.md --replace"] {
            app.text_area = create_text_area_with(cmd);
            app.submit_prompt();
            assert!(
                matches!(
                    next_action_cmd(&mut cmd_rx),
                    Ok(EngineCommand::ImportPlan { replace: true, .. })
                ),
                "expected ImportPlan for {cmd}"
            );
        }

        for (cmd, expected_action) in [
            (":plan list", "list"),
            (":plan add \"step\"", "add"),
            (":plan remove 1", "remove"),
            (":plan update 1 \"renamed\"", "update"),
            (":plan clear", "clear"),
            (":plan:clear", "clear"),
        ] {
            app.text_area = create_text_area_with(cmd);
            app.submit_prompt();
            let Ok(EngineCommand::RunManualTool {
                raw_input,
                include_in_context: false,
            }) = next_action_cmd(&mut cmd_rx)
            else {
                panic!("expected RunManualTool for {cmd}");
            };
            let (call, _) = crate::tools::parse_manual_tool_call(&raw_input)
                .unwrap_or_else(|e| panic!("failed to parse `{cmd}`: {e}"));
            assert_eq!(
                call.function.arguments["action"], expected_action,
                "wrong parsed action for `{cmd}`"
            );
        }
    }

    #[test]
    fn colon_and_slash_prefix_parsers_validate_cleanly() {
        assert_eq!(
            crate::tools::parse_colon_tool_prefix(":read_file a.rs"),
            Some((false, "read_file a.rs"))
        );
        assert_eq!(
            crate::tools::parse_colon_tool_prefix("::read_file a.rs"),
            Some((true, "read_file a.rs"))
        );
        assert_eq!(crate::tools::parse_colon_tool_prefix(":::heading"), None);
        assert_eq!(crate::tools::parse_colon_tool_prefix(": prose"), None);
        assert_eq!(crate::tools::parse_colon_tool_prefix(":) happy"), None);

        assert_eq!(
            parse_slash_command_prefix("/state config"),
            Some("state config")
        );
        assert_eq!(parse_slash_command_prefix("// comment"), None);
        assert_eq!(parse_slash_command_prefix("/ prose"), None);
    }

    #[test]
    fn videos_slash_command_lists_session_videos_and_validates_handles() {
        use crate::video_registry::{VideoAttachment, VideoKind, VideoMetadata};
        use std::path::PathBuf;

        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "qwen3.8:27b".into(),
            crate::config::Config::default(),
            cmd_tx,
        );

        // Command registry includes `/videos`.
        assert_eq!(
            SlashCommand::from_name("videos"),
            Some(SlashCommand::Videos)
        );

        // Empty session prints helpful hint.
        app.text_area = create_text_area_with("/videos");
        app.submit_prompt();
        let msg = app.messages.last().unwrap();
        assert_eq!(msg.role, "local");
        assert!(msg.content.contains("No videos tracked"), "{}", msg.content);

        // Populated session lists handles, lineage, queued badge, metadata, and `video:` paths.
        app.video_attachments = vec![
            VideoAttachment {
                id: 1,
                path: PathBuf::from("/tmp/raw.mp4"),
                name: "raw.mp4".into(),
                kind: VideoKind::Attached,
                parent_id: None,
                meta: VideoMetadata {
                    width: Some(1920),
                    height: Some(1080),
                    fps: Some(29.97),
                    duration: Some(4.2),
                    ..Default::default()
                },
                queued_for_prompt: true,
                sent: false,
            },
            VideoAttachment {
                id: 2,
                path: PathBuf::from("/tmp/raw_24fps.mp4"),
                name: "raw_24fps.mp4".into(),
                kind: VideoKind::Edited,
                parent_id: Some(1),
                meta: VideoMetadata {
                    width: Some(1920),
                    height: Some(1080),
                    fps: Some(24.0),
                    duration: Some(4.2),
                    ..Default::default()
                },
                queued_for_prompt: false,
                sent: true,
            },
        ];

        app.text_area = create_text_area_with("/videos");
        app.submit_prompt();
        let list_msg = app.messages.last().unwrap();
        assert_eq!(list_msg.role, "local");
        assert!(
            list_msg.content.contains("Session videos (2)"),
            "{}",
            list_msg.content
        );
        assert!(
            list_msg
                .content
                .contains("v#1 [attached] [queued] raw.mp4 (1920x1080, 29.97fps, 4.20s)"),
            "{}",
            list_msg.content
        );
        assert!(
            list_msg
                .content
                .contains("v#2 [edited] raw_24fps.mp4 ← v#1 (1920x1080, 24.00fps, 4.20s)"),
            "{}",
            list_msg.content
        );
        assert!(
            list_msg.content.contains("video: /tmp/raw_24fps.mp4"),
            "{}",
            list_msg.content
        );

        // Unknown handle / bad syntax produce clean local errors.
        app.text_area = create_text_area_with("/videos v#99");
        app.submit_prompt();
        assert_eq!(app.messages.last().unwrap().role, "error");
        assert!(app.messages.last().unwrap().content.contains("v#99"));

        app.text_area = create_text_area_with("/videos bogus");
        app.submit_prompt();
        assert_eq!(app.messages.last().unwrap().role, "error");
        assert!(
            app.messages
                .last()
                .unwrap()
                .content
                .contains("Usage: /videos")
        );
    }

    #[test]
    fn audio_slash_command_lists_session_audio_and_validates_handles() {
        use crate::audio_registry::{AudioAttachment, AudioKind, AudioMetadata};
        use std::path::PathBuf;

        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "qwen3.8:27b".into(),
            crate::config::Config::default(),
            cmd_tx,
        );

        assert_eq!(SlashCommand::from_name("audio"), Some(SlashCommand::Audio));

        app.text_area = create_text_area_with("/audio");
        app.submit_prompt();
        let msg = app.messages.last().unwrap();
        assert_eq!(msg.role, "local");
        assert!(
            msg.content.contains("No audio files tracked"),
            "{}",
            msg.content
        );

        app.audio_attachments = vec![
            AudioAttachment {
                id: 1,
                path: PathBuf::from("/tmp/demo.wav"),
                name: "demo.wav".into(),
                kind: AudioKind::Attached,
                parent_id: None,
                meta: AudioMetadata {
                    duration: Some(12.5),
                    sample_rate: Some(48_000),
                    channels: Some(2),
                    codec: Some("pcm_s16le".into()),
                    bit_rate: None,
                },
                queued_for_prompt: true,
                sent: false,
            },
            AudioAttachment {
                id: 2,
                path: PathBuf::from("/tmp/cover.flac"),
                name: "cover.flac".into(),
                kind: AudioKind::Generated,
                parent_id: Some(1),
                meta: AudioMetadata {
                    duration: Some(30.0),
                    sample_rate: Some(48_000),
                    channels: Some(2),
                    codec: Some("flac".into()),
                    bit_rate: None,
                },
                queued_for_prompt: false,
                sent: true,
            },
        ];

        app.text_area = create_text_area_with("/audio");
        app.submit_prompt();
        let list_msg = app.messages.last().unwrap();
        assert_eq!(list_msg.role, "local");
        assert!(
            list_msg.content.contains("Session audio (2)"),
            "{}",
            list_msg.content
        );
        assert!(
            list_msg
                .content
                .contains("a#1 [attached] [queued] demo.wav (pcm_s16le, 48kHz, stereo, 12.50s)"),
            "{}",
            list_msg.content
        );
        assert!(
            list_msg
                .content
                .contains("a#2 [generated] cover.flac ← a#1 (flac, 48kHz, stereo, 30.00s)"),
            "{}",
            list_msg.content
        );
        assert!(
            list_msg.content.contains("audio: /tmp/cover.flac"),
            "{}",
            list_msg.content
        );

        app.text_area = create_text_area_with("/audio a#99");
        app.submit_prompt();
        assert_eq!(app.messages.last().unwrap().role, "error");
        assert!(app.messages.last().unwrap().content.contains("a#99"));

        app.text_area = create_text_area_with("/audio bogus");
        app.submit_prompt();
        assert_eq!(app.messages.last().unwrap().role, "error");
        assert!(
            app.messages
                .last()
                .unwrap()
                .content
                .contains("Usage: /audio")
        );
    }

    #[test]
    fn voice_slash_command_updates_submit_lang_and_handles_events() {
        assert_eq!(SlashCommand::from_name("voice"), Some(SlashCommand::Voice));

        let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = TuiApp::new(
            "test-model".into(),
            crate::config::Config::default(),
            cmd_tx,
        );
        assert_eq!(app.voice_state, crate::voice::VoiceState::Off);
        assert!(app.voice_status_badge().is_none());

        app.text_area = create_text_area_with("/voice submit on");
        app.submit_prompt();
        assert!(app.voice_submit);
        assert!(app.messages.last().unwrap().content.contains("ON"));

        app.text_area = create_text_area_with("/voice submit off");
        app.submit_prompt();
        assert!(!app.voice_submit);
        assert!(app.messages.last().unwrap().content.contains("OFF"));

        app.text_area = create_text_area_with("/voice lang auto");
        app.submit_prompt();
        assert_eq!(app.voice_language, "auto");
        assert!(app.messages.last().unwrap().content.contains("auto"));

        // Voice events update state badge and inject transcripts into the prompt box.
        app.handle_voice_event(crate::voice::VoiceEvent::StateChanged(
            crate::voice::VoiceState::Speaking,
        ));
        assert_eq!(app.voice_state, crate::voice::VoiceState::Speaking);
        let (badge, _) = app.voice_status_badge().unwrap();
        assert!(badge.contains("speaking"), "got: {badge}");

        app.handle_voice_event(crate::voice::VoiceEvent::Transcript {
            text: "check voice integration".into(),
            submit: false,
        });
        assert_eq!(app.text_area.lines().join("\n"), "check voice integration");

        // Error resets state to Off and logs an error message.
        app.handle_voice_event(crate::voice::VoiceEvent::Error("server down".into()));
        assert_eq!(app.voice_state, crate::voice::VoiceState::Off);
        assert_eq!(app.messages.last().unwrap().role, "error");
        assert!(app.messages.last().unwrap().content.contains("server down"));

        app.text_area = create_text_area_with("/voice bogus");
        app.submit_prompt();
        assert_eq!(app.messages.last().unwrap().role, "error");
        assert!(
            app.messages
                .last()
                .unwrap()
                .content
                .contains("Usage: /voice")
        );
    }
}
