use super::{
    CoreEngine, EngineEvent, PlanSource, PlanTaskItem, PlanUpdateKind, SessionKnowledgeAction,
    SessionToolsAction, spawn_and_flatten,
};
use crate::config::{self, Config, Memory};
use crate::session::ChatMessage;
use crate::tools::{self, ToolMeta};
use std::fmt::Write as _;
use tracing::{error, info};

enum KnowledgeTarget {
    Archon,
    Tool(String),
}

/// Reads the Markdown plan text from the chosen source (a file on disk or the
/// system clipboard), returning the text plus a human-readable label for status
/// messages. For files, `~` is expanded and relative paths are resolved against
/// the workspace root (mirroring how tool paths are resolved).
fn load_plan_markdown(source: &PlanSource, cfg: &Config) -> Result<(String, String), String> {
    match source {
        PlanSource::File(path) => {
            let expanded = config::expand_tilde(&path.to_string_lossy());
            let resolved = if expanded.is_absolute() {
                expanded
            } else {
                match crate::tools::workspace_root_from_config(cfg) {
                    Ok(root) => root.join(&expanded),
                    Err(_) => expanded,
                }
            };
            match std::fs::read_to_string(&resolved) {
                Ok(m) => Ok((m, format!("'{}'", resolved.display()))),
                Err(e) => Err(format!(
                    "Failed to read plan file '{}': {e}",
                    resolved.display()
                )),
            }
        }
        PlanSource::Clipboard => match crate::attachments::read_text_from_clipboard() {
            Ok(text) => Ok((text, "the clipboard".to_string())),
            Err(e) => Err(format!("Failed to read plan from clipboard: {e}")),
        },
    }
}

impl CoreEngine {
    fn format_session_tools_summary(&self) -> String {
        let active_skill = self.active_turn_skill();
        let ts = tools::TurnToolSet::new(&self.config, &self.session.tools, active_skill);
        let loaded = ts.active();
        let deferred = ts.deferred();
        let disabled: Vec<&str> = tools::ALL_TOOL_NAMES
            .iter()
            .copied()
            .filter(|&name| {
                !tools::is_tool_enabled_for_turn(
                    name,
                    &self.config,
                    &self.session.tools,
                    active_skill,
                )
            })
            .collect();

        let format_list = |items: &[String]| -> String {
            if items.is_empty() {
                "(none)".to_string()
            } else {
                items.join(", ")
            }
        };
        let disabled_owned: Vec<String> = disabled.into_iter().map(String::from).collect();
        let groups = tools::all_group_names(&self.config.tool_groups);

        let mut out = String::new();
        let _ = writeln!(out, "Loaded ({}): {}", loaded.len(), format_list(&loaded));
        let _ = writeln!(
            out,
            "Deferred ({}): {}",
            deferred.len(),
            format_list(&deferred)
        );
        let _ = writeln!(
            out,
            "Disabled ({}): {}",
            disabled_owned.len(),
            format_list(&disabled_owned)
        );
        let _ = write!(out, "Groups: {}", groups.join(", "));
        out
    }

    fn expand_tool_spec(&self, specs: &[String]) -> Result<Vec<String>, String> {
        tools::expand_tool_spec_checked(specs, &self.config.tool_groups).map_err(|unknown| {
            format!(
                "Unknown tool/group(s): {}. {}",
                unknown.join(", "),
                tools::format_valid_tools_and_groups(&self.config.tool_groups)
            )
        })
    }

    pub(super) async fn handle_manage_session_tools(&mut self, action: SessionToolsAction) {
        // State-changing actions (reset, +/-) must be visible to the model so it
        // knows which tools are active vs deferred on the next turn.
        let include_in_context = !matches!(action, SessionToolsAction::List);
        let report = match action {
            SessionToolsAction::List => self.format_session_tools_summary(),
            SessionToolsAction::Reset => {
                let was_loaded = self.session.tools.loaded.clone();
                self.session.tools.reset();
                let _ = self
                    .tx
                    .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
                if was_loaded.is_empty() {
                    format!(
                        "Reset session tool overrides back to core_tools.\n\n{}",
                        self.format_session_tools_summary()
                    )
                } else {
                    format!(
                        "Reset session tools. Previously loaded tool(s) ({}) are no longer active — call `load_tools` to re-activate deferred tools if needed.\n\n{}",
                        was_loaded.join(", "),
                        self.format_session_tools_summary()
                    )
                }
            }
            SessionToolsAction::Update { add, remove } => {
                let expanded_add = match self.expand_tool_spec(&add) {
                    Ok(list) => list,
                    Err(e) => {
                        self.emit_error(e).await;
                        return;
                    }
                };
                let expanded_remove = match self.expand_tool_spec(&remove) {
                    Ok(list) => list,
                    Err(e) => {
                        self.emit_error(e).await;
                        return;
                    }
                };

                // Capture which tools are already active before this change so we
                // can identify genuinely new ones for brief surfacing.
                let was_active: std::collections::HashSet<String> = tools::TurnToolSet::new(
                    &self.config,
                    &self.session.tools,
                    self.active_turn_skill(),
                )
                .active()
                .into_iter()
                .collect();

                if !expanded_add.is_empty() {
                    self.session.tools.enable_tools(&expanded_add, &self.config);
                }
                if !expanded_remove.is_empty() {
                    self.session.tools.disable_tools(&expanded_remove);
                }
                let _ = self
                    .tx
                    .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));

                // Surface working-knowledge briefs for newly active tools using
                // the same shared helper as `load_tools` so the model has
                // playbooks in context before its first tool call. Exclude any
                // tools that were removed in the same command or remain hidden
                // by an active skill.
                let mut seen_new = std::collections::HashSet::new();
                let newly_enabled: Vec<String> = expanded_add
                    .iter()
                    .filter(|name| {
                        !was_active.contains(name.as_str())
                            && tools::is_tool_enabled_for_turn(
                                name,
                                &self.config,
                                &self.session.tools,
                                self.active_turn_skill(),
                            )
                            && seen_new.insert(name.as_str())
                    })
                    .cloned()
                    .collect();
                let mut surfaced_brief_text = String::new();
                if !newly_enabled.is_empty()
                    && tools::is_tool_enabled_for_turn(
                        tools::knowledge::Tool::NAME,
                        &self.config,
                        &self.session.tools,
                        self.active_turn_skill(),
                    )
                {
                    self.ensure_prompt_playbooks_recorded();
                    let settings = self.config.knowledge.clone();
                    let max_output = self.active_max_tool_output_size;
                    let already_inlined = self.session.injected_knowledge_sources.clone();
                    if let Ok(briefs) = tokio::task::spawn_blocking(move || {
                        tools::knowledge::surface_briefs_for_loaded_tools(
                            &settings,
                            &newly_enabled,
                            Some(max_output),
                            max_output,
                            &already_inlined,
                        )
                    })
                    .await
                    {
                        self.record_surfaced_tool_briefs(&briefs);
                        surfaced_brief_text = briefs.text;
                    }
                }

                let mut notes = Vec::new();
                if !expanded_add.is_empty() {
                    notes.push(format!("Loaded/enabled: {}", expanded_add.join(", ")));
                    if let Some(skill_name) = self.active_turn_skill() {
                        let blocked_by_skill: Vec<&str> = expanded_add
                            .iter()
                            .map(String::as_str)
                            .filter(|&name| {
                                !expanded_remove.iter().any(|r| r == name)
                                    && !tools::is_tool_enabled_for_turn(
                                        name,
                                        &self.config,
                                        &self.session.tools,
                                        Some(skill_name),
                                    )
                            })
                            .collect();
                        if !blocked_by_skill.is_empty() {
                            notes.push(format!(
                                "Note: still hidden by active skill '@{skill_name}': {}",
                                blocked_by_skill.join(", ")
                            ));
                        }
                    }
                }
                if !expanded_remove.is_empty() {
                    notes.push(format!("Unloaded/disabled: {}", expanded_remove.join(", ")));
                }
                if notes.is_empty() {
                    format!(
                        "No tool changes applied.\n\n{}",
                        self.format_session_tools_summary()
                    )
                } else {
                    let mut report = format!(
                        "{}\n\n{}",
                        notes.join("\n"),
                        self.format_session_tools_summary()
                    );
                    if !surfaced_brief_text.is_empty() {
                        report.push_str("\n\n");
                        report.push_str(&surfaced_brief_text);
                    }
                    report
                }
            }
        };

        self.session.messages.push(ChatMessage {
            include_in_context,
            tool_name: Some("/tools".into()),
            ..ChatMessage::new("local", report)
        });
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    fn resolve_knowledge_target(raw: &str) -> Result<KnowledgeTarget, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Tool name cannot be empty.".to_string());
        }
        if trimmed.eq_ignore_ascii_case(config::ARCHON_KNOWLEDGE_COLLECTION) {
            return Ok(KnowledgeTarget::Archon);
        }
        if trimmed.eq_ignore_ascii_case(<tools::knowledge::Tool as tools::ToolMeta>::NAME)
            || trimmed.eq_ignore_ascii_case(tools::LOAD_TOOLS_NAME)
        {
            return Err(format!(
                "Tool '{trimmed}' cannot have per-tool working knowledge bindings."
            ));
        }
        tools::ALL_TOOL_NAMES
            .iter()
            .find(|&&name| name.eq_ignore_ascii_case(trimmed))
            .map(|&canonical| KnowledgeTarget::Tool(canonical.to_string()))
            .ok_or_else(|| {
                format!(
                    "Unknown tool '{trimmed}'. Available targets: {}, {}.",
                    config::ARCHON_KNOWLEDGE_COLLECTION,
                    tools::ALL_TOOL_NAMES.join(", ")
                )
            })
    }

    async fn format_knowledge_status(&self) -> String {
        let settings = self.config.knowledge.clone();
        let summaries = tokio::task::spawn_blocking(move || {
            tools::knowledge::load_collection_summaries(&settings)
        })
        .await
        .unwrap_or_default();

        let master = if self.config.knowledge.tool_knowledge {
            "ENABLED (all tools by default)"
        } else {
            "DISABLED"
        };
        let mut out = format!("Tool working knowledge: {master}\n");

        let archon_cfg = &self.config.knowledge.archon;
        if archon_cfg.enabled {
            let cols = archon_cfg.resolved_collections();
            let write_col = archon_cfg.resolved_write_collection();
            let mut hooks = Vec::new();
            if archon_cfg.inline_pinned {
                hooks.push("inline-pinned");
            }
            if archon_cfg.include_title_index {
                hooks.push("title-index");
            }
            if archon_cfg.lookup_on_error {
                hooks.push("error");
            }
            let hooks_str = if hooks.is_empty() {
                "none".to_string()
            } else {
                hooks.join(", ")
            };
            let state_note = if self.config.knowledge.tool_knowledge {
                match self.config.archon_knowledge.as_ref() {
                    Some(snap) => format!(
                        "; loaded: {} pinned, {} indexed",
                        snap.pinned.len(),
                        snap.total_titles
                    ),
                    None => "; no entries yet".to_string(),
                }
            } else {
                " [paused — run `/knowledge on` to activate]".to_string()
            };
            let _ = writeln!(
                out,
                "Archon general knowledge: {} (write: {write_col}; hooks: {hooks_str}{state_note})",
                cols.join(", ")
            );
        } else {
            out.push_str(
                "Archon general knowledge: DISABLED (run `/knowledge +archon` to enable)\n",
            );
        }

        let active_skill_cols = crate::skills::active_skill_knowledge_collections(
            &self.config,
            self.active_turn_skill(),
        );
        if !active_skill_cols.is_empty()
            && let Some(skill_name) = self.active_turn_skill()
        {
            let _ = writeln!(
                out,
                "Active skill (@{skill_name}) collections: {}",
                active_skill_cols.join(", ")
            );
        }

        let indexed_collections: std::collections::HashSet<&str> =
            summaries.iter().map(|s| s.collection.as_str()).collect();
        let mut active_bindings = Vec::new();
        let mut disabled_bindings = Vec::new();
        for &tool_name in tools::ALL_TOOL_NAMES {
            if tool_name.eq_ignore_ascii_case(<tools::knowledge::Tool as tools::ToolMeta>::NAME)
                || tool_name.eq_ignore_ascii_case(tools::LOAD_TOOLS_NAME)
            {
                continue;
            }
            if let Some(cfg) = self.config.knowledge.configured_tool_entry(tool_name) {
                if cfg.enabled {
                    let cols = cfg.resolved_collections(tool_name);
                    let write_col = cfg.resolved_write_collection(tool_name);
                    let mut hooks = Vec::new();
                    if cfg.brief_on_load {
                        hooks.push("brief-load".to_string());
                    }
                    if cfg.brief_on_use {
                        hooks.push("brief-use".to_string());
                    }
                    if cfg.inline_pinned && (cfg.brief_on_load || cfg.brief_on_use) {
                        hooks.push("inline-pinned".to_string());
                    }
                    if cfg.lookup_on_error {
                        hooks.push("error".to_string());
                    }
                    if cfg.lookup_on_use {
                        hooks.push("arg-lookup".to_string());
                    }
                    if cfg.nudge_on_recovery {
                        hooks.push("nudge-recovery".to_string());
                    }
                    if cfg.nudge_on_use {
                        let after = cfg.effective_nudge_on_use_after();
                        if after > 1 {
                            hooks.push(format!("nudge-use(>={after})"));
                        } else {
                            hooks.push("nudge-use".to_string());
                        }
                    }
                    let hooks_str = if hooks.is_empty() {
                        "none".to_string()
                    } else {
                        hooks.join(", ")
                    };
                    active_bindings.push(format!(
                        "- {tool_name} -> {} (write: {write_col}; hooks: {hooks_str})",
                        cols.join(", ")
                    ));
                } else {
                    disabled_bindings.push(tool_name);
                }
            } else if indexed_collections.contains(tool_name) {
                let default_hooks = if tools::tool_nudge_on_recovery_by_default(tool_name) {
                    "brief-load, inline-pinned, error, nudge-recovery"
                } else {
                    "brief-load, inline-pinned, error"
                };
                active_bindings.push(format!(
                    "- {tool_name} -> {tool_name} (default; hooks: {default_hooks})"
                ));
            }
        }

        if !self.config.knowledge.tool_knowledge && !active_bindings.is_empty() {
            out.push_str("\nBound tools (paused — run `/knowledge on` to activate):\n");
        } else {
            out.push_str("\nBound tools:\n");
        }
        if active_bindings.is_empty() {
            out.push_str("  (all built-in tools bind automatically once a matching collection exists; customize with `/knowledge +<tool>[=col1,col2]` or opt out with `/knowledge -<tool>`)\n");
        } else {
            for line in &active_bindings {
                let _ = writeln!(out, "  {line}");
            }
        }
        if !disabled_bindings.is_empty() {
            let _ = writeln!(out, "Disabled tools: {}", disabled_bindings.join(", "));
        }

        out.push_str("\nIndexed collections:\n");
        if summaries.is_empty() {
            out.push_str("  (none)");
        } else {
            for s in &summaries {
                let src_w = if s.source_count == 1 {
                    "source"
                } else {
                    "sources"
                };
                let chk_w = if s.chunk_count == 1 {
                    "chunk"
                } else {
                    "chunks"
                };
                let _ = writeln!(
                    out,
                    "  - [{}] {} {src_w}, {} {chk_w}",
                    s.collection, s.source_count, s.chunk_count
                );
            }
        }
        out.trim_end().to_string()
    }

    pub(super) async fn handle_manage_knowledge(&mut self, action: SessionKnowledgeAction) {
        let mut affects_prompt = false;
        let report = match action {
            SessionKnowledgeAction::Status => self.format_knowledge_status().await,
            SessionKnowledgeAction::SetMaster(enabled) => {
                self.config.knowledge.tool_knowledge = enabled;
                if !enabled {
                    self.session.clear_tool_knowledge_state();
                }
                self.refresh_knowledge_collections().await;
                affects_prompt = true;
                let state = if enabled { "ENABLED" } else { "DISABLED" };
                format!(
                    "Tool working knowledge {state} for this session.\n\n{}",
                    self.format_knowledge_status().await
                )
            }
            SessionKnowledgeAction::UpdateTools { enable, disable } => {
                let mut resolved_enable = Vec::new();
                for (raw_target, cols) in enable {
                    match Self::resolve_knowledge_target(&raw_target) {
                        Ok(target) => {
                            let clean_cols: Vec<String> = cols
                                .into_iter()
                                .map(|c| c.trim().to_string())
                                .filter(|c| !c.is_empty())
                                .collect();
                            resolved_enable.push((target, clean_cols));
                        }
                        Err(e) => {
                            self.emit_error(e).await;
                            return;
                        }
                    }
                }
                let mut resolved_disable = Vec::new();
                for raw_target in disable {
                    match Self::resolve_knowledge_target(&raw_target) {
                        Ok(target) => resolved_disable.push(target),
                        Err(e) => {
                            self.emit_error(e).await;
                            return;
                        }
                    }
                }

                let mut notes = Vec::new();
                for (target, cols) in resolved_enable {
                    match target {
                        KnowledgeTarget::Archon => {
                            self.config.knowledge.archon.enabled = true;
                            if !cols.is_empty() {
                                self.config.knowledge.archon.collections = cols;
                                self.config.knowledge.archon.write_collection = None;
                            }
                            let effective = self.config.knowledge.archon.resolved_collections();
                            self.session.injected_knowledge_sources.clear();
                            let pause_note = if self.config.knowledge.tool_knowledge {
                                ""
                            } else {
                                " (paused — run `/knowledge on` to activate)"
                            };
                            notes.push(format!(
                                "Enabled general working knowledge for `archon` -> {}{pause_note}",
                                effective.join(", ")
                            ));
                        }
                        KnowledgeTarget::Tool(tool_name) => {
                            // Remove any non-canonical mixed-case duplicate so the canonical key wins.
                            let existing_case = self
                                .config
                                .knowledge
                                .tools
                                .iter()
                                .find(|(k, _)| {
                                    k.eq_ignore_ascii_case(&tool_name) && k.as_str() != tool_name
                                })
                                .map(|(k, v)| (k.clone(), v.clone()));
                            if let Some((old_key, old_cfg)) = existing_case {
                                self.config.knowledge.tools.remove(&old_key);
                                self.config
                                    .knowledge
                                    .tools
                                    .entry(tool_name.clone())
                                    .or_insert(old_cfg);
                            }
                            let entry = self
                                .config
                                .knowledge
                                .tools
                                .entry(tool_name.clone())
                                .or_default();
                            entry.enabled = true;
                            if !cols.is_empty() {
                                entry.collections = cols;
                                entry.write_collection = None;
                            }
                            let effective = entry.resolved_collections(&tool_name);
                            self.session.clear_tool_knowledge_state_for(&tool_name);
                            let pause_note = if self.config.knowledge.tool_knowledge {
                                ""
                            } else {
                                " (paused — run `/knowledge on` to activate)"
                            };
                            notes.push(format!(
                                "Enabled working knowledge for `{tool_name}` -> {}{pause_note}",
                                effective.join(", ")
                            ));
                        }
                    }
                }
                for target in resolved_disable {
                    match target {
                        KnowledgeTarget::Archon => {
                            self.config.knowledge.archon.enabled = false;
                            self.session.injected_knowledge_sources.clear();
                            notes.push(
                                "Disabled general working knowledge for `archon`".to_string(),
                            );
                        }
                        KnowledgeTarget::Tool(tool_name) => {
                            self.config.knowledge.tools.retain(|k, _| {
                                !k.eq_ignore_ascii_case(&tool_name) || k == &tool_name
                            });
                            let entry = self
                                .config
                                .knowledge
                                .tools
                                .entry(tool_name.clone())
                                .or_default();
                            entry.enabled = false;
                            self.session.clear_tool_knowledge_state_for(&tool_name);
                            notes.push(format!("Disabled working knowledge for `{tool_name}`"));
                        }
                    }
                }

                self.refresh_knowledge_collections().await;
                affects_prompt = true;
                format!(
                    "{}\n\n{}",
                    notes.join("\n"),
                    self.format_knowledge_status().await
                )
            }
            SessionKnowledgeAction::Reload => {
                self.refresh_knowledge_collections().await;
                self.session.briefed_knowledge_tools.clear();
                self.session.injected_knowledge_sources.clear();
                self.session.surfaced_knowledge_chunks.clear();
                affects_prompt = true;
                let count = self.config.knowledge_collections.len();
                let word = if count == 1 {
                    "collection"
                } else {
                    "collections"
                };
                format!(
                    "Refreshed knowledge prompt catalog ({count} {word}).\n\n{}",
                    self.format_knowledge_status().await
                )
            }
            SessionKnowledgeAction::Reset => {
                self.config.knowledge = self.default_knowledge.clone();
                self.session.clear_tool_knowledge_state();
                self.sync_active_tool_playbook_budget();
                self.refresh_knowledge_collections().await;
                affects_prompt = true;
                format!(
                    "Reset session working-knowledge overrides to config defaults.\n\n{}",
                    self.format_knowledge_status().await
                )
            }
        };

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/knowledge".into()),
            ..ChatMessage::new("local", report)
        });
        self.emit_chat();
        if affects_prompt {
            self.emit_estimated_token_usage();
        }
    }

    pub(super) async fn handle_set_auto_approve_all(&mut self, enabled: bool) {
        info!("Setting auto-approve-all to {enabled}");
        self.config.app.auto_approve_all = enabled;
    }

    pub(super) async fn handle_set_memory(&mut self, memory: Memory) {
        info!(
            "Updating Memory (enabled: {}, items: {})",
            memory.enabled,
            memory.items.len()
        );
        let mem_to_save = memory.clone();
        let save_res = spawn_and_flatten(move || config::save_memory(&mem_to_save)).await;

        match save_res {
            Ok(()) => {
                let reloaded = config::load_memory();
                self.config.memory = reloaded.clone();
                let _ = self.tx.send(EngineEvent::MemoryUpdated(reloaded));
            }
            Err(e) => {
                error!("Failed to persist Memory: {e}");
                self.config.memory = memory;
            }
        }
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_import_plan(&mut self, source: PlanSource, replace: bool) {
        if self.is_busy() {
            self.emit_error("Cannot import a plan while a turn is in progress.")
                .await;
            return;
        }

        // Obtain the Markdown text from the chosen source (a file on disk or the
        // system clipboard), along with a human-readable label for status messages.
        let (markdown, label) = match load_plan_markdown(&source, &self.config) {
            Ok(v) => v,
            Err(msg) => {
                self.emit_error(msg).await;
                return;
            }
        };

        let parsed = tools::plan::parse_markdown_plan(&markdown);
        if parsed.is_empty() {
            self.emit_error(format!(
                "No plan tasks found in {label} (expected a Markdown task list, a bulleted/numbered list, or ##/### headings)."
            ))
            .await;
            return;
        }

        let task_count = parsed.len();
        info!("Importing {task_count} plan task(s) from {label}");

        // Build a tool context scoped to the current session so the imported
        // tasks land in exactly the same place a model `plan` call would.
        let ctx = tools::ToolContext {
            root: crate::tools::workspace_root_from_config(&self.config)
                .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default()),
            max_output_size: self.active_max_tool_output_size,
            active_skill: None,
            session_id: Some(self.session.id.clone()),
            session_tools: self.session.tools.clone(),
            config: self.config.clone(),
            attachments: None,
            bg_tasks: None,
        };

        // Serialize the import as a `plan` add tool call so it enters model
        // context exactly like a model-initiated `plan` add. The ephemeral
        // `<plan>` block only surfaces the current task, so this is how the
        // model learns that a plan was just added and sees the full list.
        let plan_arguments = serde_json::json!({
            "action": "add",
            "tasks": parsed.iter().map(|t| {
                let mut obj = serde_json::Map::new();
                obj.insert("title".into(), serde_json::Value::String(t.title.clone()));
                if !t.notes.trim().is_empty() {
                    obj.insert("notes".into(), serde_json::Value::String(t.notes.clone()));
                }
                serde_json::Value::Object(obj)
            }).collect::<Vec<_>>(),
        });

        let cfg_for_list = self.config.clone();
        let sid_for_list = self.session.id.clone();
        let res = spawn_and_flatten(move || {
            if replace {
                <tools::plan::Tool as tools::BlockingTool>::execute(
                    tools::plan::PlanArgs {
                        action: tools::tasks::Action::Clear,
                        id: None,
                        title: None,
                        tasks: vec![],
                        notes: None,
                    },
                    &ctx,
                )?;
            }
            let out = <tools::plan::Tool as tools::BlockingTool>::execute(
                tools::plan::PlanArgs {
                    action: tools::tasks::Action::Add,
                    id: None,
                    title: None,
                    tasks: parsed,
                    notes: None,
                },
                &ctx,
            )?;
            let plan_tasks: Vec<PlanTaskItem> =
                tools::plan::fetch_session_plan(&cfg_for_list, &sid_for_list)
                    .into_iter()
                    .map(PlanTaskItem::from)
                    .collect();
            Ok((out, plan_tasks))
        })
        .await;

        let (add_result, plan_tasks) = match res {
            Ok(r) => r,
            Err(e) => {
                self.emit_error(format!("Failed to import plan from {label}: {e}"))
                    .await;
                return;
            }
        };

        // Record the import as a `plan` add tool call + result so the model sees
        // the full task list in context (not just the current task from `<plan>`).
        self.session.messages.push(ChatMessage {
            tool_calls: Some(vec![tools::ToolCall {
                function: tools::ToolFunction {
                    name: "plan".into(),
                    arguments: plan_arguments,
                },
                thought_signature: None,
            }]),
            ..ChatMessage::new("assistant", "")
        });
        self.session
            .messages
            .push(ChatMessage::new_tool("plan", add_result, false, false));

        self.save_session_bg(Vec::new()).await;
        let _ = self.tx.send(EngineEvent::PlanUpdated {
            kind: PlanUpdateKind::Imported {
                source: label,
                replaced: replace,
                imported_count: task_count,
            },
            tasks: plan_tasks,
        });
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_toggle_preserve_on_compact(&mut self, msg_idx: usize) {
        if self.inflight.compact.pending_auto_compact.is_some() {
            self.emit_error("Cannot toggle preserve while auto-compaction is in progress.")
                .await;
            return;
        }
        let Some(msg) = self.session.messages.get_mut(msg_idx) else {
            self.emit_error("Message index out of range.").await;
            return;
        };
        if !msg.is_preservable() {
            self.emit_error(
                "Cannot preserve this message type (error/non-context messages are excluded).",
            )
            .await;
            return;
        }
        msg.preserve_on_compact = !msg.preserve_on_compact;
        let new_value = msg.preserve_on_compact;
        let role = msg.role.clone();
        info!(
            "Toggled preserve_on_compact on message #{} ({}): {}",
            msg_idx, role, new_value
        );
        self.save_session_bg(Vec::new()).await;
        // Emit a targeted update instead of full emit_chat() to avoid resetting
        // UI collapse/fold state or clearing an active stream.
        let _ = self.tx.send(EngineEvent::MessagePreserveUpdated {
            msg_idx,
            preserve_on_compact: new_value,
        });
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use tokio::sync::mpsc::unbounded_channel;

    fn test_config(tmp: &tempfile::TempDir) -> Config {
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg
    }

    fn plan_ctx(engine: &CoreEngine, root: std::path::PathBuf) -> tools::ToolContext {
        tools::ToolContext {
            root,
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(engine.session.id.clone()),
            session_tools: tools::SessionToolState::default(),
            config: engine.config.clone(),
            attachments: None,
            bg_tasks: None,
        }
    }

    fn model_add(
        engine: &CoreEngine,
        root: std::path::PathBuf,
        tasks: Vec<tools::plan::NewPlanTask>,
    ) {
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: None,
                tasks,
                notes: None,
            },
            &plan_ctx(engine, root),
        )
        .unwrap();
    }

    #[tokio::test]
    async fn import_plan_matches_model_add_and_replace_clears_prior() {
        let tmp = tempfile::tempdir().unwrap();
        let plan_md = "- [ ] First step\n- [x] Done step\n- [ ] Second step\n";
        let plan_file = tmp.path().join("plan.md");
        std::fs::write(&plan_file, plan_md).unwrap();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), test_config(&tmp), tx).unwrap();
        engine.set_save_session(false);
        // Sanity: the engine must be pointed at the temp DB, not the real one.
        assert_eq!(
            engine.config.app.history_dir,
            tmp.path().to_string_lossy().into_owned()
        );

        // Read back the full task list for the session (the <plan> prompt only
        // renders the current/first task, so we inspect the stored rows directly).
        let titles = |e: &CoreEngine| -> Vec<String> {
            let conn = tools::tasks::open_tasks_db(&e.config).unwrap();
            tools::tasks::fetch_tasks(&conn, tools::tasks::TaskKind::Plan, &e.session.id, None)
                .unwrap()
                .into_iter()
                .map(|r| r.title)
                .collect()
        };

        // 1. Import the file into the session plan.
        engine
            .handle_import_plan(PlanSource::File(plan_file.clone()), false)
            .await;
        assert_eq!(
            titles(&engine),
            vec!["First step".to_string(), "Second step".to_string()]
        );

        // The <plan> block shows the current (first) task plus a remaining hint.
        let imported =
            tools::plan::format_active_plan_for_prompt(&engine.config, &engine.session.id, true)
                .unwrap();
        assert!(imported.contains("First step"), "{imported}");
        assert!(imported.contains("task 1 of 2"), "{imported}");
        assert!(!imported.contains("Done step"), "{imported}");

        // The import is recorded as a `plan` add tool call + result so the model
        // sees the full task list in context (not just the current task).
        let call_msg = engine
            .session
            .messages
            .iter()
            .find(|m| m.role == "assistant" && m.tool_calls.as_ref().is_some_and(|t| !t.is_empty()))
            .expect("expected an assistant message carrying the plan add tool call");
        let call = &call_msg.tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.function.name, "plan");
        assert_eq!(call.function.arguments["action"], "add");
        let tasks = call.function.arguments["tasks"].as_array().unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0]["title"], "First step");
        assert_eq!(tasks[1]["title"], "Second step");

        // The tool result is recorded and carries the added-task confirmation.
        let result_msg = engine
            .session
            .messages
            .iter()
            .find(|m| m.role == "tool" && m.tool_name.as_deref() == Some("plan"))
            .expect("expected a plan tool result message");
        assert!(
            result_msg.content.contains("Added"),
            "{}",
            result_msg.content
        );

        // 2. Clear, then do a model-style `plan` add of the same parsed tasks and
        //    confirm the injected <plan> block is identical.
        let ctx = plan_ctx(&engine, tmp.path().to_path_buf());
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Clear,
                id: None,
                title: None,
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();
        let parsed = tools::plan::parse_markdown_plan(plan_md);
        model_add(&engine, tmp.path().to_path_buf(), parsed);
        let model_prompt =
            tools::plan::format_active_plan_for_prompt(&engine.config, &engine.session.id, true)
                .unwrap();
        assert_eq!(imported, model_prompt);

        // 3. replace: true clears prior tasks first.
        model_add(
            &engine,
            tmp.path().to_path_buf(),
            vec![tools::plan::NewPlanTask {
                title: "Stale task".into(),
                notes: String::new(),
            }],
        );
        engine
            .handle_import_plan(PlanSource::File(plan_file), true)
            .await;
        assert_eq!(
            titles(&engine),
            vec!["First step".to_string(), "Second step".to_string()]
        );
    }

    #[tokio::test]
    async fn import_plan_rejects_missing_or_empty_file() {
        let tmp = tempfile::tempdir().unwrap();
        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), test_config(&tmp), tx).unwrap();
        engine.set_save_session(false);

        // Missing file -> error message, no plan.
        engine
            .handle_import_plan(PlanSource::File(tmp.path().join("nope.md")), false)
            .await;
        assert!(
            tools::plan::format_active_plan_for_prompt(&engine.config, &engine.session.id, true)
                .is_none()
        );
        let err = engine
            .session
            .messages
            .iter()
            .find(|m| m.role == "error")
            .expect("expected an error message");
        assert!(err.content.contains("Failed to read"), "{}", err.content);

        // Non-task file -> error, no plan.
        let prose_file = tmp.path().join("prose.md");
        std::fs::write(&prose_file, "Just prose.\nNo tasks here.\n").unwrap();
        engine
            .handle_import_plan(PlanSource::File(prose_file), false)
            .await;
        assert!(
            tools::plan::format_active_plan_for_prompt(&engine.config, &engine.session.id, true)
                .is_none()
        );
    }

    #[tokio::test]
    async fn import_plan_emits_plan_updated_before_chat_updated() {
        let tmp = tempfile::tempdir().unwrap();
        let plan_file = tmp.path().join("plan.md");
        std::fs::write(&plan_file, "- [ ] Alpha\n  detail\n- [ ] Beta\n").unwrap();

        let (tx, mut rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), test_config(&tmp), tx).unwrap();
        engine.set_save_session(false);

        engine
            .handle_import_plan(PlanSource::File(plan_file), false)
            .await;

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }

        let plan_pos = events
            .iter()
            .position(|e| matches!(e, EngineEvent::PlanUpdated { .. }))
            .expect("expected PlanUpdated event");
        let chat_pos = events
            .iter()
            .position(|e| matches!(e, EngineEvent::ChatUpdated { .. }))
            .expect("expected ChatUpdated event");
        assert!(
            plan_pos < chat_pos,
            "PlanUpdated must arrive before ChatUpdated"
        );

        let EngineEvent::PlanUpdated { kind, tasks } = &events[plan_pos] else {
            unreachable!();
        };
        assert!(matches!(
            kind,
            PlanUpdateKind::Imported {
                replaced: false,
                imported_count: 2,
                ..
            }
        ));
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].title, "Alpha");
        assert_eq!(tasks[0].notes, "detail");
        assert_eq!(tasks[1].title, "Beta");
    }

    #[tokio::test]
    async fn handle_manage_knowledge_toggles_updates_reloads_and_resets() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..config::Config::default()
        };
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "browser".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["browser".into()],
                ..config::ToolKnowledgeConfig::default()
            },
        );

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. Status lists bound tools and stays local-only.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::Status)
            .await;
        let last = engine.session.messages.last().unwrap();
        assert!(!last.include_in_context);
        assert!(last.content.contains("Tool working knowledge: ENABLED"));
        assert!(last.content.contains("browser -> browser"));

        // 2. Enable `cargo` with explicit collections and disable `browser`.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::UpdateTools {
                enable: vec![(
                    "cargo".into(),
                    vec!["rust-ecosystem".into(), "cargo".into()],
                )],
                disable: vec!["browser".into()],
            })
            .await;
        assert_eq!(
            engine.config.knowledge.resolved_tool_collections("cargo"),
            vec!["rust-ecosystem", "cargo"]
        );
        assert!(engine.config.knowledge.tool_config("browser").is_none());

        // 3. Reject unknown tool and self-binding `knowledge`.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::UpdateTools {
                enable: vec![("knowledge".into(), vec![])],
                disable: vec![],
            })
            .await;
        let err_msg = engine.session.messages.last().unwrap();
        assert_eq!(err_msg.role, "error");
        assert!(
            err_msg
                .content
                .contains("cannot have per-tool working knowledge")
        );
        assert!(!engine.config.knowledge.tools.contains_key("knowledge"));

        // 4. Master off disables all active hooks, yet `/knowledge status` and
        //    `/knowledge +tool` still show configured bindings clearly as paused.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::SetMaster(false))
            .await;
        assert!(!engine.config.knowledge.tool_knowledge);
        assert!(engine.config.knowledge.tool_config("cargo").is_none());
        let paused_status = &engine.session.messages.last().unwrap().content;
        assert!(
            paused_status.contains("Bound tools (paused — run `/knowledge on` to activate):"),
            "{paused_status}"
        );
        assert!(paused_status.contains("cargo -> rust-ecosystem, cargo"));

        engine
            .handle_manage_knowledge(SessionKnowledgeAction::UpdateTools {
                enable: vec![("git".into(), vec!["git-notes".into()])],
                disable: vec![],
            })
            .await;
        let paused_add = &engine.session.messages.last().unwrap().content;
        assert!(
            paused_add.contains("Enabled working knowledge for `git` -> git-notes (paused"),
            "{paused_add}"
        );

        // 5. Reload refreshes prompt collection catalog from knowledge.db.
        let kb_ctx = tools::ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: tools::SessionToolState::default(),
            config: engine.config.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::knowledge::Tool as tools::AsyncTool>::execute(
            tools::knowledge::KnowledgeArgs {
                action: tools::knowledge::KnowledgeAction::Add,
                collection: Some("git-notes".into()),
                content: Some("Rebase tip.".into()),
                title: Some("Rebase".into()),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        assert!(engine.config.knowledge_collections.is_empty());
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::Reload)
            .await;
        assert_eq!(engine.config.knowledge_collections.len(), 1);
        assert_eq!(engine.config.knowledge_collections[0].name, "git-notes");

        // 6. Reset restores initial config defaults and clears session tracking.
        engine.session.briefed_knowledge_tools.insert("git".into());
        engine
            .session
            .injected_knowledge_sources
            .insert("src-1".into());
        engine.session.nudged_knowledge_tools.insert("git".into());
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::Reset)
            .await;
        assert!(engine.config.knowledge.tool_knowledge);
        assert!(
            engine
                .config
                .knowledge
                .configured_tool_entry("browser")
                .is_some()
        );
        assert!(engine.config.knowledge.tool_config("browser").is_some());
        assert!(
            engine
                .config
                .knowledge
                .configured_tool_entry("cargo")
                .is_none()
        );
        assert!(
            engine
                .config
                .knowledge
                .configured_tool_entry("git")
                .is_none()
        );
        assert_eq!(
            engine.config.knowledge.resolved_tool_collections("cargo"),
            vec!["cargo"]
        );
        assert_eq!(
            engine.config.knowledge.resolved_tool_collections("git"),
            vec!["git"]
        );
        assert!(engine.session.briefed_knowledge_tools.is_empty());
        assert!(engine.session.injected_knowledge_sources.is_empty());
        assert!(engine.session.nudged_knowledge_tools.is_empty());

        // 7. Status lists the expanded tool-brain hook labels cleanly.
        let browser_cfg = engine.config.knowledge.tools.get_mut("browser").unwrap();
        browser_cfg.brief_on_use = true;
        browser_cfg.lookup_on_use = true;
        browser_cfg.nudge_on_use = true;
        browser_cfg.nudge_on_use_after = 3;
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::Status)
            .await;
        let status = &engine.session.messages.last().unwrap().content;
        assert!(status.contains("brief-load"), "{status}");
        assert!(status.contains("brief-use"), "{status}");
        assert!(status.contains("inline-pinned"), "{status}");
        assert!(status.contains("arg-lookup"), "{status}");
        assert!(status.contains("nudge-recovery"), "{status}");
        assert!(status.contains("nudge-use(>=3)"), "{status}");
    }

    #[tokio::test]
    async fn manage_session_tools_surfaces_briefs_and_respects_dedup_and_active_filters() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = test_config(&tmp);
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "edit_file".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["shared".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["shared".into(), "image_gen".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );
        let restricted = crate::skills::parse_skill_markdown(
            r#"+++
name = "restricted"
command = "restricted"
tools = ["read_file", "knowledge"]
+++
Restricted."#,
            tmp.path(),
        )
        .unwrap();
        cfg.skills = crate::skills::resolve_skills(vec![restricted]);

        let kb_ctx = tools::ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 16_384,
            active_skill: None,
            session_id: None,
            session_tools: tools::SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <tools::knowledge::Tool as tools::AsyncTool>::execute(
            tools::knowledge::KnowledgeArgs {
                action: tools::knowledge::KnowledgeAction::Add,
                collection: Some("shared".into()),
                title: Some("Shared Core Playbook".into()),
                content: Some("SHARED_PROMPT_BODY_MARKER".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let ig_add = <tools::knowledge::Tool as tools::AsyncTool>::execute(
            tools::knowledge::KnowledgeArgs {
                action: tools::knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Image Gen Playbook".into()),
                content: Some("IMAGE_GEN_BODY_MARKER".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let ig_id = ig_add
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        // Populate prompt snapshot as `CoreEngine` startup would so `edit_file`'s
        // shared playbook is already in `<tool_playbooks>`.
        cfg.tool_playbooks = tools::knowledge::load_tool_playbooks_snapshot(&cfg.knowledge);

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. Adding and removing the same tool in one `/tools` command must not surface a brief.
        engine
            .handle_manage_session_tools(SessionToolsAction::Update {
                add: vec!["image_gen".into()],
                remove: vec!["image_gen".into()],
            })
            .await;
        let report_noop = &engine.session.messages.last().unwrap().content;
        assert!(
            !report_noop.contains("IMAGE_GEN_BODY_MARKER"),
            "{report_noop}"
        );
        assert!(!engine.session.briefed_knowledge_tools.contains("image_gen"));

        // 2. Enabling a tool hidden by the active skill must not surface a brief or mark it briefed.
        engine.turn.skill.name = Some("restricted".into());
        engine
            .handle_manage_session_tools(SessionToolsAction::Update {
                add: vec!["image_gen".into()],
                remove: Vec::new(),
            })
            .await;
        let report_blocked = &engine.session.messages.last().unwrap().content;
        assert!(
            report_blocked.contains("still hidden by active skill"),
            "{report_blocked}"
        );
        assert!(
            !report_blocked.contains("IMAGE_GEN_BODY_MARKER"),
            "skill-blocked tool must not surface brief: {report_blocked}"
        );
        assert!(!engine.session.briefed_knowledge_tools.contains("image_gen"));

        // 3. Clearing the skill + disabling/re-enabling surfaces the brief, dedups the
        //    playbook already in `<tool_playbooks>`, and records session dedup state.
        engine.turn.skill.name = None;
        engine.session.tools.reset();
        engine
            .handle_manage_session_tools(SessionToolsAction::Update {
                add: vec!["image_gen".into()],
                remove: Vec::new(),
            })
            .await;
        let report_loaded = &engine.session.messages.last().unwrap().content;
        assert!(
            report_loaded.contains("IMAGE_GEN_BODY_MARKER"),
            "expected image_gen playbook in /tools report:\n{report_loaded}"
        );
        assert!(
            !report_loaded.contains("SHARED_PROMPT_BODY_MARKER"),
            "playbook already in <tool_playbooks> must be deduped on first /tools +:\n{report_loaded}"
        );
        assert!(
            report_loaded.contains("Already inlined earlier in this session"),
            "expected already-inlined marker for shared playbook:\n{report_loaded}"
        );
        assert!(engine.session.briefed_knowledge_tools.contains("image_gen"));
        assert!(engine.session.injected_knowledge_sources.contains(&ig_id));
    }

    #[tokio::test]
    async fn handle_manage_knowledge_toggles_archon_general_knowledge() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..config::Config::default()
        };
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();

        let kb_ctx = tools::ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            config: cfg.clone(),
            session_id: Some("archon-handler-test".into()),
            session_tools: tools::SessionToolState::default(),
            active_skill: None,
            attachments: None,
            bg_tasks: None,
        };
        <tools::knowledge::Tool as tools::AsyncTool>::execute(
            tools::knowledge::KnowledgeArgs {
                action: tools::knowledge::KnowledgeAction::Add,
                collection: Some("archon".into()),
                title: Some("General Rule".into()),
                content: Some("Be concise.".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        cfg.reload_knowledge_collections();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. `/knowledge status` shows Archon general knowledge with loaded count.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::Status)
            .await;
        let status = &engine.session.messages.last().unwrap().content;
        assert!(
            status.contains("Archon general knowledge: archon")
                && status.contains("loaded: 1 pinned, 0 indexed"),
            "{status}"
        );

        // 2. `/knowledge -archon` disables general knowledge and clears snapshot.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::UpdateTools {
                enable: vec![],
                disable: vec!["archon".into()],
            })
            .await;
        assert!(!engine.config.knowledge.archon.enabled);
        assert!(engine.config.archon_knowledge.is_none());
        let disabled = &engine.session.messages.last().unwrap().content;
        assert!(
            disabled.contains("Archon general knowledge: DISABLED"),
            "{disabled}"
        );

        // 3. `/knowledge +archon=archon,ops` re-enables with custom collections and reloads snapshot.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::UpdateTools {
                enable: vec![("archon".into(), vec!["archon".into(), "ops".into()])],
                disable: vec![],
            })
            .await;
        assert!(engine.config.knowledge.archon.enabled);
        assert_eq!(
            engine.config.knowledge.resolved_archon_collections(),
            vec!["archon", "ops"]
        );
        assert!(engine.config.archon_knowledge.is_some());

        // 4. `/knowledge reset` restores defaults.
        engine
            .handle_manage_knowledge(SessionKnowledgeAction::Reset)
            .await;
        assert_eq!(
            engine.config.knowledge.resolved_archon_collections(),
            vec!["archon"]
        );
    }
}
