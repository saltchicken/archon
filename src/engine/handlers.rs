use super::{
    CoreEngine, EngineEvent, PlanSource, PlanTaskItem, PlanUpdateKind, SessionToolsAction,
    TurnConfig, spawn_and_flatten,
};
use crate::config::{self, Config, Memory, MemoryScope};
use crate::session::ChatMessage;
use crate::tools;
use std::fmt::Write as _;
use tracing::{error, info};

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

                if !expanded_add.is_empty() {
                    self.session.tools.enable_tools(&expanded_add, &self.config);
                }
                if !expanded_remove.is_empty() {
                    self.session.tools.disable_tools(&expanded_remove);
                }
                let _ = self
                    .tx
                    .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));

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
                    format!(
                        "{}\n\n{}",
                        notes.join("\n"),
                        self.format_session_tools_summary()
                    )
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

    pub(super) async fn handle_set_turn_config(&mut self, new_turn: TurnConfig) {
        self.update_turn_preserving_skill(new_turn);
        self.save_session_bg(Vec::new()).await;
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_set_auto_approve_all(&mut self, enabled: bool) {
        info!("Setting auto-approve-all to {enabled}");
        self.config.app.auto_approve_all = enabled;
    }

    pub(super) async fn handle_set_memory(&mut self, scope: MemoryScope, memory: Memory) {
        info!(
            "Updating {:?} Memory (enabled: {}, items: {})",
            scope,
            memory.enabled,
            memory.items.len()
        );
        let mem_to_save = memory.clone();
        let history_dir = self.config.app.history_dir.clone();
        let ws_key = self.config.workspace_key();
        let save_res = spawn_and_flatten(move || {
            config::save_scoped_memory(scope, &history_dir, &ws_key, &mem_to_save)
        })
        .await;

        match save_res {
            Ok(()) => {
                let (global_memory, workspace_memory) = config::reload_memories(&self.config);
                self.config.global_memory = global_memory.clone();
                self.config.workspace_memory = workspace_memory.clone();
                let _ = self.tx.send(EngineEvent::MemoryUpdated {
                    global_memory,
                    workspace_memory,
                });
            }
            Err(e) => {
                error!("Failed to persist Memory: {e}");
                self.config.set_scoped_memory(scope, memory);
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
}
