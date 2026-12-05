use super::{CoreEngine, EngineEvent, SessionToolsAction, TurnConfig, spawn_and_flatten};
use crate::config::{self, Memory, MemoryScope};
use crate::session::ChatMessage;
use crate::tools;
use std::fmt::Write as _;
use tracing::{error, info};

impl CoreEngine {
    fn format_session_tools_summary(&self) -> String {
        let active_skill = self.active_turn_skill();
        let loaded =
            tools::active_regular_tools_for_turn(&self.config, &self.session.tools, active_skill);
        let deferred =
            tools::deferred_tool_names_for_turn(&self.config, &self.session.tools, active_skill);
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
