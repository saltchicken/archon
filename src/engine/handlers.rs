use super::{ActiveSessionState, CoreEngine, EngineEvent, SessionToolsAction, TurnConfig};
use crate::attachments::ImageStaging;
use crate::config::{self, Config, Memory, MemoryScope};
use crate::provider::Provider;
use crate::session::{self, ChatMessage, PinnedPage, SessionManager};
use crate::tools;
use reqwest::Client;
use std::{collections::VecDeque, fmt::Write as _, path::{Path, PathBuf}, sync::Arc};
use tracing::{error, info, warn};

/// Runs a blocking closure on the thread pool and flattens its `anyhow::Result`
/// out of the `spawn_blocking` join result, so callers get a single
/// `anyhow::Result<R>` instead of unwrapping a nested `Result<Result<_, _>>`.
/// If the closure panics, the `JoinError` is converted to an `anyhow::Error`.
async fn spawn_and_flatten<R, F>(f: F) -> anyhow::Result<R>
where
    R: Send + 'static,
    F: FnOnce() -> anyhow::Result<R> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(anyhow::Error::from)
        .and_then(|r| r)
    }

/// Builds the user-facing status message after a workspace switch.
fn build_switch_status(
    target_dir: &Path,
    workspace_name: Option<&str>,
    newly_registered: Option<&str>,
    model_changed: bool,
    model: &str,
    config_err: Option<&String>,
    model_err: Option<&String>,
) -> String {
    let display_path = config::format_tilde_path(target_dir);
    let mut status = match workspace_name {
        Some(name) => format!("Switched workspace to {name} ({display_path})"),
        None => format!("Switched workspace to {display_path}"),
    };
    if let Some(reg_key) = newly_registered {
        let _ = write!(status, "\nRegistered new workspace '{reg_key}' in workspaces.toml.");
    }
    if model_changed {
        let _ = write!(status, "\nModel: {model}");
    }
    if let Some(err) = config_err {
        warn!("{err}");
        let _ = write!(status, "\nWarning: {err}");
    }
    if let Some(err) = model_err {
        let _ = write!(status, "\nWarning: {err}");
    }
    status
}

impl CoreEngine {
    pub(super) async fn flush_save_task(&mut self) {
        if let Some(save_handle) = self.save_task.take() {
            let _ = save_handle.await;
        }
    }

    pub(super) async fn clear_attachments(&self) {
        let staging = Arc::clone(&self.attachments);
        let _ = tokio::task::spawn_blocking(move || staging.clear()).await;
        let _ = self.tx.send(EngineEvent::AttachmentsUpdated(vec![]));
    }

    pub(super) async fn update_attachments<F>(&self, op: F)
    where
        F: FnOnce(&ImageStaging) -> anyhow::Result<PathBuf> + Send + 'static,
    {
        let staging = Arc::clone(&self.attachments);
        if let Ok((res, list)) =
            tokio::task::spawn_blocking(move || (op(&staging), staging.list_attachments())).await
        {
            if let Err(e) = res {
                warn!("Attachment operation failed: {e}");
            }
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
        }
    }

    pub(super) async fn collect_unsent_images(
        &mut self,
    ) -> (Option<Vec<String>>, Vec<(String, Vec<u8>)>) {
        let staging = Arc::clone(&self.attachments);
        let already_sent = self.session.sent_images.clone();

        let (names, blobs, newly_sent) = tokio::task::spawn_blocking(move || {
            let mut names = Vec::new();
            let mut blobs = Vec::new();
            let mut sent = Vec::new();

            for att in staging.list_attachments() {
                if already_sent.contains(&att.path) {
                    continue;
                }
                if let Ok(bytes) = std::fs::read(&att.path) {
                    names.push(att.name.clone());
                    blobs.push((att.name, bytes));
                    sent.push(att.path);
                }
            }
            (names, blobs, sent)
        })
        .await
        .unwrap_or_default();

        self.session.sent_images.extend(newly_sent);
        ((!names.is_empty()).then_some(names), blobs)
    }

    pub(super) async fn emit_sessions(&mut self, delete_first: Option<String>) {
        self.flush_save_task().await;
        let sessions = Arc::clone(&self.sessions);
        if let Ok(list) = tokio::task::spawn_blocking(move || {
            if let Some(id) = delete_first {
                let _ = sessions.delete(&id);
            }
            sessions.list()
        })
        .await
        {
            let _ = self.tx.send(EngineEvent::SessionsListed(list));
        }
    }

    pub(super) async fn save_and_emit_chat(&mut self, new_images: Vec<(String, Vec<u8>)>) {
        self.save_session_bg(new_images).await;
        self.emit_chat();
    }

    pub(super) async fn save_session_bg(&mut self, new_images: Vec<(String, Vec<u8>)>) {
        if !self.save_session {
            return;
        }
        self.flush_save_task().await;

        let sessions = Arc::clone(&self.sessions);
        let id = self.session.id.clone();
        let is_fork = self.session.is_fork;
        let is_pinned = self.session.is_pinned;
        let custom_title = self.session.custom_title.clone();
        let model = self.model.clone();
        let sys = self.turn.system_prompt.clone();
        let ctx = self.turn.num_ctx;
        let msgs = self.session.messages.clone();

        self.save_task = Some(tokio::task::spawn_blocking(move || {
            if let Err(e) = sessions.save(
                &id,
                custom_title.as_deref(),
                &model,
                &sys,
                ctx,
                &msgs,
                &new_images,
                is_fork,
                is_pinned,
            ) {
                error!("Failed to save session {id}: {e}");
            }
        }));
    }

    pub(super) fn emit_chat(&self) {
        let messages = self
            .session
            .messages
            .iter()
            .map(ChatMessage::with_ui_image_placeholders)
            .collect();
        let _ = self.tx.send(EngineEvent::ChatUpdated {
            session_id: self.session.id.clone(),
            is_fork: self.session.is_fork,
            is_pinned: self.session.is_pinned,
            messages,
            queued_messages: self.queued_ui_messages(),
            num_ctx: self.turn.num_ctx,
            system_prompt: self.turn.system_prompt.clone(),
        });
    }

    pub(super) async fn handle_load_session(&mut self, session_id: String) {
        info!("Loading session from database: {session_id}");
        self.flush_save_task().await;

        let sessions = Arc::clone(&self.sessions);
        let staging = Arc::clone(&self.attachments);
        let res = spawn_and_flatten(move || -> anyhow::Result<_> {
            let mut data = sessions.load(&session_id)?;
            for msg in &mut data.messages {
                msg.images = None;
            }
            let all_image_names: Vec<String> = data
                .messages
                .iter()
                .filter_map(|m| m.image_names.as_ref())
                .flatten()
                .cloned()
                .collect();

            let pinned_pages = sessions.load_pinned_pages(&data.id);
            let image_blobs = sessions.load_images(&data.id, &all_image_names);
            let restored_paths = staging.restore_from_bytes(&image_blobs);
            let attachments = staging.list_attachments();
            Ok((data, pinned_pages, restored_paths, attachments))
        })
        .await;

        match res {
            Ok((data, pinned_pages, restored_staging_paths, attachments)) => {
                self.abort_active_state();
                self.session.reset_transient_state();
                self.session.tools.reset();
                self.session.pinned_pages = pinned_pages;
                let _ = self
                    .tx
                    .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
                let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
                    self.session.pinned_pages.clone(),
                ));
                self.session.sent_images.extend(restored_staging_paths);
                let _ = self.tx.send(EngineEvent::AttachmentsUpdated(attachments));

                self.session.custom_title = data.custom_title();
                self.session.is_fork = data.is_fork();
                self.session.id = data.id;
                self.session.is_pinned = data.pinned;
                self.turn.system_prompt = data.system_prompt;

                let mut model_switch_err = None;
                if !data.model.is_empty() && data.model != self.model {
                    let loaded_provider = Provider::from_model(&data.model);
                    match loaded_provider.build_client(&self.config) {
                        Ok(new_client) => {
                            self.model = data.model.clone();
                            self.provider = loaded_provider;
                            self.client = new_client;
                            self.token_calibration.reset();
                        }
                        Err(e) => {
                            let msg = format!(
                                "Failed to build HTTP client for session model '{}': {e}",
                                data.model
                            );
                            error!("{msg}");
                            model_switch_err = Some(msg);
                        }
                    }
                }

                self.reset_skill_and_sync_model_limits();
                let pending_calls = data
                    .messages
                    .last()
                    .and_then(|m| m.tool_calls.clone())
                    .filter(|c| !c.is_empty());
                self.session.messages = data.messages;
                self.emit_chat();
                self.emit_estimated_token_usage();
                if let Some(err) = model_switch_err {
                    self.emit_error(err).await;
                }

                if let Some(calls) = pending_calls {
                    self.inflight.pending_tools = VecDeque::from(calls);
                    self.process_pending_tools().await;
                }
            }
            Err(e) => {
                let msg = format!("Failed to load session: {e}");
                error!("{msg}");
                self.emit_error(msg).await;
            }
        }
    }

    pub(super) async fn handle_fork_session(&mut self, msg_idx: usize) {
        let Some(target_msg) = self.session.messages.get(msg_idx) else {
            self.emit_error("Cannot fork conversation: message index out of range.")
                .await;
            return;
        };
        if !target_msg.is_forkable() {
            self.emit_error(
                "Cannot fork conversation: forks can only be created from assistant responses.",
            )
            .await;
            return;
        }

        info!(
            "Forking session {} from message #{msg_idx}",
            self.session.id
        );
        self.flush_save_task().await;
        self.abort_active_state();
        self.session.reset_transient_state();

        self.session.messages.truncate(msg_idx + 1);
        if let Some(last) = self.session.messages.last_mut() {
            last.tool_calls = None;
        }

        let old_session_id = self.session.id.clone();
        let mut new_session_id = SessionManager::new_id();
        if new_session_id == old_session_id {
            new_session_id.push_str("_fork");
        }
        self.session.id = new_session_id;
        self.session.is_fork = true;
        self.session.is_pinned = false;

        let cfg = self.config.clone();
        let from_id = old_session_id.clone();
        let to_id = self.session.id.clone();
        let sessions_for_pins = Arc::clone(&self.sessions);
        let _ = tokio::task::spawn_blocking(move || {
            let _ = crate::tools::plan::clone_session_plan(&cfg, &from_id, &to_id);
            let _ = sessions_for_pins.clone_pinned_pages(&from_id, &to_id);
        })
        .await;

        let all_image_names: Vec<String> = self
            .session
            .messages
            .iter()
            .filter_map(|m| m.image_names.as_ref())
            .flatten()
            .cloned()
            .collect();

        let sessions = Arc::clone(&self.sessions);
        let staging = Arc::clone(&self.attachments);
        let (image_blobs, restored_paths, attachments) = tokio::task::spawn_blocking(move || {
            let blobs = sessions.load_images(&old_session_id, &all_image_names);
            let paths = staging.restore_from_bytes(&blobs);
            let list = staging.list_attachments();
            (blobs, paths, list)
        })
        .await
        .unwrap_or_default();

        self.session.sent_images.extend(restored_paths);
        let _ = self.tx.send(EngineEvent::AttachmentsUpdated(attachments));
        let _ = self
            .tx
            .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
            self.session.pinned_pages.clone(),
        ));
        self.save_and_emit_chat(image_blobs).await;
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_rename_session(&mut self, new_title: String) {
        let trimmed = session::strip_fork_prefix(new_title.trim()).trim();
        if trimmed.is_empty() {
            self.emit_error("Session title cannot be empty.").await;
            return;
        }
        info!("Renaming session {} to '{trimmed}'", self.session.id);
        self.session.custom_title = Some(trimmed.to_string());
        self.save_session_bg(Vec::new()).await;
        self.emit_sessions(None).await;
    }

    pub(super) async fn handle_toggle_pin_session(&mut self, maybe_id: Option<String>) {
        let target_id = maybe_id.unwrap_or_else(|| self.session.id.clone());
        if target_id == self.session.id {
            self.session.is_pinned = !self.session.is_pinned;
            info!(
                "Toggled pin state for active session {}: {}",
                self.session.id, self.session.is_pinned
            );
            self.save_session_bg(Vec::new()).await;
            self.emit_chat();
            self.emit_sessions(None).await;
        } else {
            self.flush_save_task().await;
            let sessions = Arc::clone(&self.sessions);
            let list_res = spawn_and_flatten(move || -> anyhow::Result<_> {
                let new_state = sessions.toggle_pinned(&target_id)?;
                info!("Toggled pin state for session {target_id}: {new_state}");
                Ok(sessions.list())
            })
            .await;
            match list_res {
                Ok(list) => {
                    let _ = self.tx.send(EngineEvent::SessionsListed(list));
                }
                Err(e) => {
                    let msg = format!("Failed to toggle session pin: {e}");
                    error!("{msg}");
                    self.emit_error(msg).await;
                }
            }
        }
    }

    pub(super) async fn handle_delete_session(&mut self, session_id: String) {
        info!("Deleting session: {session_id}");
        if session_id == self.session.id && self.session.is_pinned {
            self.session.is_pinned = false;
            self.emit_chat();
        }
        let cfg = self.config.clone();
        let del_id = session_id.clone();
        let _ = tokio::task::spawn_blocking(move || {
            crate::tools::plan::delete_session_plan(&cfg, &del_id)
        })
        .await;
        self.emit_sessions(Some(session_id)).await;
    }

    pub(super) async fn handle_reset_chat(&mut self) {
        info!("Resetting chat session");
        self.flush_save_task().await;
        self.abort_active_state();
        self.clear_attachments().await;

        self.session = ActiveSessionState::new();
        self.reset_skill_and_sync_model_limits();
        let _ = self
            .tx
            .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(Vec::new()));
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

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
                let expanded_add =
                    match tools::expand_tool_spec_checked(&add, &self.config.tool_groups) {
                        Ok(list) => list,
                        Err(unknown) => {
                            self.emit_error(format!(
                                "Unknown tool/group(s): {}. {}",
                                unknown.join(", "),
                                tools::format_valid_tools_and_groups(&self.config.tool_groups)
                            ))
                            .await;
                            return;
                        }
                    };
                let expanded_remove =
                    match tools::expand_tool_spec_checked(&remove, &self.config.tool_groups) {
                        Ok(list) => list,
                        Err(unknown) => {
                            self.emit_error(format!(
                                "Unknown tool/group(s): {}. {}",
                                unknown.join(", "),
                                tools::format_valid_tools_and_groups(&self.config.tool_groups)
                            ))
                            .await;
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

    async fn persist_pinned_pages(&mut self) {
        if !self.save_session {
            return;
        }
        self.flush_save_task().await;
        let sessions = Arc::clone(&self.sessions);
        let id = self.session.id.clone();
        let pages = self.session.pinned_pages.clone();
        if let Err(e) = spawn_and_flatten(move || sessions.save_pinned_pages(&id, &pages)).await {
            error!("Failed to persist pinned pages: {e}");
        }
    }

    pub(super) async fn handle_pin_page(
        &mut self,
        url: Option<String>,
        tab_id: Option<String>,
        mode: Option<tools::browser::CaptureMode>,
        selector: Option<String>,
    ) {
        const MAX_PIN_BYTES: usize = 65_536;

        let capture = if let Some(raw_url) = url.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            tools::browser::capture_url_for_pin(&self.config, raw_url, mode, selector.as_deref())
                .await
        } else {
            tools::browser::capture_page_for_pin(
                &self.config,
                tab_id.as_deref(),
                mode,
                selector.as_deref(),
            )
            .await
        };

        let (url, title, captured_kind, mut body) = match capture {
            Ok(res) => res,
            Err(e) => {
                self.emit_error(format!("Failed to pin page: {e}")).await;
                return;
            }
        };

        let mut truncated_note = "";
        if body.len() > MAX_PIN_BYTES {
            let cut = body.floor_char_boundary(MAX_PIN_BYTES);
            body.truncate(cut);
            body.push_str("\n\n[Truncated to 64 KB pin limit]");
            truncated_note = " (truncated to 64 KB)";
        }

        let pinned_at = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let bytes = body.len();
        let est_tokens = bytes.div_ceil(4);

        let (pin_id, action_word) =
            if let Some(existing) = self.session.pinned_pages.iter_mut().find(|p| p.url == url) {
                existing.title = title.clone();
                existing.captured_kind = captured_kind.clone();
                existing.content = body;
                existing.pinned_at = pinned_at;
                (existing.id.clone(), "Updated pinned page")
            } else {
                let next_num = self
                    .session
                    .pinned_pages
                    .iter()
                    .filter_map(|p| p.id.parse::<usize>().ok())
                    .max()
                    .unwrap_or(0)
                    + 1;
                let id = next_num.to_string();
                self.session.pinned_pages.push(PinnedPage {
                    id: id.clone(),
                    url: url.clone(),
                    title: title.clone(),
                    captured_kind: captured_kind.clone(),
                    content: body,
                    pinned_at,
                });
                (id, "Pinned page")
            };

        self.persist_pinned_pages().await;
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
            self.session.pinned_pages.clone(),
        ));

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/pin".into()),
            ..ChatMessage::new(
                "local",
                format!(
                    "{action_word} [{pin_id}]: {title}\nURL: {url}\nCaptured: {captured_kind} (~{est_tokens} tokens){truncated_note}"
                ),
            )
        });
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_unpin_page(&mut self, target: Option<String>) {
        let report = match target.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("all") | Some("*") => {
                let count = self.session.pinned_pages.len();
                self.session.pinned_pages.clear();
                if count == 0 {
                    "No pinned pages to remove.".to_string()
                } else {
                    format!("Unpinned all {count} page(s).")
                }
            }
            Some(key) => {
                if let Some(pos) = self
                    .session
                    .pinned_pages
                    .iter()
                    .position(|p| p.id == key || p.url == key)
                {
                    let removed = self.session.pinned_pages.remove(pos);
                    format!(
                        "Unpinned [{}]: {} ({})",
                        removed.id, removed.title, removed.url
                    )
                } else {
                    self.emit_error(format!(
                        "No pinned page matching '{key}'. Use `/pins` to list active pins."
                    ))
                    .await;
                    return;
                }
            }
        };

        self.persist_pinned_pages().await;
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
            self.session.pinned_pages.clone(),
        ));

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/unpin".into()),
            ..ChatMessage::new("local", report)
        });
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_list_pinned_pages(&mut self) {
        let report = if self.session.pinned_pages.is_empty() {
            "No pages are currently pinned in this session.".to_string()
        } else {
            let mut out = format!("Pinned pages ({}):\n", self.session.pinned_pages.len());
            for p in &self.session.pinned_pages {
                let est_tokens = p.content.len().div_ceil(4);
                let _ = writeln!(
                    out,
                    "  [{}] {} ({}, ~{} tok)\n      {}",
                    p.id, p.title, p.captured_kind, est_tokens, p.url
                );
            }
            out.trim_end().to_string()
        };

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/pins".into()),
            ..ChatMessage::new("local", report)
        });
        self.emit_chat();
    }

    pub(super) async fn handle_toggle_preserve_on_compact(&mut self, msg_idx: usize) {
        if self.inflight.pending_auto_compact.is_some() {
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

    /// Resolves which model to use after a workspace switch based on
    /// provenance rules (CLI override > workspace config > previous model).
    fn resolve_desired_model(&self, new_config: &mut Config) -> String {
        if self.config.provenance.default_model == config::ConfigSource::Cli {
            new_config.set_cli_model_override();
            return self.model.clone();
        }
        let prev_was_ws = matches!(
            self.config.provenance.default_model,
            config::ConfigSource::Workspace | config::ConfigSource::WorkspaceOverridesGlobal
        );
        let new_has_ws = matches!(
            new_config.provenance.default_model,
            config::ConfigSource::Workspace | config::ConfigSource::WorkspaceOverridesGlobal
        );
        if new_has_ws || (prev_was_ws && self.model == self.config.startup_model()) {
            new_config.startup_model()
        } else {
            self.model.clone()
        }
    }

    /// Builds an HTTP client for `desired_model`, falling back to the current
    /// model/provider if the desired one fails. Returns a warning message when
    /// the fallback path is taken; returns `Err` when both attempts fail.
    async fn build_client_with_fallback(
        &self,
        desired_model: &str,
        new_config: &Config,
    ) -> Result<(String, Provider, Client, Option<String>), String> {
        let desired_provider = Provider::from_model(desired_model);
        match desired_provider.build_client(new_config) {
            Ok(client) => {
                Ok((desired_model.to_string(), desired_provider, client, None))
            }
            Err(e) => {
                let msg = format!(
                    "Failed to build HTTP client for model '{desired_model}': {e}"
                );
                error!("{msg}");
                if desired_model == self.model {
                    return Err(msg);
                }
                match self.provider.build_client(new_config) {
                    Ok(fallback_client) => {
                        Ok((self.model.clone(), self.provider, fallback_client, Some(msg)))
                    }
                    Err(_) => Err(msg),
                }
            }
        }
    }

    /// Emits all events the UI needs after a workspace switch.
    async fn emit_workspace_switched_events(&mut self) {
        let _ = self.tx.send(EngineEvent::WorkspaceSwitched {
            config: Box::new(self.config.clone()),
            model: self.model.clone(),
            num_ctx: self.turn.num_ctx,
            max_tool_output_size: self.active_max_tool_output_size,
        });
        let _ = self.tx.send(EngineEvent::MemoryUpdated {
            global_memory: self.config.global_memory.clone(),
            workspace_memory: self.config.workspace_memory.clone(),
        });
        let _ = self
            .tx
            .send(EngineEvent::SkillsUpdated(self.config.skills.clone()));
        self.emit_model_config();
        let _ = self
            .tx
            .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(Vec::new()));
        self.emit_sessions(None).await;
        self.emit_chat();
        self.emit_estimated_token_usage();
    }

    pub(super) async fn handle_switch_workspace(&mut self, target: String) {
        if self.is_busy() {
            self.emit_error(
                "Cannot switch workspaces while a turn, tool approval, or queued message is active.",
            )
            .await;
            return;
        }

        let current_ws = {
            let key = self.config.workspace_key();
            if key.is_empty() {
                std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
            } else {
                PathBuf::from(key)
            }
        };

        let target_dir = match config::resolve_workspace_target_from(
            &self.workspaces_path,
            &target,
            &current_ws,
        ) {
            Ok(dir) => dir,
            Err(e) => {
                self.emit_error(format!("Failed to switch workspace: {e}"))
                    .await;
                return;
            }
        };

        info!("Switching workspace to '{}'", target_dir.display());

        let newly_registered =
            match config::register_workspace_if_missing(&self.workspaces_path, &target_dir) {
                Ok(Some(key)) => Some(key),
                Ok(None) => None,
                Err(e) => {
                    warn!("Failed to register workspace in workspaces.toml: {e}");
                    None
                }
            };

        self.flush_save_task().await;

        config::load_dotenv(target_dir.join(".env"));
        let (mut new_config, config_err) =
            config::Config::load(&self.config_path, &self.workspaces_path, &target_dir);

        if let Some(ref cli_allowed) = self.config.provenance.cli_allowed_tools {
            new_config.restrict_enabled_tools(cli_allowed);
        }

        let desired_model = self.resolve_desired_model(&mut new_config);

        let new_sessions =
            match SessionManager::new(&new_config.app.history_dir, new_config.workspace.as_deref())
            {
                Ok(sm) => Arc::new(sm),
                Err(e) => {
                    let msg = format!(
                        "Failed to initialize sessions for workspace '{}': {e}",
                        target_dir.display()
                    );
                    error!("{msg}");
                    self.emit_error(msg).await;
                    return;
                }
            };

        let (final_model, final_provider, new_client, model_err) =
            match self.build_client_with_fallback(&desired_model, &new_config).await {
                Ok(result) => result,
                Err(msg) => {
                    self.emit_error(msg).await;
                    return;
                }
            };

        if let Err(e) = std::env::set_current_dir(&target_dir) {
            let msg = format!(
                "Failed to change working directory to '{}': {e}",
                target_dir.display()
            );
            error!("{msg}");
            self.emit_error(msg).await;
            return;
        }

        if let Err(e) = crate::processes::ProcessRegistry::global().set_root(target_dir.clone()) {
            warn!("Failed to update ProcessRegistry root: {e}");
        }

        self.abort_active_state();
        self.clear_attachments().await;

        let model_changed = final_model != self.model;
        self.config = new_config;
        self.sessions = new_sessions;
        self.session = ActiveSessionState::new();
        self.model = final_model;
        self.provider = final_provider;
        self.client = new_client;
        if model_changed {
            self.token_calibration.reset();
        }
        self.turn.active_skill = None;
        self.turn.skill_args = None;
        self.turn.raw_skill_args = None;
        self.turn.skill_inputs.clear();
        self.turn.num_ctx = self.config.context_for_model(&self.model);
        self.active_max_tool_output_size = self.config.max_tool_output_for_model(&self.model);

        let status = build_switch_status(
            &target_dir,
            self.config.workspace_name.as_deref(),
            newly_registered.as_deref(),
            model_changed,
            &self.model,
            config_err.as_ref(),
            model_err.as_ref(),
        );

        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("/workspace".into()),
            ..ChatMessage::new("local", status)
        });

        self.emit_workspace_switched_events().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::tools::{ToolCall, ToolFunction};
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn handle_switch_workspace_rejects_when_tool_approval_pending() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
        engine.set_save_session(false);
        engine.inflight.pending_tools.push_back(ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: serde_json::json!({ "file_path": "Cargo.toml" }),
            },
            thought_signature: None,
        });

        engine
            .handle_switch_workspace(tmp.path().to_string_lossy().into_owned())
            .await;

        let ev = ev_rx.try_recv().expect("expected error event");
        match ev {
            EngineEvent::Error(msg) => {
                assert!(
                    msg.contains("Cannot switch workspaces"),
                    "unexpected error message: {msg}"
                );
            }
            other => panic!("expected EngineEvent::Error, got {other:?}"),
        }
    }
}
