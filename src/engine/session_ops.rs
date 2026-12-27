use super::{
    ActiveSessionState, CoreEngine, EngineEvent, PlanTaskItem, PlanUpdateKind, spawn_and_flatten,
};
use crate::attachments::ImageStaging;
use crate::session::{self, ChatMessage, SessionManager};
use std::{collections::VecDeque, path::PathBuf, sync::Arc};
use tracing::{error, info, warn};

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

    pub(super) async fn emit_prompt_history(&self) {
        let sessions = Arc::clone(&self.sessions);
        let limit = self.config.app.prompt_history_limit;
        if let Ok(history) =
            tokio::task::spawn_blocking(move || sessions.load_prompt_history(limit)).await
        {
            let _ = self.tx.send(EngineEvent::PromptHistoryLoaded(history));
        }
    }

    pub(super) async fn handle_record_prompt_history(&self, prompt: String) {
        if !self.save_session || self.config.app.prompt_history_limit == 0 {
            return;
        }
        let sessions = Arc::clone(&self.sessions);
        let max_entries = self.config.app.prompt_history_limit;
        if let Err(e) =
            spawn_and_flatten(move || sessions.record_prompt(&prompt, max_entries)).await
        {
            warn!("Failed to record prompt history: {e}");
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
        let session_title = session::effective_title(
            self.session.custom_title.as_deref(),
            &self.session.messages,
            self.session.is_fork,
        );
        let _ = self.tx.send(EngineEvent::ChatUpdated {
            session_id: self.session.id.clone(),
            session_title,
            is_fork: self.session.is_fork,
            is_pinned: self.session.is_pinned,
            messages,
            queued_messages: self.queued_ui_messages(),
            num_ctx: self.turn.num_ctx,
        });
    }

    pub(super) async fn handle_load_session(&mut self, session_id: String) {
        info!("Loading session from database: {session_id}");
        self.flush_save_task().await;

        let sessions = Arc::clone(&self.sessions);
        let staging = Arc::clone(&self.attachments);
        let cfg = self.config.clone();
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
            let plan_tasks: Vec<PlanTaskItem> =
                crate::tools::plan::fetch_session_plan(&cfg, &data.id)
                    .into_iter()
                    .map(PlanTaskItem::from)
                    .collect();
            let knowledge_collections = if cfg.knowledge.prompt_collections {
                crate::tools::knowledge::load_collection_catalog(&cfg.knowledge)
            } else {
                Vec::new()
            };
            let tool_playbooks =
                crate::tools::knowledge::load_tool_playbooks_snapshot(&cfg.knowledge);
            Ok((
                data,
                pinned_pages,
                restored_paths,
                attachments,
                plan_tasks,
                knowledge_collections,
                tool_playbooks,
            ))
        })
        .await;

        match res {
            Ok((
                data,
                pinned_pages,
                restored_staging_paths,
                attachments,
                plan_tasks,
                knowledge_collections,
                tool_playbooks,
            )) => {
                self.abort_active_state();
                self.session.reset_transient_state();
                self.session.tools.reset();
                self.config.knowledge_collections = knowledge_collections;
                self.config.tool_playbooks = tool_playbooks;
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
                    let loaded_provider = self.config.provider_for(&data.model);
                    match loaded_provider.build_client(&self.config) {
                        Ok(new_client) => {
                            self.model.clone_from(&data.model);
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
                if !plan_tasks.is_empty() {
                    let _ = self.tx.send(EngineEvent::PlanUpdated {
                        kind: PlanUpdateKind::Loaded,
                        tasks: plan_tasks,
                    });
                }
                self.emit_chat();
                self.emit_estimated_token_usage();
                if let Some(err) = model_switch_err {
                    self.emit_error(err).await;
                }

                if let Some(calls) = pending_calls {
                    self.inflight.tools.pending_tools = VecDeque::from(calls);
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
            let _ = crate::tools::plan::delete_session_plan(&cfg, &del_id);
            let _ = crate::tools::review_verdict::clear_verdict(&cfg, &del_id);
        })
        .await;
        self.emit_sessions(Some(session_id)).await;
    }

    pub(super) async fn refresh_knowledge_collections(&mut self) {
        let settings = self.config.knowledge.clone();
        let prompt_collections = settings.prompt_collections;
        if let Ok((collections, playbooks)) = tokio::task::spawn_blocking(move || {
            let collections = if prompt_collections {
                crate::tools::knowledge::load_collection_catalog(&settings)
            } else {
                Vec::new()
            };
            let playbooks = crate::tools::knowledge::load_tool_playbooks_snapshot(&settings);
            (collections, playbooks)
        })
        .await
        {
            self.config.knowledge_collections = collections;
            self.config.tool_playbooks = playbooks;
        }
    }

    pub(super) async fn handle_reset_chat(&mut self) {
        info!("Resetting chat session");
        self.flush_save_task().await;
        self.abort_active_state();
        self.clear_attachments().await;

        self.session = ActiveSessionState::new();
        self.reset_skill_and_sync_model_limits();
        self.refresh_knowledge_collections().await;
        let _ = self
            .tx
            .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
        let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(Vec::new()));
        self.emit_chat();
        self.emit_estimated_token_usage();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn handle_reset_chat_refreshes_knowledge_collections() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());

        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg.clone(), ev_tx).unwrap();
        engine.set_save_session(false);
        assert!(engine.config.knowledge_collections.is_empty());

        // Add a collection to knowledge.db while the first session is active.
        let ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(engine.session.id.clone()),
            session_tools: SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        };
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                content: Some("Krea2 Turbo defaults.".into()),
                title: Some("Defaults".into()),
                ..Default::default()
            },
            &ctx,
        )
        .await
        .unwrap();

        // Mid-session snapshot stays unchanged until session reset.
        assert!(engine.config.knowledge_collections.is_empty());

        // Starting a fresh chat refreshes the catalog snapshot.
        engine.handle_reset_chat().await;
        assert_eq!(
            engine.config.knowledge_collections,
            vec![knowledge::KnowledgeCollectionEntry {
                name: "image_gen".into(),
            }]
        );
    }

    #[tokio::test]
    async fn prompt_history_persists_across_sessions_and_respects_no_save() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.app.prompt_history_limit = 5;

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg.clone(), ev_tx).unwrap();
        engine.handle_record_prompt_history("alpha".into()).await;
        engine.handle_record_prompt_history("beta".into()).await;

        // With save_session disabled (--no-save), writes are skipped.
        engine.set_save_session(false);
        engine
            .handle_record_prompt_history("ephemeral".into())
            .await;

        // A new CoreEngine instance (different session) loads the shared history.
        engine.emit_prompt_history().await;
        let Some(EngineEvent::PromptHistoryLoaded(history)) = ev_rx.recv().await else {
            panic!("expected PromptHistoryLoaded event");
        };
        assert_eq!(history, vec!["alpha", "beta"]);
    }
}
