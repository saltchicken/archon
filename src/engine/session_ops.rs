use super::{
    ActiveSessionState, CoreEngine, EngineEvent, PlanTaskItem, PlanUpdateKind, spawn_and_flatten,
};
use crate::attachments::{ImageStaging, is_image_visible_to_model};
use crate::session::{self, ChatMessage, SessionManager};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::Arc,
};
use tracing::{error, info, warn};

/// Queued images drained from the prompt attachment tray when submitting a user
/// message.
pub(super) struct CollectedPromptImages {
    pub(super) image_ids: Option<Vec<u64>>,
    pub(super) image_names: Option<Vec<String>>,
    /// Newly-sent inline image blobs keyed by exact 1-based `#id` (external
    /// outputs are intentionally omitted so multi-MB files stay on disk).
    pub(super) blobs: Vec<(u64, Vec<u8>)>,
}

impl CoreEngine {
    pub(super) async fn flush_save_task(&mut self) {
        if let Some(save_handle) = self.save_task.take() {
            let _ = save_handle.await;
        }
    }

    pub(super) async fn clear_attachments(&mut self) {
        let staging = Arc::clone(&self.attachments);
        if let Ok(observed_rev) = tokio::task::spawn_blocking(move || {
            staging.clear();
            staging.revision()
        })
        .await
        {
            self.last_emitted_attachments_rev = observed_rev;
        }
        let _ = self.tx.send(EngineEvent::AttachmentsUpdated(vec![]));
        let _ = crate::video_registry::clear_queued_videos(&self.session.id);
        self.emit_videos_updated();
        let _ = crate::audio_registry::clear_queued_audios(&self.session.id);
        self.emit_audios_updated();
    }

    pub(super) async fn persist_session_files(&mut self) {
        if !self.save_session {
            return;
        }
        self.flush_save_task().await;
        let sessions = Arc::clone(&self.sessions);
        let id = self.session.id.clone();
        let files = crate::file_registry::list_session_files(&id);
        if let Err(e) = spawn_and_flatten(move || sessions.save_session_files(&id, &files)).await {
            error!("Failed to persist session files: {e}");
        }
    }

    pub(super) async fn persist_session_videos(&mut self) {
        if !self.save_session {
            return;
        }
        self.flush_save_task().await;
        let sessions = Arc::clone(&self.sessions);
        let id = self.session.id.clone();
        let videos = crate::video_registry::list_session_videos(&id);
        if let Err(e) = spawn_and_flatten(move || sessions.save_session_videos(&id, &videos)).await
        {
            error!("Failed to persist session videos: {e}");
        }
    }

    pub(super) async fn persist_session_audios(&mut self) {
        if !self.save_session {
            return;
        }
        self.flush_save_task().await;
        let sessions = Arc::clone(&self.sessions);
        let id = self.session.id.clone();
        let audios = crate::audio_registry::list_session_audios(&id);
        if let Err(e) = spawn_and_flatten(move || sessions.save_session_audios(&id, &audios)).await
        {
            error!("Failed to persist session audios: {e}");
        }
    }

    pub(super) fn emit_files_updated(&mut self) {
        self.last_emitted_files_rev = crate::file_registry::revision(&self.session.id);
        let list = crate::file_registry::list_session_files(&self.session.id);
        let _ = self.tx.send(EngineEvent::FilesUpdated(list));
    }

    pub(super) fn emit_videos_updated(&mut self) {
        self.last_emitted_videos_rev = crate::video_registry::revision(&self.session.id);
        let list = crate::video_registry::list_session_videos(&self.session.id);
        let _ = self.tx.send(EngineEvent::VideosUpdated(list));
    }

    pub(super) fn sync_videos_if_changed(&mut self) -> bool {
        let rev = crate::video_registry::revision(&self.session.id);
        if rev == self.last_emitted_videos_rev {
            return false;
        }
        self.emit_videos_updated();
        true
    }

    pub(super) fn collect_queued_videos(&mut self) -> Vec<crate::video_registry::VideoAttachment> {
        let drained = crate::video_registry::drain_queued_videos(&self.session.id);
        if !drained.is_empty() {
            self.emit_videos_updated();
        }
        drained
    }

    pub(super) fn emit_audios_updated(&mut self) {
        self.last_emitted_audios_rev = crate::audio_registry::revision(&self.session.id);
        let list = crate::audio_registry::list_session_audios(&self.session.id);
        let _ = self.tx.send(EngineEvent::AudiosUpdated(list));
    }

    pub(super) fn sync_audios_if_changed(&mut self) -> bool {
        let rev = crate::audio_registry::revision(&self.session.id);
        if rev == self.last_emitted_audios_rev {
            return false;
        }
        self.emit_audios_updated();
        true
    }

    pub(super) fn collect_queued_audios(&mut self) -> Vec<crate::audio_registry::AudioAttachment> {
        let drained = crate::audio_registry::drain_queued_audios(&self.session.id);
        if !drained.is_empty() {
            self.emit_audios_updated();
        }
        drained
    }

    pub(super) async fn attach_local_file(&mut self, path: PathBuf) {
        let sid = self.session.id.clone();
        let path_for_attach = path.clone();
        let res = tokio::task::spawn_blocking(move || {
            crate::file_registry::attach_path(&sid, &path_for_attach)
        })
        .await;
        match res {
            Ok(Ok(_)) => {
                self.persist_session_files().await;
                self.emit_files_updated();
                self.emit_estimated_token_usage();
            }
            Ok(Err(e)) => {
                warn!("File attach failed for '{}': {e}", path.display());
                self.emit_error(format!("Cannot attach path: {e}")).await;
            }
            Err(e) => {
                warn!("File attach task failed for '{}': {e}", path.display());
                self.emit_error(format!("Cannot attach path: {e}")).await;
            }
        }
    }

    pub(super) async fn attach_local_video(&mut self, path: PathBuf) {
        let meta = crate::tools::video_media::probe_video(&path, 5, "video_ops", "attach")
            .await
            .map(|p| p.to_registry_metadata())
            .unwrap_or_default();
        match crate::video_registry::attach_video(&self.session.id, &path, meta) {
            Ok(_) => {
                self.persist_session_videos().await;
                self.emit_videos_updated();
                self.emit_estimated_token_usage();
            }
            Err(e) => {
                warn!("Video attach failed for '{}': {e}", path.display());
                self.emit_error(format!("Cannot attach video: {e}")).await;
            }
        }
    }

    pub(super) async fn attach_local_audio(&mut self, path: PathBuf) {
        let meta = crate::tools::video_media::probe_video(&path, 5, "audio_gen", "attach")
            .await
            .map(|p| p.to_audio_registry_metadata())
            .unwrap_or_default();
        match crate::audio_registry::attach_audio(&self.session.id, &path, meta) {
            Ok(_) => {
                self.persist_session_audios().await;
                self.emit_audios_updated();
                self.emit_estimated_token_usage();
            }
            Err(e) => {
                warn!("Audio attach failed for '{}': {e}", path.display());
                self.emit_error(format!("Cannot attach audio: {e}")).await;
            }
        }
    }

    pub(super) async fn handle_import_file(&mut self, path: PathBuf) {
        let expanded = crate::config::expand_tilde(&path.to_string_lossy());
        let resolved = if expanded.is_absolute() {
            expanded
        } else {
            match crate::tools::workspace_root_from_config(&self.config) {
                Ok(root) => root.join(&expanded),
                Err(_) => expanded,
            }
        };

        if resolved.is_dir() {
            self.attach_local_file(resolved).await;
            return;
        }
        match crate::external_files::classify_media_path(&resolved) {
            Some(crate::external_files::MediaFileKind::Video) => {
                self.attach_local_video(resolved).await;
            }
            Some(crate::external_files::MediaFileKind::Audio) => {
                self.attach_local_audio(resolved).await;
            }
            Some(crate::external_files::MediaFileKind::Image) => {
                self.update_attachments(move |s| s.import_file(&resolved))
                    .await;
            }
            None => {
                self.attach_local_file(resolved).await;
            }
        }
    }

    pub(super) async fn handle_paste_clipboard(&mut self) {
        // Check Wayland `text/uri-list` first so copying any file or directory
        // in a file manager attaches the real path (instead of failing or
        // grabbing a thumbnail icon). Falls back to standard image clipboard
        // paste otherwise.
        let uri_paths =
            tokio::task::spawn_blocking(crate::external_files::read_wayland_clipboard_files)
                .await
                .unwrap_or_default();
        if !uri_paths.is_empty() {
            for p in uri_paths {
                self.handle_import_file(p).await;
            }
            return;
        }
        self.update_attachments(crate::attachments::ImageStaging::paste_clipboard)
            .await;
    }

    /// Clears all non-visible, non-pinned images from the session registry
    /// (queued unsent attachments and ref-only entries) while preserving images
    /// that are pinned or currently visible to the model in the active
    /// conversation window.
    pub(super) async fn handle_clear_images(&mut self) {
        let max_turns = self.config.app.max_inline_image_turns;
        let removable_ids: Vec<u64> = self
            .attachments
            .list_attachments()
            .into_iter()
            .filter(|entry| {
                !entry.pinned
                    && !is_image_visible_to_model(
                        entry.id,
                        &entry.name,
                        &self.session.messages,
                        max_turns,
                    )
            })
            .map(|entry| entry.id)
            .collect();

        let cleared_videos = crate::video_registry::clear_queued_videos(&self.session.id);
        if cleared_videos {
            self.emit_videos_updated();
        }
        let cleared_audios = crate::audio_registry::clear_queued_audios(&self.session.id);
        if cleared_audios {
            self.emit_audios_updated();
        }

        if removable_ids.is_empty() {
            return;
        }

        let staging = Arc::clone(&self.attachments);
        let sessions = self.save_session.then(|| Arc::clone(&self.sessions));
        let session_id = self.session.id.clone();
        if let Ok((observed_rev, list)) = tokio::task::spawn_blocking(move || {
            for id in removable_ids {
                if staging.remove_by_id(id).is_some()
                    && let Some(ref mgr) = sessions
                {
                    let _ = mgr.delete_image_by_id(&session_id, id);
                }
            }
            let observed_rev = staging.revision();
            (observed_rev, staging.list_attachments())
        })
        .await
        {
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
        }
    }

    pub(super) async fn update_attachments<F>(&mut self, op: F)
    where
        F: FnOnce(&ImageStaging) -> anyhow::Result<PathBuf> + Send + 'static,
    {
        let staging = Arc::clone(&self.attachments);
        if let Ok((res, observed_rev, list)) = tokio::task::spawn_blocking(move || {
            let res = op(&staging);
            // Capture revision before listing so any concurrent mutation after
            // listing leaves `revision() > observed_rev` for the next sync.
            let observed_rev = staging.revision();
            (res, observed_rev, staging.list_attachments())
        })
        .await
        {
            if let Err(e) = res {
                warn!("Attachment operation failed: {e}");
            }
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
        }
    }

    /// Emits `EngineEvent::AttachmentsUpdated` / `VideosUpdated` / `AudiosUpdated`
    /// if a tool or hook mutated any registry directly. No-op when unchanged.
    pub(super) async fn sync_attachments_if_changed(&mut self) {
        if self.sync_videos_if_changed() {
            self.persist_session_videos().await;
        }
        if self.sync_audios_if_changed() {
            self.persist_session_audios().await;
        }
        if self.attachments.revision() == self.last_emitted_attachments_rev {
            return;
        }
        let staging = Arc::clone(&self.attachments);
        if let Ok((observed_rev, list)) = tokio::task::spawn_blocking(move || {
            let observed_rev = staging.revision();
            (observed_rev, staging.list_attachments())
        })
        .await
        {
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
        }
    }

    pub(super) async fn handle_toggle_image_queued(&mut self, id: u64) {
        let staging = Arc::clone(&self.attachments);
        if let Ok((observed_rev, list)) = tokio::task::spawn_blocking(move || {
            let _ = staging.toggle_queued(id);
            let observed_rev = staging.revision();
            (observed_rev, staging.list_attachments())
        })
        .await
        {
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
        }
    }

    pub(super) async fn handle_toggle_image_pinned(&mut self, id: u64) {
        let staging = Arc::clone(&self.attachments);
        let sessions = self.save_session.then(|| Arc::clone(&self.sessions));
        let session_id = self.session.id.clone();
        if let Ok((observed_rev, list)) = tokio::task::spawn_blocking(move || {
            if let Some(updated) = staging.toggle_pinned(id)
                && let Some(ref mgr) = sessions
            {
                let _ = mgr.set_image_pinned(&session_id, id, updated.pinned);
            }
            let observed_rev = staging.revision();
            (observed_rev, staging.list_attachments())
        })
        .await
        {
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
            self.emit_estimated_token_usage();
        }
    }

    pub(super) async fn handle_remove_image(&mut self, id: u64) {
        if let Some(entry) = self.attachments.get_by_id(id)
            && is_image_visible_to_model(
                entry.id,
                &entry.name,
                &self.session.messages,
                self.config.app.max_inline_image_turns,
            )
        {
            info!(
                "Refusing to remove image i#{id} while visible in the active conversation window"
            );
            return;
        }

        let staging = Arc::clone(&self.attachments);
        let sessions = self.save_session.then(|| Arc::clone(&self.sessions));
        let session_id = self.session.id.clone();
        if let Ok((observed_rev, list)) = tokio::task::spawn_blocking(move || {
            if staging.remove_by_id(id).is_some()
                && let Some(ref mgr) = sessions
            {
                let _ = mgr.delete_image_by_id(&session_id, id);
            }
            let observed_rev = staging.revision();
            (observed_rev, staging.list_attachments())
        })
        .await
        {
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(list));
        }
    }

    pub(super) async fn handle_toggle_video_queued(&mut self, id: u64) {
        if crate::video_registry::toggle_video_queued(&self.session.id, id).is_some() {
            self.emit_videos_updated();
        }
    }

    pub(super) async fn handle_remove_video(&mut self, id: u64) {
        if crate::video_registry::remove_video(&self.session.id, id) {
            self.persist_session_videos().await;
            self.emit_videos_updated();
            self.emit_estimated_token_usage();
        }
    }

    pub(super) async fn handle_toggle_audio_queued(&mut self, id: u64) {
        if crate::audio_registry::toggle_audio_queued(&self.session.id, id).is_some() {
            self.emit_audios_updated();
        }
    }

    pub(super) async fn handle_remove_audio(&mut self, id: u64) {
        if crate::audio_registry::remove_audio(&self.session.id, id) {
            self.persist_session_audios().await;
            self.emit_audios_updated();
            self.emit_estimated_token_usage();
        }
    }

    pub(super) fn handle_save_media(
        &self,
        target: crate::engine::SaveMediaTarget,
        custom_name: Option<String>,
        from_modal: bool,
    ) {
        use crate::engine::SaveMediaTarget;
        use crate::external_files::MediaFileKind;

        let resolved: Result<
            (std::path::PathBuf, Option<MediaFileKind>, String),
            (String, String),
        > = match target {
            SaveMediaTarget::ImageHandle(id) => {
                let label = format!("i#{id}");
                match self.attachments.get_by_id(id) {
                    Some(entry) => Ok((entry.path, Some(MediaFileKind::Image), label)),
                    None => Err((label, format!("Image `i#{id}` not found in this session."))),
                }
            }
            SaveMediaTarget::VideoHandle(id) => {
                let label = format!("v#{id}");
                match crate::video_registry::get_by_id(&self.session.id, id) {
                    Some(entry) => Ok((entry.path, Some(MediaFileKind::Video), label)),
                    None => Err((label, format!("Video `v#{id}` not found in this session."))),
                }
            }
            SaveMediaTarget::AudioHandle(id) => {
                let label = format!("a#{id}");
                match crate::audio_registry::get_by_id(&self.session.id, id) {
                    Some(entry) => Ok((entry.path, Some(MediaFileKind::Audio), label)),
                    None => Err((label, format!("Audio `a#{id}` not found in this session."))),
                }
            }
            SaveMediaTarget::Path { path, kind } => {
                let label = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| path.display().to_string());
                Ok((path, kind, label))
            }
        };

        let tx = self.tx.clone();
        let (src_path, kind_hint, label) = match resolved {
            Ok(v) => v,
            Err((label, err)) => {
                let _ = tx.send(EngineEvent::MediaSaved {
                    label,
                    result: Err(err),
                    from_modal,
                });
                return;
            }
        };

        let ws = crate::tools::workspace_root_from_config(&self.config).unwrap_or_else(|_| {
            std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
        });
        let save_root =
            crate::media_save::resolve_media_save_dir(&self.config.app.media_save_dir, &ws);

        tokio::spawn(async move {
            let res = tokio::task::spawn_blocking(move || {
                crate::media_save::save_media_file(
                    &src_path,
                    kind_hint,
                    custom_name.as_deref(),
                    &save_root,
                )
            })
            .await
            .map_err(|e| format!("Save task failed: {e}"))
            .and_then(|inner| inner.map_err(|e| e.to_string()));

            let _ = tx.send(EngineEvent::MediaSaved {
                label,
                result: res,
                from_modal,
            });
        });
    }

    pub(super) async fn handle_toggle_file_inline(&mut self, id: u64) {
        let sid = self.session.id.clone();
        let res =
            tokio::task::spawn_blocking(move || crate::file_registry::toggle_inline(&sid, id))
                .await;
        match res {
            Ok(Ok(Some(_))) => {
                self.persist_session_files().await;
                self.emit_files_updated();
                self.emit_estimated_token_usage();
            }
            Ok(Ok(None)) => {}
            Ok(Err(e)) => {
                self.emit_error(e.to_string()).await;
            }
            Err(e) => {
                self.emit_error(format!("Failed toggling file pin: {e}"))
                    .await;
            }
        }
    }

    pub(super) async fn handle_remove_file(&mut self, id: u64, is_dir: bool) {
        if crate::file_registry::remove_entry(&self.session.id, id, is_dir) {
            self.persist_session_files().await;
            self.emit_files_updated();
            self.emit_estimated_token_usage();
        }
    }

    pub(super) async fn collect_unsent_images(&mut self) -> CollectedPromptImages {
        let staging = Arc::clone(&self.attachments);

        let (ids, names, blobs, observed_rev, list) = tokio::task::spawn_blocking(move || {
            let mut ids = Vec::new();
            let mut names = Vec::new();
            let mut blobs = Vec::new();

            for entry in staging.take_queued_for_prompt() {
                if entry.is_external {
                    // External outputs (`Generated`, `Edited`, `VideoFrame`)
                    // stay on disk and are hydrated via `external_path` without
                    // duplicating their bytes into SQLite.
                    if entry.path.is_file() {
                        ids.push(entry.id);
                        names.push(entry.name);
                    }
                } else if let Ok(bytes) = std::fs::read(&entry.path) {
                    ids.push(entry.id);
                    names.push(entry.name);
                    blobs.push((entry.id, bytes));
                }
            }
            let observed_rev = staging.revision();
            let list = (!ids.is_empty()).then(|| staging.list_attachments());
            (ids, names, blobs, observed_rev, list)
        })
        .await
        .unwrap_or_default();

        if let Some(updated_list) = list {
            self.last_emitted_attachments_rev = observed_rev;
            let _ = self.tx.send(EngineEvent::AttachmentsUpdated(updated_list));
        }
        CollectedPromptImages {
            image_ids: (!ids.is_empty()).then_some(ids),
            image_names: (!names.is_empty()).then_some(names),
            blobs,
        }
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

    pub(super) async fn save_and_emit_chat(&mut self, new_images: Vec<(u64, Vec<u8>)>) {
        self.save_session_bg(new_images).await;
        self.emit_chat();
    }

    pub(super) async fn save_session_bg(&mut self, new_images: Vec<(u64, Vec<u8>)>) {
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
        let registry_meta = self.attachments.persisted_metadata_snapshot();
        let blobs_by_id: HashMap<u64, Vec<u8>> = new_images.into_iter().collect();
        let session_files = crate::file_registry::list_session_files(&id);
        let session_videos = crate::video_registry::list_session_videos(&id);
        let session_audios = crate::audio_registry::list_session_audios(&id);

        self.save_task = Some(tokio::task::spawn_blocking(move || {
            if let Err(e) = sessions.save(
                &id,
                custom_title.as_deref(),
                &model,
                &sys,
                ctx,
                &msgs,
                &[],
                is_fork,
                is_pinned,
            ) {
                error!("Failed to save session {id}: {e}");
            } else {
                if (!registry_meta.is_empty() || !blobs_by_id.is_empty())
                    && let Err(e) =
                        sessions.upsert_image_registry_with_blobs(&id, &registry_meta, &blobs_by_id)
                {
                    warn!("Failed to persist image registry metadata for session {id}: {e}");
                }
                if !session_files.is_empty()
                    && let Err(e) = sessions.save_session_files(&id, &session_files)
                {
                    warn!("Failed to persist attached files for session {id}: {e}");
                }
                if !session_videos.is_empty()
                    && let Err(e) = sessions.save_session_videos(&id, &session_videos)
                {
                    warn!("Failed to persist session videos for session {id}: {e}");
                }
                if !session_audios.is_empty()
                    && let Err(e) = sessions.save_session_audios(&id, &session_audios)
                {
                    warn!("Failed to persist session audios for session {id}: {e}");
                }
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
            let sent_image_ids: HashSet<u64> = data
                .messages
                .iter()
                .filter_map(|m| m.image_ids.as_ref())
                .flatten()
                .copied()
                .collect();

            let pinned_pages = sessions.load_pinned_pages(&data.id);
            let persisted_files = sessions.load_session_files(&data.id);
            crate::file_registry::restore_session(&data.id, persisted_files);
            let persisted_videos = sessions.load_session_videos(&data.id);
            crate::video_registry::restore_session(&data.id, persisted_videos);
            let persisted_audios = sessions.load_session_audios(&data.id);
            crate::audio_registry::restore_session(&data.id, persisted_audios);
            let registry_records = sessions.load_image_registry(&data.id);
            let _ =
                staging.restore_from_registry(&registry_records, &all_image_names, &sent_image_ids);
            let attachments_rev = staging.revision();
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
            let archon_knowledge =
                crate::tools::knowledge::load_archon_knowledge_snapshot(&cfg.knowledge);
            Ok((
                data,
                pinned_pages,
                attachments_rev,
                attachments,
                plan_tasks,
                knowledge_collections,
                tool_playbooks,
                archon_knowledge,
            ))
        })
        .await;

        match res {
            Ok((
                data,
                pinned_pages,
                attachments_rev,
                attachments,
                plan_tasks,
                knowledge_collections,
                tool_playbooks,
                archon_knowledge,
            )) => {
                self.abort_active_state();
                self.session.reset_transient_state();
                self.session.tools.reset();
                self.config.knowledge_collections = knowledge_collections;
                self.config.tool_playbooks = tool_playbooks;
                self.config.archon_knowledge = archon_knowledge;
                self.session.pinned_pages = pinned_pages;
                let _ = self
                    .tx
                    .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
                let _ = self.tx.send(EngineEvent::PinnedPagesUpdated(
                    self.session.pinned_pages.clone(),
                ));
                self.last_emitted_attachments_rev = attachments_rev;
                let _ = self.tx.send(EngineEvent::AttachmentsUpdated(attachments));

                self.session.custom_title = data.custom_title();
                self.session.is_fork = data.is_fork();
                self.session.id = data.id;
                self.attachments
                    .set_session_id(Some(self.session.id.clone()));
                self.emit_files_updated();
                self.emit_videos_updated();
                self.emit_audios_updated();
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
                self.session.messages = data.messages;
                // Todo #18: never replay pending tool calls on reload. Close any
                // unresolved tool calls so the conversation stays consistent (no
                // dangling functionCall) without re-running them.
                let closed = self.close_unresolved_tool_calls(
                    "Skipped tool call interrupted by session reload.",
                );
                if closed > 0 && model_switch_err.is_none() {
                    self.save_session_bg(Vec::new()).await;
                }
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
            let _ = sessions_for_pins.clone_session_files(&from_id, &to_id);
            let _ = sessions_for_pins.clone_session_videos(&from_id, &to_id);
            let _ = sessions_for_pins.clone_session_audios(&from_id, &to_id);
            crate::file_registry::clone_session(&from_id, &to_id);
            crate::video_registry::clone_session(&from_id, &to_id);
            crate::audio_registry::clone_session(&from_id, &to_id);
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
        let sent_image_ids: HashSet<u64> = self
            .session
            .messages
            .iter()
            .filter_map(|m| m.image_ids.as_ref())
            .flatten()
            .copied()
            .collect();

        let sessions = Arc::clone(&self.sessions);
        let staging = Arc::clone(&self.attachments);
        let new_session_id_for_reg = self.session.id.clone();
        let (image_blobs, attachments_rev, attachments) = tokio::task::spawn_blocking(move || {
            let keep_names: HashSet<&str> = all_image_names.iter().map(String::as_str).collect();
            let all_records = sessions.load_image_registry(&old_session_id);
            let filtered_records: Vec<_> = all_records
                .into_iter()
                .filter(|r| {
                    r.external_path
                        .as_deref()
                        .is_some_and(|p| !p.trim().is_empty())
                        || (r.seq_id > 0 && sent_image_ids.contains(&r.seq_id))
                        || keep_names.contains(r.name.as_str())
                })
                .collect();
            staging.set_session_id(Some(new_session_id_for_reg));
            let _ =
                staging.restore_from_registry(&filtered_records, &all_image_names, &sent_image_ids);
            let list = staging.list_attachments();
            let blobs: Vec<(u64, Vec<u8>)> = list
                .iter()
                .filter(|e| !e.is_external)
                .filter_map(|e| std::fs::read(&e.path).ok().map(|bytes| (e.id, bytes)))
                .collect();
            let rev = staging.revision();
            (blobs, rev, list)
        })
        .await
        .unwrap_or_default();

        self.last_emitted_attachments_rev = attachments_rev;
        let _ = self.tx.send(EngineEvent::AttachmentsUpdated(attachments));
        self.emit_files_updated();
        self.emit_videos_updated();
        self.emit_audios_updated();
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
        if let Ok((collections, playbooks, archon_knowledge)) =
            tokio::task::spawn_blocking(move || {
                let collections = if prompt_collections {
                    crate::tools::knowledge::load_collection_catalog(&settings)
                } else {
                    Vec::new()
                };
                let playbooks = crate::tools::knowledge::load_tool_playbooks_snapshot(&settings);
                let archon_knowledge =
                    crate::tools::knowledge::load_archon_knowledge_snapshot(&settings);
                (collections, playbooks, archon_knowledge)
            })
            .await
        {
            self.config.knowledge_collections = collections;
            self.config.tool_playbooks = playbooks;
            self.config.archon_knowledge = archon_knowledge;
        }
    }

    pub(super) async fn handle_reset_chat(&mut self) {
        info!("Resetting chat session");
        self.flush_save_task().await;
        self.abort_active_state();
        self.clear_attachments().await;

        self.session = ActiveSessionState::new();
        self.attachments
            .set_session_id(Some(self.session.id.clone()));
        self.emit_files_updated();
        self.emit_videos_updated();
        self.emit_audios_updated();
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
    use crate::tools::{
        AsyncTool, SessionToolState, ToolCall, ToolContext, ToolFunction, knowledge,
    };
    use serde_json::json;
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

    fn write_test_png(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        image::ImageBuffer::from_fn(2, 2, |_, _| image::Rgba([10u8, 20, 30, 255]))
            .save(&p)
            .unwrap();
        p
    }

    #[tokio::test]
    async fn sync_attachments_if_changed_emits_only_on_direct_staging_mutation() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        let src = write_test_png(tmp.path(), "direct.png");

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();

        // No mutation yet -> no event emitted.
        engine.sync_attachments_if_changed().await;
        assert!(ev_rx.try_recv().is_err());

        // Simulate a tool (e.g. `clipboard read_image`) mutating `ImageStaging` directly.
        engine.attachments.import_file(&src).unwrap();
        engine.sync_attachments_if_changed().await;

        let ev = ev_rx
            .try_recv()
            .expect("expected AttachmentsUpdated after direct mutation");
        match ev {
            EngineEvent::AttachmentsUpdated(list) => assert_eq!(list.len(), 1),
            other => panic!("unexpected event: {other:?}"),
        }

        // Subsequent sync with no new mutations is a no-op.
        engine.sync_attachments_if_changed().await;
        assert!(ev_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn clear_attachments_clears_staging_and_abort_preserves_sent_state() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        let src = write_test_png(tmp.path(), "shot.png");

        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();

        engine.attachments.import_file(&src).unwrap();
        let collected = engine.collect_unsent_images().await;
        assert_eq!(collected.image_ids, Some(vec![1]));
        assert_eq!(collected.image_names.as_ref().map(Vec::len), Some(1));
        assert_eq!(collected.blobs.len(), 1);
        assert!(engine.attachments.get_by_id(1).unwrap().sent);

        // Aborting inflight state must NOT re-queue already-sent images.
        engine.abort_active_state();
        let again = engine.collect_unsent_images().await;
        assert!(again.image_ids.is_none());
        assert!(again.image_names.is_none());
        assert!(again.blobs.is_empty());

        // Clearing attachments removes staged files cleanly.
        engine.clear_attachments().await;
        assert!(engine.attachments.attachment_paths().is_empty());
    }

    #[tokio::test]
    async fn load_session_restores_registry_with_external_outputs_and_lineage() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        let src_att = write_test_png(tmp.path(), "user_input.png");
        let gen_out = write_test_png(tmp.path(), "Krea2_00001_.png");

        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
        let saved_session_id = engine.session.id.clone();

        // Stage #1 (import) and register #2 (external generated image with parent_id = 1).
        engine.attachments.import_file(&src_att).unwrap();
        let collected = engine.collect_unsent_images().await;
        let gen_entry = engine
            .attachments
            .register_external(&gen_out, crate::attachments::ImageKind::Generated, Some(1))
            .unwrap();
        assert_eq!(gen_entry.id, 2);

        engine.session.messages.push(ChatMessage {
            images: None,
            image_ids: collected.image_ids,
            image_names: collected.image_names,
            ..ChatMessage::new("user", "generate from this")
        });
        engine.save_session_bg(collected.blobs).await;
        engine.flush_save_task().await;

        // Reset into a brand new empty session.
        engine.handle_reset_chat().await;
        assert!(engine.attachments.list_attachments().is_empty());

        // Reload the saved session and verify both #1 and #2 come back intact.
        engine.handle_load_session(saved_session_id).await;
        let restored = engine.attachments.list_attachments();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].id, 1);
        assert_eq!(restored[0].kind, crate::attachments::ImageKind::Import);
        assert!(!restored[0].is_external);
        assert_eq!(restored[1].id, 2);
        assert_eq!(restored[1].kind, crate::attachments::ImageKind::Generated);
        assert_eq!(restored[1].parent_id, Some(1));
        assert!(restored[1].is_external);
        assert_eq!(
            engine
                .attachments
                .latest_by_kind(crate::attachments::ImageKind::Generated)
                .map(|e| e.path),
            Some(dunce::canonicalize(&gen_out).unwrap())
        );
        // Restored inline attachment #1 is marked already sent so it won't re-send.
        let unsent = engine.collect_unsent_images().await;
        assert!(unsent.image_names.is_none());
        assert!(unsent.blobs.is_empty());
    }

    #[tokio::test]
    async fn toggle_image_queued_and_remove_image_manage_prompt_tray_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        let src_att = write_test_png(tmp.path(), "user.png");
        let gen_out = write_test_png(tmp.path(), "Krea2_00002_.png");

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();

        engine.attachments.import_file(&src_att).unwrap(); // #1 (queued)
        engine
            .attachments
            .register_external(&gen_out, crate::attachments::ImageKind::Generated, None)
            .unwrap(); // #2 (catalog-only)

        // Unqueue #1, queue #2 (external generated image).
        engine.handle_toggle_image_queued(1).await;
        engine.handle_toggle_image_queued(2).await;

        let collected = engine.collect_unsent_images().await;
        assert_eq!(collected.image_ids, Some(vec![2]));
        assert_eq!(
            collected.image_names,
            Some(vec!["Krea2_00002_.png".to_string()])
        );
        assert!(
            collected.blobs.is_empty(),
            "external images queued into prompt tray must not duplicate bytes into SQLite blobs"
        );

        // Drain events and test single-item removal.
        while ev_rx.try_recv().is_ok() {}
        engine.handle_remove_image(1).await;
        assert_eq!(engine.attachments.list_attachments().len(), 1);
        assert_eq!(engine.attachments.list_attachments()[0].id, 2);
        let ev = ev_rx
            .try_recv()
            .expect("expected AttachmentsUpdated after remove");
        assert!(matches!(ev, EngineEvent::AttachmentsUpdated(list) if list.len() == 1));
    }

    #[tokio::test]
    async fn remove_and_clear_protect_visible_sent_images_while_allowing_pruned_and_ref_removal() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.app.max_inline_image_turns = 1; // Only latest 1 image turn is visible.
        let img1 = write_test_png(tmp.path(), "one.png");
        let img2 = write_test_png(tmp.path(), "two.png");
        let gen_out = write_test_png(tmp.path(), "Krea2_00009_.png");

        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
        let sid = engine.session.id.clone();

        // Turn 1 sends #1.
        engine.attachments.import_file(&img1).unwrap();
        let c1 = engine.collect_unsent_images().await;
        engine.session.messages.push(ChatMessage {
            image_ids: c1.image_ids,
            image_names: c1.image_names,
            ..ChatMessage::new("user", "first")
        });
        engine.save_session_bg(c1.blobs).await;

        // Turn 2 sends #2 -> #1 is now pruned, #2 is visible!
        engine.attachments.import_file(&img2).unwrap();
        let c2 = engine.collect_unsent_images().await;
        engine.session.messages.push(ChatMessage {
            image_ids: c2.image_ids,
            image_names: c2.image_names,
            ..ChatMessage::new("user", "second")
        });
        // #3 is a ref-only generated image.
        engine
            .attachments
            .register_external(&gen_out, crate::attachments::ImageKind::Generated, Some(2))
            .unwrap();
        engine.save_session_bg(c2.blobs).await;
        engine.flush_save_task().await;

        // Trying to remove visible #2 must be disallowed.
        engine.handle_remove_image(2).await;
        assert!(engine.attachments.get_by_id(2).is_some());

        // Removing pruned #1 is allowed and also deletes it from SQLite.
        engine.handle_remove_image(1).await;
        assert!(engine.attachments.get_by_id(1).is_none());

        // ClearImages (`Ctrl+X`) removes ref-only #3 while preserving visible #2.
        engine.handle_clear_images().await;
        let remaining = engine.attachments.list_attachments();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, 2);

        // Reloading the session confirms #1 and #3 stay removed and #2 survives.
        engine.handle_load_session(sid).await;
        let reloaded = engine.attachments.list_attachments();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].id, 2);
    }

    #[tokio::test]
    async fn reload_restores_sent_state_on_external_generated_image() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        let gen_out = write_test_png(tmp.path(), "Krea2_sent_.png");

        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
        let sid = engine.session.id.clone();

        engine
            .attachments
            .register_external(&gen_out, crate::attachments::ImageKind::Generated, None)
            .unwrap();
        engine.handle_toggle_image_queued(1).await;
        let collected = engine.collect_unsent_images().await;
        engine.session.messages.push(ChatMessage {
            image_ids: collected.image_ids,
            image_names: collected.image_names,
            ..ChatMessage::new("user", "inspect generated")
        });
        engine.save_session_bg(collected.blobs).await;
        engine.flush_save_task().await;

        engine.handle_reset_chat().await;
        engine.handle_load_session(sid).await;

        let entry = engine.attachments.get_by_id(1).unwrap();
        assert!(entry.is_external);
        assert!(
            entry.sent,
            "sent external image must retain sent=true after reload"
        );
    }

    #[tokio::test]
    async fn load_session_does_not_replay_pending_tool_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());

        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new(cfg.startup_model(), cfg, ev_tx).unwrap();
        let sid = engine.session.id.clone();

        // A turn that ended with an assistant tool call but no tool result —
        // the state you'd have if you quit mid-tool-execution.
        engine
            .session
            .messages
            .push(ChatMessage::new("user", "generate"));
        engine.session.messages.push(ChatMessage {
            tool_calls: Some(vec![ToolCall {
                function: ToolFunction {
                    name: "read_file".into(),
                    arguments: json!({ "file_path": "a.txt" }),
                },
                thought_signature: None,
            }]),
            ..ChatMessage::new("assistant", "")
        });
        engine.save_session_bg(Vec::new()).await;
        engine.flush_save_task().await;

        engine.handle_reset_chat().await;
        engine.handle_load_session(sid).await;

        // The pending tool call must NOT be re-queued for execution.
        assert!(engine.inflight.tools.pending_tools.is_empty());
        // Instead it is closed as declined so the conversation stays consistent.
        let last = engine.session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        assert!(last.is_declined);
    }
}
