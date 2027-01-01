use super::{
    ActiveModal, MsgUiState, PendingTruncatedUi, SessionToolHistoryEntry, SessionView, TuiApp,
};
use crate::engine::EngineEvent;
use crate::session::{ChatMessage, SessionSummary, ThoughtPart};
use crate::tools::ToolCall;

fn merge_session_tool_history(
    mut merged: Vec<String>,
    session_tools: &[SessionToolHistoryEntry],
    limit: usize,
) -> Vec<String> {
    let mut anchor_offsets: std::collections::HashMap<Option<&str>, usize> =
        std::collections::HashMap::new();

    for entry in session_tools {
        merged.retain(|existing| existing != &entry.command);
        let anchor_key = entry.after_prompt.as_deref();
        let offset = anchor_offsets.entry(anchor_key).or_insert(0);
        if let Some(anchor) = anchor_key
            && let Some(pos) = merged.iter().position(|e| e == anchor)
        {
            let insert_at = (pos + 1 + *offset).min(merged.len());
            merged.insert(insert_at, entry.command.clone());
        } else {
            merged.push(entry.command.clone());
        }
        *offset += 1;
    }

    if limit > 0 && merged.len() > limit {
        let excess = merged.len() - limit;
        merged.drain(..excess);
    }
    merged
}

impl TuiApp {
    fn clamp_state_context_idx(&mut self) {
        let total = self.total_context_count();
        if total == 0 {
            self.state_context_idx = 0;
            self.state_scroll = 0;
            self.inline_images.clear_modal_preview();
        } else {
            self.state_context_idx = self.state_context_idx.min(total - 1);
        }
    }

    pub(super) fn handle_engine_event(&mut self, ev: EngineEvent) {
        match ev {
            EngineEvent::AttachmentsUpdated(list) => {
                self.attachments = list;
                self.clamp_state_context_idx();
            }
            EngineEvent::VideosUpdated(list) => {
                self.video_attachments = list;
                self.clamp_state_context_idx();
            }
            EngineEvent::AudiosUpdated(list) => {
                self.audio_attachments = list;
                self.clamp_state_context_idx();
            }
            EngineEvent::FilesUpdated(list) => {
                self.file_attachments = list;
                self.clamp_state_context_idx();
            }
            EngineEvent::ChatUpdated {
                session_id,
                is_fork,
                is_pinned,
                messages,
                queued_messages,
                num_ctx,
                ..
            } => {
                self.on_chat_updated(
                    session_id,
                    is_fork,
                    is_pinned,
                    messages,
                    queued_messages,
                    num_ctx,
                );
            }
            EngineEvent::QueuedInterjectionsUpdated(queued) => {
                self.queued_messages = queued;
                self.auto_scroll_if_at_bottom();
            }
            EngineEvent::StreamStarted => {
                self.on_stream_started();
            }
            EngineEvent::StreamThoughtChunk(c) => {
                if self.streaming_text.is_empty() {
                    self.streaming_thought.push_str(&c);
                }
            }
            EngineEvent::StreamChunk(c) => {
                if self.streaming_text.is_empty() && !c.is_empty() {
                    self.streaming_thought.clear();
                }
                self.streaming_text.push_str(&c);
                self.stream_dirty = true;
            }
            EngineEvent::StreamDone {
                prompt_tokens,
                eval_tokens,
                tool_calls,
                ..
            } => {
                if tool_calls.is_empty() {
                    self.active_turn_skill = None;
                }
                self.finish_stream();
                let reported_tokens = prompt_tokens.saturating_add(eval_tokens);
                if reported_tokens > 0 {
                    self.used_tokens = reported_tokens;
                    self.used_tokens_estimated = false;
                }
            }
            EngineEvent::StreamError(err) => {
                self.active_turn_skill = None;
                self.on_stream_error(err);
            }
            EngineEvent::Error(err) => {
                self.active_turn_skill = None;
                self.push_error_message(err);
            }
            EngineEvent::ToolStarted { summary, label } => {
                let label_suffix = label
                    .as_deref()
                    .map(|l| format!(" {l}"))
                    .unwrap_or_default();
                self.active_tool_status = Some(format!("⚙ {summary}{label_suffix} ..."));
                self.auto_scroll_if_at_bottom();
            }
            EngineEvent::ModelToolExecuted(call) => {
                self.record_session_tool_call(&call);
            }
            EngineEvent::ToolCompleted
            | EngineEvent::ToolExecFinished(..)
            | EngineEvent::HookCompleted { .. }
            | EngineEvent::HooksFinished { .. } => {
                self.active_tool_status = None;
            }
            EngineEvent::ToolApprovalRequested {
                formatted_preview,
                index,
                total,
            } => {
                self.pending_tool = Some((formatted_preview, index, total));
                self.tool_feedback.clear();
                self.tool_scroll = 0;
                self.modal = ActiveModal::ToolApproval;
            }
            EngineEvent::TruncatedToolResolutionRequested {
                tool_name,
                summary,
                preview,
                raw_bytes,
                max_size,
                full_cap_bytes,
                index,
                total,
            } => {
                self.active_tool_status = None;
                self.pending_truncated = Some(PendingTruncatedUi {
                    tool_name,
                    summary,
                    preview,
                    raw_bytes,
                    max_size,
                    full_cap_bytes,
                    index,
                    total,
                    collapsed: true,
                    unfolded: false,
                    scroll: 0,
                });
                self.truncated_guide_prompt.clear();
                self.tool_scroll = 0;
                self.modal = ActiveModal::TruncatedTool;
            }
            EngineEvent::ToolCondensed(_) | EngineEvent::ChatCompacted { .. } => {}
            EngineEvent::TokenUsageUpdated {
                tokens,
                is_estimate,
                session_input_tokens,
                session_output_tokens,
            } => {
                self.used_tokens = tokens;
                self.used_tokens_estimated = is_estimate;
                self.session_input_tokens = session_input_tokens;
                self.session_output_tokens = session_output_tokens;
            }
            EngineEvent::SessionsListed(list) => {
                self.on_sessions_listed(list);
            }
            EngineEvent::PromptHistoryLoaded(history) => {
                // Avoid clobbering the cursor while the user is actively stepping through history.
                if self.prompt_history_idx.is_none() {
                    self.prompt_history = merge_session_tool_history(
                        history,
                        &self.session_tool_history,
                        self.config.app.prompt_history_limit,
                    );
                }
            }
            EngineEvent::SkillsUpdated(skills) => {
                self.config.skills = skills;
            }
            EngineEvent::MemoryUpdated(memory) => {
                self.config.memory = memory;
            }
            EngineEvent::ModelConfigUpdated {
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                self.model = model;
                self.num_ctx = num_ctx;
                self.max_tool_output_size = max_tool_output_size;
                if let Some(idx) = self.config.models.iter().position(|m| m.name == self.model) {
                    self.model_idx = idx;
                }
            }
            EngineEvent::CwdChanged(path) => {
                self.config.workspace = Some(path);
            }
            EngineEvent::SessionToolsUpdated(session_tools) => {
                self.session_tools = session_tools;
            }
            EngineEvent::PinnedPagesUpdated(pages) => {
                self.pinned_pages = pages;
                self.clamp_state_context_idx();
            }
            EngineEvent::MessagePreserveUpdated {
                msg_idx,
                preserve_on_compact,
            } => {
                if let Some(msg) = self.messages.get_mut(msg_idx) {
                    msg.preserve_on_compact = preserve_on_compact;
                }
            }
            EngineEvent::WorkflowStep { skill, .. } => {
                // Step banners are persisted in session messages by CoreEngine
                // (as non-context `local` messages) so `ChatUpdated` never
                // overwrites them. Update the state modal's active skill here.
                self.active_turn_skill = Some(skill);
            }
            EngineEvent::WorkflowCompleted { .. } => {
                self.active_turn_skill = None;
            }
            EngineEvent::WorkflowFailed { .. } => {
                self.active_turn_skill = None;
            }
            EngineEvent::PlanUpdated { .. } => {}
            EngineEvent::BackgroundTasksUpdated(tasks) => {
                self.background_tasks = tasks;
            }
            EngineEvent::MediaSaved {
                label,
                result,
                from_modal,
            } => match result {
                Ok(saved) => {
                    let msg = crate::media_save::format_save_summary(&label, &saved);
                    if from_modal && self.modal == ActiveModal::State {
                        self.state_status_msg = Some(msg);
                    } else {
                        self.push_local_message("/save", msg);
                    }
                }
                Err(err) => {
                    let msg = format!("Save failed ({label}): {err}");
                    if from_modal && self.modal == ActiveModal::State {
                        self.state_status_msg = Some(msg);
                    } else {
                        self.push_error_message(msg);
                    }
                }
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_chat_updated(
        &mut self,
        session_id: String,
        is_fork: bool,
        is_pinned: bool,
        messages: Vec<ChatMessage>,
        queued_messages: Vec<ChatMessage>,
        num_ctx: u32,
    ) {
        let session_changed = self.session_id != session_id;
        self.session_id = session_id;
        self.session_is_fork = is_fork;
        self.session_is_pinned = is_pinned;

        if session_changed {
            self.inline_images.clear();
            self.embedded_images.clear();
        } else {
            self.inline_images.on_messages_changed();
        }

        let is_reset_or_reload = session_changed
            || messages.len() < self.messages.len()
            || self
                .messages
                .iter()
                .zip(messages.iter())
                .any(|(old, new)| old != new);

        let prev_msg_count =
            if is_reset_or_reload {
                if session_changed || messages.is_empty() {
                    self.active_turn_skill = None;
                    self.clear_session_tool_history();
                }
                self.msg_states.clear();
                self.styled_messages.clear();
                self.copied_code_flash = None;
                if self.fork_flash.is_some_and(|(idx, exp)| {
                    idx >= messages.len() || std::time::Instant::now() >= exp
                }) {
                    self.fork_flash = None;
                }
                if self.preserve_flash.is_some_and(|(idx, exp)| {
                    idx >= messages.len() || std::time::Instant::now() >= exp
                }) {
                    self.preserve_flash = None;
                }
                0
            } else {
                self.msg_states.truncate(self.messages.len());
                self.styled_messages.truncate(self.messages.len());
                self.messages.len()
            };

        self.messages = messages;
        self.queued_messages = queued_messages;
        self.finish_stream();
        self.streaming_text.clear();
        self.streaming_thought.clear();
        self.num_ctx = num_ctx;
        let total_slots = self.messages.len() + 1 + self.queued_messages.len();
        self.msg_states.resize(total_slots, MsgUiState::default());

        let workspace_root = self.workspace_root();
        for (i, m) in self.messages.iter().enumerate().skip(prev_msg_count) {
            let auto_expand_image_tool = m.role == "tool"
                && !m.is_error
                && matches!(m.tool_name.as_deref(), Some("browser"))
                && super::images::text_has_existing_local_image(&m.content, &workspace_root);
            if matches!(m.role.as_str(), "tool" | "hook") && !auto_expand_image_tool {
                self.msg_states[i].collapsed = true;
            }
        }
        if session_changed {
            // Loading a different session is an explicit context switch — show its tail.
            self.scroll_to_bottom();
        } else if is_reset_or_reload || self.messages.last().is_some_and(|m| m.role == "error") {
            // In-place content updates: only follow the tail if we're already at the bottom.
            self.auto_scroll_if_at_bottom();
        }
    }

    fn record_session_tool_call(&mut self, call: &ToolCall) {
        if !self.config.records_tool_in_history(&call.function.name) {
            return;
        }
        let command = crate::tools::format_manual_tool_call(call);
        if command.trim().is_empty() {
            return;
        }

        let after_prompt = self
            .prompt_history
            .iter()
            .rev()
            .find(|entry| {
                !self
                    .session_tool_history
                    .iter()
                    .any(|s| &s.command == *entry)
            })
            .cloned();

        self.session_tool_history
            .retain(|entry| entry.command != command);
        self.session_tool_history.push(SessionToolHistoryEntry {
            command: command.clone(),
            after_prompt,
        });

        let limit = self.config.app.prompt_history_limit;
        if limit > 0 && self.session_tool_history.len() > limit {
            let excess = self.session_tool_history.len() - limit;
            self.session_tool_history.drain(..excess);
        }

        if self.prompt_history_idx.is_none() {
            self.prompt_history.retain(|entry| entry != &command);
            self.prompt_history.push(command);
            if limit > 0 && self.prompt_history.len() > limit {
                let excess = self.prompt_history.len() - limit;
                self.prompt_history.drain(..excess);
            }
        }
    }

    fn clear_session_tool_history(&mut self) {
        if self.session_tool_history.is_empty() {
            return;
        }
        let to_remove: std::collections::HashSet<String> = self
            .session_tool_history
            .drain(..)
            .map(|entry| entry.command)
            .collect();
        self.prompt_history
            .retain(|entry| !to_remove.contains(entry));
        if self
            .prompt_history_idx
            .is_some_and(|idx| idx >= self.prompt_history.len())
        {
            self.prompt_history_idx = None;
        }
    }

    fn on_stream_started(&mut self) {
        self.is_streaming = true;
        self.active_tool_status = None;
        self.streaming_text.clear();
        self.streaming_thought.clear();
        self.stream_cache.clear();
        self.stream_dirty = true;
        self.spinner_started_at = Some(std::time::Instant::now());
        self.auto_scroll_if_at_bottom();
    }

    fn on_stream_error(&mut self, err: String) {
        let partial = std::mem::take(&mut self.streaming_text);
        let partial_thought = std::mem::take(&mut self.streaming_thought);
        self.finish_stream();
        let had_text = !partial.trim().is_empty();
        let had_thought = !partial_thought.trim().is_empty();
        if had_text || had_thought {
            let final_content = if had_text {
                format!("{partial}\n\n*[Stream interrupted]*")
            } else {
                String::from("*[Stream interrupted]*")
            };
            self.messages.push(ChatMessage {
                thoughts: had_thought.then(|| {
                    vec![ThoughtPart {
                        text: Some(partial_thought),
                        thought_signature: None,
                    }]
                }),
                ..ChatMessage::new("assistant", final_content)
            });
        }
        self.push_error_message(err);
    }

    fn on_sessions_listed(&mut self, list: Vec<SessionSummary>) {
        self.sessions = list;
        if self.sessions_modal_just_opened {
            self.sessions_modal_just_opened = false;
            if let Some(active) = self
                .sessions
                .iter()
                .find(|s| !self.session_id.is_empty() && s.id == self.session_id)
            {
                self.session_view = if active.pinned {
                    SessionView::Pinned
                } else {
                    SessionView::Recent
                };
            }
            let filtered = self.filtered_sessions();
            self.session_idx = filtered
                .iter()
                .position(|s| !self.session_id.is_empty() && s.id == self.session_id)
                .unwrap_or(0);
        } else {
            let filtered_len = self.filtered_sessions().len();
            self.session_idx = self.session_idx.min(filtered_len.saturating_sub(1));
        }
    }

    pub(super) fn finish_stream(&mut self) {
        self.is_streaming = false;
        self.active_tool_status = None;
        self.spinner_started_at = None;
        self.stream_cache.clear();
        self.stream_dirty = false;
        // The turn ended on its own — a pending cancel confirmation is stale.
        if self.modal == ActiveModal::ConfirmCancel {
            self.modal = ActiveModal::None;
        }
    }

    pub(super) fn push_error_message(&mut self, err: String) {
        self.messages.push(ChatMessage::new("error", err));
        let total_slots = self.messages.len() + 1 + self.queued_messages.len();
        self.msg_states.resize(total_slots, MsgUiState::default());
        self.auto_scroll_if_at_bottom();
    }

    pub(super) fn push_local_message(&mut self, tool_name: &str, content: String) {
        self.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some(tool_name.to_string()),
            ..ChatMessage::new("local", content)
        });
        let total_slots = self.messages.len() + 1 + self.queued_messages.len();
        self.msg_states.resize(total_slots, MsgUiState::default());
        self.auto_scroll_if_at_bottom();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::{Config, Memory};
    use crate::engine::EngineCommand;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc;

    #[test]
    fn esc_during_streaming_opens_confirm_dialog_and_enter_cancels() {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("qwen3.8:27b".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::None;
        app.is_streaming = true;

        // First Esc opens the confirmation dialog instead of cancelling immediately.
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::ConfirmCancel);
        assert!(matches!(
            cmd_rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        // Esc dismisses the dialog without cancelling.
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::None);
        assert!(matches!(
            cmd_rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        // Reopen and confirm with Enter — CancelStream is sent.
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::None);
        assert!(matches!(cmd_rx.try_recv(), Ok(EngineCommand::CancelStream)));

        // A stream that ends on its own closes a stale dialog.
        app.is_streaming = true;
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, ActiveModal::ConfirmCancel);
        app.finish_stream();
        assert_eq!(app.modal, ActiveModal::None);
    }

    #[test]
    fn cwd_changed_event_updates_config_without_resetting_session_state() {
        let cfg = Config {
            workspace: Some("/tmp/dir-a".into()),
            memory: Memory::new(vec!["global fact".into()], true),
            ..Default::default()
        };

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("qwen3.8:27b".into(), cfg, cmd_tx);
        app.sessions.push(SessionSummary {
            id: "existing_sess".into(),
            title: "Existing".into(),
            messages: 3,
            pinned: false,
        });

        app.handle_engine_event(EngineEvent::CwdChanged("/tmp/dir-b".into()));

        assert_eq!(app.config.workspace.as_deref(), Some("/tmp/dir-b"));
        assert_eq!(app.sessions.len(), 1);
        assert_eq!(app.memory_draft.items, vec!["global fact"]);
    }

    #[test]
    fn workflow_events_track_active_step_skill_without_duplicating_chat_messages() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("qwen3.8:27b".into(), Config::default(), cmd_tx);

        // WorkflowStep updates active_turn_skill to the step's skill (so the
        // state modal displays it) and does not push ephemeral local messages that
        // ChatUpdated would overwrite.
        app.handle_engine_event(EngineEvent::WorkflowStep {
            name: "ship".into(),
            label: "implement".into(),
            skill: "coder".into(),
            index: 1,
            total: 3,
            iteration: 0,
        });
        assert_eq!(app.active_turn_skill.as_deref(), Some("coder"));
        assert!(app.messages.is_empty());

        app.handle_engine_event(EngineEvent::WorkflowStep {
            name: "ship".into(),
            label: "review".into(),
            skill: "review".into(),
            index: 2,
            total: 3,
            iteration: 1,
        });
        assert_eq!(app.active_turn_skill.as_deref(), Some("review"));

        // WorkflowCompleted clears active_turn_skill.
        app.handle_engine_event(EngineEvent::WorkflowCompleted {
            name: "ship".into(),
            iterations: 1,
        });
        assert!(app.active_turn_skill.is_none());

        // WorkflowFailed also clears active_turn_skill (error message is
        // emitted via ChatUpdated by CoreEngine to avoid duplicates).
        app.active_turn_skill = Some("review".into());
        app.handle_engine_event(EngineEvent::WorkflowFailed {
            name: "ship".into(),
            reason: "stalled".into(),
        });
        assert!(app.active_turn_skill.is_none());
        assert!(app.messages.is_empty());
    }

    #[test]
    fn tool_messages_with_existing_local_image_stay_collapsed() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("image_gen_00001_.png");
        image::ImageBuffer::from_fn(8, 8, |_, _| image::Rgba([255u8, 0, 0, 255]))
            .save(&img_path)
            .unwrap();

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let cfg = Config {
            workspace: Some(dir.path().to_string_lossy().into_owned()),
            ..Default::default()
        };
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);

        let messages = vec![
            ChatMessage::new_tool(
                "read_file",
                format!("README mentions {}", img_path.display()),
                false,
                false,
            ),
            ChatMessage::new_hook("repo_map:tree", img_path.display().to_string(), false),
            ChatMessage::new_tool(
                "image_gen",
                format!(
                    "Generated 1 image(s) via ComfyUI.\n\n  image: {}",
                    img_path.display()
                ),
                false,
                false,
            ),
        ];

        app.handle_engine_event(EngineEvent::ChatUpdated {
            session_id: "sess-img".into(),
            session_title: "Image Session".into(),
            is_fork: false,
            is_pinned: false,
            messages,
            queued_messages: Vec::new(),
            num_ctx: 8192,
        });

        assert!(
            app.msg_states[0].collapsed,
            "read_file mentioning an existing workspace image must stay collapsed"
        );
        assert!(
            app.msg_states[1].collapsed,
            "hook output mentioning an existing workspace image must stay collapsed"
        );
        assert!(
            app.msg_states[2].collapsed,
            "image_gen tool output should collapse like all other tools; the assistant response renders the image"
        );
    }

    #[test]
    fn background_tasks_updated_does_not_clobber_active_stream() {
        use crate::engine::BackgroundTaskSnapshot;
        use tokio::sync::mpsc;

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        // Start a stream and push partial output.
        app.handle_engine_event(EngineEvent::StreamStarted);
        app.handle_engine_event(EngineEvent::StreamChunk("Hello ".into()));
        assert!(app.is_streaming);
        assert_eq!(app.streaming_text, "Hello ");

        let snap = BackgroundTaskSnapshot {
            id: "bg-1".into(),
            session_id: "sess-1".into(),
            tool_name: "image_gen:txt2img".into(),
            label: "txt2img [a cabin]".into(),
            status: "sampling... 5s elapsed".into(),
            elapsed_secs: 5,
        };
        app.handle_engine_event(EngineEvent::BackgroundTasksUpdated(vec![snap.clone()]));
        assert_eq!(app.background_tasks, vec![snap]);
        assert!(app.is_streaming, "stream state must remain active");
        assert_eq!(app.streaming_text, "Hello ");

        // Clearing active tasks when finished leaves the stream untouched too.
        app.handle_engine_event(EngineEvent::BackgroundTasksUpdated(Vec::new()));
        assert!(app.background_tasks.is_empty());
        assert!(app.is_streaming);
        assert_eq!(app.streaming_text, "Hello ");
    }

    #[test]
    fn passive_events_do_not_yank_scrolled_up_user_back_to_bottom() {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        // Establish a scrollable conversation (content taller than the viewport).
        app.chat_area = ratatui::layout::Rect::new(0, 0, 80, 30);
        app.total_chat_lines = 100;
        let max_scroll = app.max_chat_scroll();
        assert!(max_scroll > 0, "test needs a scrollable conversation");

        // Case 1: user is at the bottom (following the tail) → passive event keeps following.
        app.follow_tail = true;
        app.chat_scroll = max_scroll;
        app.handle_engine_event(EngineEvent::ToolStarted {
            summary: "read_file".into(),
            label: None,
        });
        assert!(
            app.follow_tail,
            "should keep following the tail when already at the bottom"
        );

        // Case 2: user scrolled up to read earlier content → passive event must NOT yank them back.
        app.follow_tail = false;
        app.chat_scroll = 5; // reading early in the conversation
        let scroll_before = app.chat_scroll;
        app.handle_engine_event(EngineEvent::ToolStarted {
            summary: "read_file".into(),
            label: None,
        });
        assert!(
            !app.follow_tail,
            "must not re-enable tail-following after the user scrolled up"
        );
        assert_eq!(
            app.chat_scroll, scroll_before,
            "scroll position must be preserved while reading earlier content"
        );
    }

    #[test]
    fn prompt_history_event_updates_unless_browsing_and_chat_updated_does_not_backfill() {
        use crate::config::Config;
        use tokio::sync::mpsc;

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        // ChatUpdated must not backfill prompt_history from session messages.
        app.handle_engine_event(EngineEvent::ChatUpdated {
            session_id: "s1".into(),
            session_title: "Old".into(),
            is_fork: false,
            is_pinned: false,
            messages: vec![ChatMessage::new("user", "old session prompt")],
            queued_messages: Vec::new(),
            num_ctx: 8192,
        });
        assert!(app.prompt_history.is_empty());

        // PromptHistoryLoaded populates history when not actively cycling.
        app.handle_engine_event(EngineEvent::PromptHistoryLoaded(vec![
            "from-a".into(),
            "from-b".into(),
        ]));
        assert_eq!(app.prompt_history, vec!["from-a", "from-b"]);

        // While actively browsing history, a background refresh must not clobber it.
        app.prompt_history_idx = Some(0);
        app.handle_engine_event(EngineEvent::PromptHistoryLoaded(vec!["new-only".into()]));
        assert_eq!(app.prompt_history, vec!["from-a", "from-b"]);
    }

    #[test]
    fn save_slash_command_dispatches_handles_custom_names_and_latest_fallback() {
        use crate::attachments::{ImageAttachment, ImageKind};
        use crate::audio_registry::{AudioAttachment, AudioKind};
        use crate::engine::SaveMediaTarget;
        use crate::video_registry::{VideoAttachment, VideoKind};
        use std::fs;

        let tmp = tempfile::tempdir().unwrap();
        let img_path = tmp.path().join("gen.png");
        let vid_path = tmp.path().join("clip.mp4");
        let aud_path = tmp.path().join("track.flac");
        fs::write(&img_path, b"png").unwrap();
        fs::write(&vid_path, b"mp4").unwrap();
        fs::write(&aud_path, b"flac").unwrap();

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.attachments.push(ImageAttachment {
            id: 1,
            path: img_path.clone(),
            name: "gen.png".into(),
            kind: ImageKind::Generated,
            mime: "image/png".into(),
            dimensions: (64, 64),
            size_kb: 1,
            parent_id: None,
            is_external: true,
            content_hash: String::new(),
            queued_for_prompt: false,
            sent: true,
            pinned: false,
        });
        app.video_attachments.push(VideoAttachment {
            id: 2,
            path: vid_path.clone(),
            name: "clip.mp4".into(),
            kind: VideoKind::Generated,
            parent_id: None,
            meta: Default::default(),
            queued_for_prompt: false,
            sent: true,
        });
        app.audio_attachments.push(AudioAttachment {
            id: 3,
            path: aud_path.clone(),
            name: "track.flac".into(),
            kind: AudioKind::Generated,
            parent_id: None,
            meta: Default::default(),
            queued_for_prompt: false,
            sent: true,
        });

        let next_save = |rx: &mut mpsc::UnboundedReceiver<EngineCommand>| loop {
            match rx.try_recv().expect("expected SaveMedia command") {
                EngineCommand::RecordPromptHistory(_) => continue,
                other => return other,
            }
        };

        // Explicit image handle + custom name
        assert!(!app.handle_slash_command("/save i#1 hero_banner", "save i#1 hero_banner"));
        match next_save(&mut cmd_rx) {
            EngineCommand::SaveMedia {
                target,
                custom_name,
                from_modal,
            } => {
                assert_eq!(target, SaveMediaTarget::ImageHandle(1));
                assert_eq!(custom_name.as_deref(), Some("hero_banner"));
                assert!(!from_modal);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Video handle
        assert!(!app.handle_slash_command("/save v#2", "save v#2"));
        match next_save(&mut cmd_rx) {
            EngineCommand::SaveMedia {
                target,
                custom_name,
                from_modal,
            } => {
                assert_eq!(target, SaveMediaTarget::VideoHandle(2));
                assert!(custom_name.is_none());
                assert!(!from_modal);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Audio handle with quoted name
        assert!(!app.handle_slash_command("/save a#3 \"theme song\"", "save a#3 \"theme song\""));
        match next_save(&mut cmd_rx) {
            EngineCommand::SaveMedia {
                target,
                custom_name,
                ..
            } => {
                assert_eq!(target, SaveMediaTarget::AudioHandle(3));
                assert_eq!(custom_name.as_deref(), Some("theme song"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Bare `/save` picks one of the existing session media items instead of erroring
        assert!(!app.handle_slash_command("/save", "save"));
        assert!(matches!(
            next_save(&mut cmd_rx),
            EngineCommand::SaveMedia { .. }
        ));
    }

    #[test]
    fn context_modal_s_key_and_media_saved_event_feedback() {
        use crate::engine::SaveMediaTarget;
        use crate::external_files::MediaFileKind;
        use crate::media_save::SaveMediaResult;
        use crate::video_registry::{VideoAttachment, VideoKind};

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.video_attachments.push(VideoAttachment {
            id: 4,
            path: std::path::PathBuf::from("/tmp/clip.mp4"),
            name: "clip.mp4".into(),
            kind: VideoKind::Generated,
            parent_id: None,
            meta: Default::default(),
            queued_for_prompt: false,
            sent: true,
        });
        app.modal = ActiveModal::State;
        app.state_panel = super::super::StatePanel::Context;
        app.state_context_idx = 0;

        app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        assert_eq!(app.state_status_msg.as_deref(), Some("Saving v#4..."));
        match cmd_rx.try_recv().unwrap() {
            EngineCommand::SaveMedia {
                target,
                custom_name,
                from_modal,
            } => {
                assert_eq!(target, SaveMediaTarget::VideoHandle(4));
                assert!(custom_name.is_none());
                assert!(from_modal);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Result arriving while modal is still open updates `state_status_msg`.
        app.handle_engine_event(EngineEvent::MediaSaved {
            label: "v#4".into(),
            result: Ok(SaveMediaResult {
                dest_path: std::path::PathBuf::from("/saved/videos/clip.mp4"),
                kind: MediaFileKind::Video,
                already_saved: false,
                bytes: 123,
            }),
            from_modal: true,
        });
        assert_eq!(
            app.state_status_msg.as_deref(),
            Some("Saved v#4 -> /saved/videos/clip.mp4")
        );
        assert!(app.messages.is_empty());

        // Result arriving after modal is closed posts a `/save` local notice in chat.
        app.modal = ActiveModal::None;
        app.handle_engine_event(EngineEvent::MediaSaved {
            label: "v#4".into(),
            result: Ok(SaveMediaResult {
                dest_path: std::path::PathBuf::from("/saved/videos/clip.mp4"),
                kind: MediaFileKind::Video,
                already_saved: true,
                bytes: 123,
            }),
            from_modal: true,
        });
        assert_eq!(app.messages.len(), 1);
        assert_eq!(app.messages[0].tool_name.as_deref(), Some("/save"));
        assert!(app.messages[0].content.contains("already saved"));
    }

    #[test]
    fn right_click_on_embedded_video_offers_save_actual_video_path() {
        use crate::external_files::MediaFileKind;
        use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::None;
        app.chat_area = ratatui::layout::Rect::new(0, 0, 80, 30);
        let vid_path = std::path::PathBuf::from("/cache/videos/demo.mp4");
        app.embedded_images
            .push(super::super::images::EmbeddedImagePlacement {
                path: vid_path.clone(),
                kind: super::super::markdown::InlineMediaKind::Video,
                visual_y: 2,
                x_offset: 0,
                width: 20,
                height: 6,
                bounds: ratatui::layout::Size::new(20, 6),
            });

        // Right-click inside the embedded video placement (accounting for chat padding).
        let inner = app.chat_inner_area();
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Right),
            column: inner.x + 2,
            row: inner.y + 3,
            modifiers: KeyModifiers::NONE,
        });

        let menu = app.context_menu.as_ref().expect("context menu should open");
        assert!(
            menu.actions
                .contains(&super::super::ContextMenuAction::SaveMediaToOutput {
                    path: vid_path,
                    kind: MediaFileKind::Video,
                }),
            "expected SaveMediaToOutput with actual video path, got: {:?}",
            menu.actions
        );
    }

    #[test]
    fn allowlisted_model_tool_calls_are_session_only_and_survive_history_refresh() {
        use crate::engine::EngineCommand;
        use crate::tools::{ToolCall, ToolFunction};

        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut cfg = Config::default();
        cfg.app.tool_history_tools = vec!["image_gen".into()];
        let mut app = TuiApp::new("test-model".into(), cfg, cmd_tx);

        // Seed initial shared DB history.
        app.handle_engine_event(EngineEvent::PromptHistoryLoaded(vec!["draw a cat".into()]));

        // Non-allowlisted tool call is ignored.
        app.handle_engine_event(EngineEvent::ModelToolExecuted(ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: serde_json::json!({ "files": [{ "file_path": "src/main.rs" }] }),
            },
            thought_signature: None,
        }));
        assert_eq!(app.prompt_history, vec!["draw a cat"]);

        // Allowlisted tool call is appended in-memory without persisting to SQLite.
        app.handle_engine_event(EngineEvent::ModelToolExecuted(ToolCall {
            function: ToolFunction {
                name: "image_gen".into(),
                arguments: serde_json::json!({
                    "action": "txt2img",
                    "prompt": "cyberpunk cat",
                    "steps": 20
                }),
            },
            thought_signature: None,
        }));
        let expected_cmd = ":image_gen:txt2img prompt=\"cyberpunk cat\" steps=20";
        assert_eq!(app.prompt_history, vec!["draw a cat", expected_cmd]);
        assert!(
            cmd_rx.try_recv().is_err(),
            "model-executed tool calls must stay session-only and not emit RecordPromptHistory"
        );

        // Refreshing DB history (e.g. opening Prompt modal) preserves the
        // session-only tool call in chronological order relative to later prompts.
        app.handle_engine_event(EngineEvent::PromptHistoryLoaded(vec![
            "draw a cat".into(),
            "now draw a dog".into(),
        ]));
        assert_eq!(
            app.prompt_history,
            vec!["draw a cat", expected_cmd, "now draw a dog"]
        );

        // Switching to a different session clears session-only model tool calls.
        app.session_id = "sess-a".into();
        app.handle_engine_event(EngineEvent::ChatUpdated {
            session_id: "sess-b".into(),
            session_title: String::new(),
            is_fork: false,
            is_pinned: false,
            messages: Vec::new(),
            queued_messages: Vec::new(),
            num_ctx: 8192,
        });
        assert_eq!(app.prompt_history, vec!["draw a cat", "now draw a dog"]);
        assert!(app.session_tool_history.is_empty());

        // Manually submitting a recorded tool call persists it and drops the overlay entry.
        app.handle_engine_event(EngineEvent::ModelToolExecuted(ToolCall {
            function: ToolFunction {
                name: "image_gen".into(),
                arguments: serde_json::json!({
                    "action": "txt2img",
                    "prompt": "cyberpunk cat",
                    "steps": 20
                }),
            },
            thought_signature: None,
        }));
        assert_eq!(app.session_tool_history.len(), 1);
        app.text_area = super::super::create_text_area_with(expected_cmd);
        app.submit_prompt();
        assert!(app.session_tool_history.is_empty());
        let mut saw_record = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            if matches!(cmd, EngineCommand::RecordPromptHistory(ref p) if p == expected_cmd) {
                saw_record = true;
            }
        }
        assert!(saw_record, "manual re-run should persist to prompt_history");
    }

    #[test]
    fn right_click_on_tool_message_and_embedded_tool_media_stages_tool_call_in_prompt() {
        use crate::tools::{ToolCall, ToolFunction};
        use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);
        app.modal = ActiveModal::None;
        app.term_area = ratatui::layout::Rect::new(0, 0, 100, 30);
        app.chat_area = ratatui::layout::Rect::new(0, 0, 100, 30);

        let call = ToolCall {
            function: ToolFunction {
                name: "image_gen".into(),
                arguments: serde_json::json!({
                    "action": "txt2img",
                    "prompt": "alpine sunrise",
                    "steps": 24
                }),
            },
            thought_signature: None,
        };
        let expected_cmd = ":image_gen:txt2img prompt=\"alpine sunrise\" steps=24";

        app.messages = vec![
            ChatMessage::new("user", "draw an alpine sunrise"),
            ChatMessage {
                tool_calls: Some(vec![call]),
                ..ChatMessage::new("assistant", String::new())
            },
            ChatMessage::new_tool(
                "image_gen",
                "Saved image to /cache/images/sunrise.png",
                false,
                false,
            ),
        ];
        // Map visual rows: msg 0 (user) -> 0..2, msg 2 (tool) -> 2..10.
        app.msg_visual_ranges = vec![(0, 0, 2), (2, 2, 10)];

        let inner = app.chat_inner_area();

        // Right-clicking the user message must not offer StageToolCall.
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Right),
            column: inner.x + 2,
            row: inner.y,
            modifiers: KeyModifiers::NONE,
        });
        let user_menu = app.context_menu.take().expect("context menu should open");
        assert!(
            !user_menu
                .actions
                .iter()
                .any(|a| matches!(a, super::super::ContextMenuAction::StageToolCall(_))),
            "user message should not offer StageToolCall"
        );

        // Right-clicking the tool message offers StageToolCall.
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Right),
            column: inner.x + 2,
            row: inner.y + 3,
            modifiers: KeyModifiers::NONE,
        });
        let tool_menu = app.context_menu.as_ref().expect("context menu should open");
        let stage_idx = tool_menu
            .actions
            .iter()
            .position(|a| {
                matches!(
                    a,
                    super::super::ContextMenuAction::StageToolCall(cmd) if cmd == expected_cmd
                )
            })
            .expect("tool message menu should include StageToolCall");

        // Left-clicking that menu item stages the command and opens the Prompt modal.
        let menu_rect = tool_menu.rect(app.term_area);
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: menu_rect.x + 2,
            row: menu_rect.y + 1 + stage_idx as u16,
            modifiers: KeyModifiers::NONE,
        });
        assert_eq!(app.modal, ActiveModal::Prompt);
        assert_eq!(app.text_area.lines().join("\n"), expected_cmd);

        // Right-clicking an embedded image inside the tool message also offers StageToolCall.
        app.modal = ActiveModal::None;
        app.embedded_images
            .push(super::super::images::EmbeddedImagePlacement {
                path: std::path::PathBuf::from("/cache/images/sunrise.png"),
                kind: super::super::markdown::InlineMediaKind::Image,
                visual_y: 3,
                x_offset: 0,
                width: 20,
                height: 6,
                bounds: ratatui::layout::Size::new(20, 6),
            });
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Right),
            column: inner.x + 2,
            row: inner.y + 4,
            modifiers: KeyModifiers::NONE,
        });
        let media_menu = app.context_menu.as_ref().expect("media menu should open");
        assert!(
            media_menu.actions.iter().any(|a| matches!(
                a,
                super::super::ContextMenuAction::StageToolCall(cmd) if cmd == expected_cmd
            )),
            "embedded tool media menu should also include StageToolCall, got: {:?}",
            media_menu.actions
        );
    }
}
