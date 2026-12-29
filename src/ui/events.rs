use super::{ActiveModal, MsgUiState, PendingTruncatedUi, SessionView, TuiApp};
use crate::engine::EngineEvent;
use crate::session::{ChatMessage, SessionSummary, ThoughtPart};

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
                    self.prompt_history = history;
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
            EngineEvent::ActivityLog(entry) => {
                if self.activity_logs.len() >= super::MAX_ACTIVITY_LOGS {
                    self.activity_logs.pop_front();
                }
                self.activity_logs.push_back(entry);
            }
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
    fn activity_log_evicts_oldest_and_logs_command_opens_or_clears() {
        use crate::config::Config;
        use crate::engine::{ActivityLogEntry, ActivityLogLevel};
        use tokio::sync::mpsc;

        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut app = TuiApp::new("test-model".into(), Config::default(), cmd_tx);

        for i in 0..(super::super::MAX_ACTIVITY_LOGS + 5) {
            app.handle_engine_event(EngineEvent::ActivityLog(ActivityLogEntry::now(
                ActivityLogLevel::Info,
                "tts:speak",
                format!("entry-{i}"),
            )));
        }
        assert_eq!(app.activity_logs.len(), super::super::MAX_ACTIVITY_LOGS);
        assert_eq!(app.activity_logs.front().unwrap().message, "entry-5");
        assert_eq!(
            app.activity_logs.back().unwrap().message,
            format!("entry-{}", super::super::MAX_ACTIVITY_LOGS + 4)
        );

        app.handle_logs_slash_command("/logs", "");
        assert_eq!(app.modal, ActiveModal::Logs);
        assert!(app.logs_follow_tail);

        app.handle_logs_slash_command("/logs clear", "clear");
        assert!(app.activity_logs.is_empty());
        assert_eq!(app.logs_scroll, 0);
    }
}
