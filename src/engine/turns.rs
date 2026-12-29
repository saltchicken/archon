use super::{CoreEngine, EngineEvent, TurnConfig};
use crate::session::{ChatMessage, ThoughtPart};
use crate::skills;
use crate::tools::{self, ToolCall};
use std::{collections::VecDeque, sync::Arc};
use tracing::{debug, error, info, warn};

use super::compaction::{
    PendingAutoCompact, classify_for_compaction, should_auto_compact,
    split_messages_for_auto_compact,
};

pub(super) struct QueuedInterjection {
    pub(super) msg: ChatMessage,
    pub(super) new_images: Vec<(u64, Vec<u8>)>,
    pub(super) turn: TurnConfig,
}

fn append_attached_media_to_prompt(
    prompt: String,
    videos: &[crate::video_registry::VideoAttachment],
    audios: &[crate::audio_registry::AudioAttachment],
) -> String {
    let mut blocks = Vec::new();
    let trimmed = prompt.trim();
    if !trimmed.is_empty() {
        blocks.push(trimmed.to_string());
    }
    if !videos.is_empty() {
        blocks.push(crate::video_registry::format_attached_videos_for_user_message(videos));
    }
    if !audios.is_empty() {
        blocks.push(crate::audio_registry::format_attached_audios_for_user_message(audios));
    }
    blocks.join("\n\n")
}

impl CoreEngine {
    pub(super) fn queued_ui_messages(&self) -> Vec<ChatMessage> {
        self.inflight
            .queued_interjections
            .iter()
            .map(|q| q.msg.with_ui_image_placeholders())
            .collect()
    }

    pub(super) fn emit_queued_interjections(&self) {
        let _ = self.tx.send(EngineEvent::QueuedInterjectionsUpdated(
            self.queued_ui_messages(),
        ));
    }

    pub(super) fn flush_interrupted_stream_buffers(&mut self, tag: &str) -> bool {
        let text = std::mem::take(&mut self.inflight.buffers.stream_buffer);
        let thought_text = std::mem::take(&mut self.inflight.buffers.thought_stream_buffer);
        let had_text = !text.trim().is_empty();
        let had_thought = !thought_text.trim().is_empty();
        if had_text || had_thought {
            let final_content = if had_text {
                format!("{text}\n\n*[{tag}]*")
            } else {
                format!("*[{tag}]*")
            };
            self.session.messages.push(ChatMessage {
                thoughts: had_thought.then(|| {
                    vec![ThoughtPart {
                        text: Some(thought_text),
                        thought_signature: None,
                    }]
                }),
                ..ChatMessage::new("assistant", final_content)
            });
        }
        had_text || had_thought
    }

    pub(super) async fn flush_queued_interjections(&mut self) -> bool {
        if self.inflight.queued_interjections.is_empty() {
            return false;
        }
        if !self.session.workflow.is_active() {
            self.restore_turn_model_if_needed();
        }
        let skipped = self.close_unresolved_tool_calls(
            "Skipped remaining tool call to process user interjection.",
        );
        if skipped > 0 {
            info!("Skipped {skipped} remaining tool call(s) due to queued user interjection");
        }
        // Flush any completed background tool results chronologically before
        // appending the user's queued follow-up so the next turn sees them.
        self.drain_bg_completions_into_current_session();
        if self
            .inflight
            .queued_interjections
            .iter()
            .any(|i| i.turn.skill.is_active())
        {
            self.refresh_skills();
        }
        let mut new_images = Vec::new();
        let mut has_valid_prompt = false;
        for mut item in std::mem::take(&mut self.inflight.queued_interjections) {
            if let Err(reason) = skills::validate_turn_skill(&mut item.turn, &self.config) {
                warn!("{reason}");
                self.session
                    .messages
                    .push(ChatMessage::new("error", reason));
                continue;
            }
            if self.session.workflow.is_active() && !item.turn.skill.is_active() {
                self.update_turn_preserving_skill(item.turn);
            } else {
                self.turn = item.turn;
            }
            self.session.messages.push(item.msg);
            new_images.extend(item.new_images);
            has_valid_prompt = true;
        }
        self.save_and_emit_chat(new_images).await;
        self.emit_estimated_token_usage();
        if has_valid_prompt {
            self.session.auto_plan_turns = 0;
            // A queued interjection is a user turn, not a workflow step: it must
            // see the full conversation, so drop any isolation slice left over from
            // a paused `context = "isolated"` step (the next step re-establishes it).
            self.session.workflow.context_start_idx = None;
            let mut turn = self.turn.clone();
            if !self.apply_skill_model_override(&mut turn).await {
                return true;
            }
            self.turn = turn.clone();
            self.emit_estimated_token_usage();
            self.start_user_turn(&turn).await;
        }
        true
    }

    fn spawn_hooks(
        &mut self,
        hooks: Vec<(String, ToolCall)>,
        active_skill: Option<String>,
        after_turn: bool,
    ) {
        let total = hooks.len();
        let phase = if after_turn { "after-turn" } else { "pre-turn" };
        info!("Running {total} {phase} skill hook(s)");
        let cfg = self.config.clone();
        let session_id = self.session.id.clone();
        let max_out = self.active_max_tool_output_size;
        let full_cap = self.context_padded_capture_limit();
        let attachments = Arc::clone(&self.attachments);

        self.spawn_with_tx(move |tx| async move {
            for (summary, call) in hooks {
                let _ = tx.send(EngineEvent::ToolStarted {
                    summary: format!("hook: {summary}"),
                    label: None,
                });
                let res = tools::execute_hook(
                    &call,
                    tools::ToolExecEnv::new(&cfg, max_out, full_cap)
                        .with_active_skill(active_skill.as_deref())
                        .with_session_id(Some(session_id.as_str()))
                        .with_attachments(Some(&attachments)),
                )
                .await;
                let _ = tx.send(EngineEvent::HookCompleted {
                    tool_name: call.function.name,
                    summary,
                    output: res.truncated_output,
                    truncated: res.truncated,
                    after_turn,
                });
            }
            let _ = tx.send(EngineEvent::HooksFinished { after_turn });
        });
    }

    pub(super) async fn start_user_turn(&mut self, turn: &TurnConfig) {
        self.inflight.flags.user_declined_tool_in_turn = false;
        self.inflight.flags.loop_guard.reset();
        let context_msgs = self.active_context_messages().to_vec();
        let hooks = skills::collect_due_hooks(
            &self.config,
            turn.skill.name.as_deref(),
            turn.skill.args.as_deref(),
            turn.skill.raw_args.as_deref(),
            &turn.skill.inputs,
            &mut self.session.executed_skill_hooks,
            &context_msgs,
        );
        if hooks.is_empty() {
            self.spawn_model_turn(turn).await;
            return;
        }

        self.spawn_hooks(hooks, turn.skill.name.clone(), false);
    }

    pub(super) async fn spawn_model_turn(&mut self, turn: &TurnConfig) {
        self.spawn_model_turn_inner(turn, true).await;
    }

    pub(super) async fn spawn_model_turn_inner(
        &mut self,
        turn: &TurnConfig,
        allow_auto_compact: bool,
    ) {
        self.inflight.buffers.stream_buffer.clear();
        self.inflight.buffers.thought_stream_buffer.clear();
        self.flush_save_task().await;

        let (raw_tokens, calibrated_tokens) = self.emit_estimated_token_usage_for(turn);
        debug!(
            "Pre-flight context estimate: ~{calibrated_tokens} tokens (raw: {raw_tokens}, scale: {:.2}, num_ctx: {})",
            self.token_calibration.scale(),
            turn.num_ctx
        );

        let (history_to_compact, preserved_trailing) =
            split_messages_for_auto_compact(self.active_context_messages());
        if should_auto_compact(
            &self.config,
            calibrated_tokens,
            turn.num_ctx,
            history_to_compact,
            self.session.turns_since_auto_compact,
            !self.inflight.queued_interjections.is_empty(),
            allow_auto_compact,
        ) {
            let pct = (calibrated_tokens as f64 / f64::from(turn.num_ctx.max(1))) * 100.0;
            let history_vec = history_to_compact.to_vec();
            let compacted_count = history_vec.len();

            // Classify messages into tiers: preserve recent tool results and
            // preserve_on_compact messages verbatim; send the rest to the summarizer.
            let classification = classify_for_compaction(
                &history_vec,
                self.config.app.compact_preserve_tool_results,
                self.config.app.compact_recent_tool_keep,
            );
            let preserved_count = classification.preserved.len();

            // Guard: if everything was classified as preserved (e.g. all messages
            // are preserve_on_compact), there is nothing meaningful to summarize.
            // Skip compaction and proceed with the model turn as-is.
            let has_meaningful_compactable = classification
                .compactable
                .iter()
                .any(|m| m.role != "error" && !m.content.trim().is_empty());
            if has_meaningful_compactable {
                info!(
                    "Pre-flight context usage (~{calibrated_tokens}/{} tokens, {pct:.0}%) reached auto-compact threshold ({:.0}%); auto-compacting {} message(s) (preserving {} trailing + {} data message(s))",
                    turn.num_ctx,
                    self.config.app.effective_auto_compact_threshold() * 100.0,
                    compacted_count,
                    preserved_trailing.len(),
                    preserved_count
                );

                let instructions = self
                    .resolve_compact_instructions(None, None, true)
                    .unwrap_or(None);
                self.inflight.compact.pending_auto_compact = Some(PendingAutoCompact {
                    turn: turn.clone(),
                    preserved_trailing,
                    preserved_data: classification.preserved,
                    pre_tokens: calibrated_tokens,
                    compacted_count,
                });
                self.spawn_compaction_task(
                    classification.compactable,
                    instructions,
                    format!("auto-compacting context (~{pct:.0}%)"),
                );
                return;
            }
            info!(
                "Auto-compact skipped: all {} message(s) are preserved; nothing to summarize.",
                compacted_count
            );
        }

        self.inflight.flags.last_preflight_raw_tokens = Some(raw_tokens);

        let sessions = Arc::clone(&self.sessions);
        let session_id = self.session.id.clone();
        let registry = Arc::clone(&self.attachments);
        let vision_max_dim = self.config.app.vision_max_dim;
        let max_inline_image_turns = self.config.app.max_inline_image_turns;

        // Clone lightweight messages (without Base64 payloads) and hydrate
        // vision-optimized Base64 payloads for the recent inline window while
        // replacing older image payloads with compact `#id` metadata stubs.
        let msgs = self.active_context_messages().to_vec();
        let hydrated_msgs = tokio::task::spawn_blocking(move || {
            hydrate_messages_for_turn(
                msgs,
                &sessions,
                &session_id,
                &registry,
                vision_max_dim,
                max_inline_image_turns,
            )
        })
        .await
        .unwrap_or_else(|_| self.active_context_messages().to_vec());

        let _ = self.tx.send(EngineEvent::StreamStarted);
        let provider = self.provider;
        let client = self.client.clone();
        let model = self.model.clone();
        let config = self.config.clone();
        let turn_cfg = turn.clone();
        let session_id_for_turn = self.session.id.clone();
        let session_tools = self.session.tools.clone();
        let pinned_pages = self.session.pinned_pages.clone();

        self.spawn_with_tx(move |internal_tx| async move {
            provider
                .stream_turn(
                    client,
                    model,
                    config,
                    hydrated_msgs,
                    turn_cfg,
                    Some(session_id_for_turn),
                    session_tools,
                    pinned_pages,
                    internal_tx,
                )
                .await;
        });
    }

    pub(super) async fn handle_send_prompt(&mut self, prompt: String, mut turn: TurnConfig) {
        if turn.skill.is_active() {
            self.refresh_skills();
        }
        if let Err(reason) = skills::validate_turn_skill(&mut turn, &self.config) {
            warn!("{reason}");
            self.emit_error(reason).await;
            return;
        }

        // Multi-step skills (skills declaring `[[steps]]`) run through the
        // deterministic step-and-gate driver rather than a single turn.
        if let Some(ref skill_name) = turn.skill.name
            && let Some(skill) = skills::find_skill(&self.config, skill_name)
            && skill.is_multi_step()
        {
            let name = skill.name.clone();
            let task = turn.skill.args.clone().unwrap_or_default();
            turn.skill.clear();
            self.handle_run_workflow(name, task, turn).await;
            return;
        }

        info!(
            "User submitted prompt. Enable tools: {}, Active skill: {:?}",
            turn.enable_tools, turn.skill.name
        );
        debug!("Prompt content: {}", prompt.replace('\n', " "));

        // If a model stream or a tool execution is currently in flight, queue the
        // interjection so the active process finishes cleanly before reading it.
        if self.is_turn_active() {
            let collected = self.collect_unsent_images().await;
            let queued_videos = self.collect_queued_videos();
            let queued_audios = self.collect_queued_audios();
            let content = append_attached_media_to_prompt(prompt, &queued_videos, &queued_audios);
            let user_msg = ChatMessage {
                images: None,
                image_ids: collected.image_ids,
                image_names: collected.image_names,
                ..ChatMessage::new("user", content)
            };
            info!("Queuing user interjection while turn is active");
            self.inflight.queued_interjections.push(QueuedInterjection {
                msg: user_msg,
                new_images: collected.blobs,
                turn,
            });
            self.emit_queued_interjections();
            return;
        }

        let skipped = self
            .close_unresolved_tool_calls("The user skipped this tool call and sent a new message.");
        if skipped > 0 {
            warn!("Auto-declined {skipped} unresolved tool call(s) before new prompt");
        }
        if !self.session.workflow.is_active() {
            self.restore_turn_model_if_needed();
        }

        // Apply per-skill `model` override for standalone leaf skills, saving the
        // current model so it is restored once the turn finishes or is cancelled.
        if !self.apply_skill_model_override(&mut turn).await {
            return;
        }

        let collected = self.collect_unsent_images().await;
        let queued_videos = self.collect_queued_videos();
        let queued_audios = self.collect_queued_audios();
        let content = append_attached_media_to_prompt(prompt, &queued_videos, &queued_audios);
        let user_msg = ChatMessage {
            images: None,
            image_ids: collected.image_ids,
            image_names: collected.image_names,
            ..ChatMessage::new("user", content)
        };

        self.drain_bg_completions_into_current_session();
        self.session.auto_plan_turns = 0;
        self.turn = turn.clone();
        self.session.messages.push(user_msg);

        self.save_and_emit_chat(collected.blobs).await;
        self.emit_estimated_token_usage();
        // A standalone (non-workflow) turn always uses the full shared history;
        // clear any isolation slice left over from a prior workflow step.
        self.session.workflow.context_start_idx = None;
        self.start_user_turn(&turn).await;
    }

    pub(super) async fn handle_cancel_stream(&mut self) {
        let had_task = self.finish_active_task();
        // A cancel stops any in-flight workflow so its state doesn't dangle and
        // "resume" (advance/loop) on the next turn. No-op when none is active.
        self.abort_workflow_if_active("cancelled by user").await;
        self.restore_turn_model_if_needed();
        let had_pending_auto_compact = self.inflight.compact.pending_auto_compact.take().is_some();
        if !had_task
            && !had_pending_auto_compact
            && self.inflight.tools.pending_truncated.is_none()
            && self.inflight.tools.pending_tools.is_empty()
            && self.inflight.queued_interjections.is_empty()
        {
            return;
        }

        info!("User interrupted active turn");
        self.session.auto_plan_turns = 0;
        self.inflight.flags.user_declined_tool_in_turn = false;
        self.inflight.tools.pending_stream_done = None;
        self.inflight.flags.last_preflight_raw_tokens = None;
        if had_task || had_pending_auto_compact {
            let _ = self.tx.send(EngineEvent::ToolCompleted);
        }
        let flushed = self.flush_interrupted_stream_buffers("Generation cancelled");
        let closed = self.close_unresolved_tool_calls("Cancelled by user.");

        if self.flush_queued_interjections().await {
            return;
        }

        if flushed || closed > 0 {
            self.save_session_bg(Vec::new()).await;
        }
        self.emit_chat();
        if flushed || closed > 0 {
            self.emit_estimated_token_usage();
        }
    }

    pub(super) async fn handle_switch_model(
        &mut self,
        model: String,
        num_ctx: u32,
        max_tool_output_size: usize,
    ) {
        if self.is_busy() {
            self.emit_error("Cannot switch models while a turn or tool approval is active.")
                .await;
            return;
        }

        let new_provider = self.config.provider_for(&model);
        info!(
            "Hot-swapping to model '{}' ({:?}, ctx: {}, tool_max: {})",
            model, new_provider, num_ctx, max_tool_output_size
        );

        if let Err(e) = new_provider.run_preflight(&model, &self.config).await {
            let msg = format!("Model switch to '{model}' failed preflight: {e}");
            error!("{msg}");
            self.emit_error(msg).await;
            return;
        }

        let new_client = match new_provider.build_client(&self.config) {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("Failed to build HTTP client for '{model}': {e}");
                error!("{msg}");
                self.emit_error(msg).await;
                return;
            }
        };

        self.model = model;
        self.provider = new_provider;
        self.client = new_client;
        self.turn.num_ctx = num_ctx.max(512);
        self.active_max_tool_output_size = max_tool_output_size.max(1024);
        self.sync_active_tool_playbook_budget();
        self.token_calibration.reset();

        self.save_session_bg(Vec::new()).await;
        self.emit_model_config();
        self.emit_estimated_token_usage();
    }

    /// Internal model swap used by workflow step transitions and per-skill
    /// overrides (skips the `is_busy()` guard and derives limits from config).
    ///
    /// Unlike [`Self::handle_switch_model`], this does not persist the session:
    /// the model is engine-level state that is always restored to its prior value
    /// on turn/workflow exit, so there is no net change worth saving here.
    pub(super) fn switch_model_internal(&mut self, model: &str) -> Result<(), String> {
        if model == self.model {
            return Ok(());
        }
        let new_provider = self.config.provider_for(model);
        let new_client = new_provider
            .build_client(&self.config)
            .map_err(|e| format!("Failed to build HTTP client for '{model}': {e}"))?;

        let num_ctx = self.config.context_for_model(model);
        let max_tool_output_size = self.config.max_tool_output_for_model(model);
        info!(
            "Switching model internally: '{}' -> '{}' ({:?}, ctx: {}, tool_max: {})",
            self.model, model, new_provider, num_ctx, max_tool_output_size
        );

        self.model = model.to_string();
        self.provider = new_provider;
        self.client = new_client;
        self.turn.num_ctx = num_ctx.max(512);
        self.active_max_tool_output_size = max_tool_output_size.max(1024);
        self.sync_active_tool_playbook_budget();
        self.token_calibration.reset();
        self.emit_model_config();
        Ok(())
    }

    /// Applies a standalone leaf skill's `model` override (if declared and
    /// different from `self.model`), saving the previous model to
    /// `restore_model_after_turn` and syncing `turn.num_ctx`. Returns `false` if
    /// preflight or switching failed (error already emitted).
    async fn apply_skill_model_override(&mut self, turn: &mut TurnConfig) -> bool {
        let Some(ref skill_name) = turn.skill.name else {
            return true;
        };
        let Some(skill) = skills::find_skill(&self.config, skill_name) else {
            return true;
        };
        if skill.is_multi_step() {
            return true;
        }
        let Some(target_model) = skill.model.clone() else {
            return true;
        };
        if target_model == self.model {
            return true;
        }
        let target_provider = self.config.provider_for(&target_model);
        if let Err(e) = target_provider
            .run_preflight(&target_model, &self.config)
            .await
        {
            let msg = format!(
                "Skill '@{}' model '{target_model}' failed preflight: {e}",
                skill.name
            );
            error!("{msg}");
            self.emit_error(msg).await;
            return false;
        }
        let prev_model = self.model.clone();
        if let Err(e) = self.switch_model_internal(&target_model) {
            error!("{e}");
            self.emit_error(e).await;
            return false;
        }
        self.inflight.flags.restore_model_after_turn = Some(prev_model);
        turn.num_ctx = self.turn.num_ctx;
        true
    }

    pub(super) fn restore_turn_model_if_needed(&mut self) {
        if let Some(prev) = self.inflight.flags.restore_model_after_turn.take()
            && prev != self.model
            && let Err(e) = self.switch_model_internal(&prev)
        {
            warn!("Failed to restore previous model '{prev}': {e}");
        }
    }

    /// Returns `true` if the plan autoloop continued (and already spawned the
    /// next model turn), so the caller can early-return.
    async fn maybe_continue_plan_autoloop(&mut self, prompt_tokens: u64, eval_tokens: u64) -> bool {
        let max_turns = self.config.app.plan_autoloop_max_turns;
        if !self.config.app.plan_autoloop
            || self.inflight.flags.user_declined_tool_in_turn
            || !self.turn.enable_tools
            || !tools::is_tool_enabled_for_turn(
                "plan",
                &self.config,
                &self.session.tools,
                self.active_turn_skill(),
            )
            || !self.inflight.queued_interjections.is_empty()
            || self.session.auto_plan_turns >= max_turns
        {
            return false;
        }

        let cfg = self.config.clone();
        let sid = self.session.id.clone();
        let should_continue =
            tokio::task::spawn_blocking(move || tools::plan::should_autoloop(&cfg, &sid))
                .await
                .unwrap_or(false);
        if !should_continue {
            return false;
        }

        self.session.auto_plan_turns += 1;
        info!(
            "Active plan tasks remain; auto-continuing plan loop ({}/{max_turns})",
            self.session.auto_plan_turns
        );
        self.record_and_emit_turn_tokens(prompt_tokens, eval_tokens);
        let ask_user_enabled = tools::is_tool_enabled_for_turn(
            tools::ASK_USER_NAME,
            &self.config,
            &self.session.tools,
            self.active_turn_skill(),
        );
        let prompt = plan_autoloop_prompt(ask_user_enabled);
        self.session.messages.push(ChatMessage::new("user", prompt));
        self.save_and_emit_chat(Vec::new()).await;
        let turn = self.turn.clone();
        self.spawn_model_turn(&turn).await;
        true
    }

    /// If the model produced only internal thoughts (no visible text, no tool
    /// calls) and `plan_autoloop` is enabled, inject a generic continuation nudge
    /// so the model produces a real response instead of silently ending the turn.
    /// Unlike [`Self::maybe_continue_plan_autoloop`], this does not require an
    /// active `<plan>`; it simply asks the model to keep going. The `ask_user`
    /// mention in the prompt is gated on that tool being available for this turn.
    /// Returns `true` if the nudge was injected (and a follow-up turn spawned).
    async fn maybe_nudge_thoughts_only(
        &mut self,
        thoughts_only: bool,
        prompt_tokens: u64,
        eval_tokens: u64,
    ) -> bool {
        let max_turns = self.config.app.plan_autoloop_max_turns;
        let plan_or_workflow = self.session.workflow.is_active()
            || tools::is_tool_enabled_for_turn(
                "plan",
                &self.config,
                &self.session.tools,
                self.active_turn_skill(),
            );
        if !(thoughts_only
            && self.config.app.plan_autoloop
            && !self.inflight.flags.user_declined_tool_in_turn
            && self.turn.enable_tools
            && plan_or_workflow
            && self.inflight.queued_interjections.is_empty()
            && self.session.auto_plan_turns < max_turns)
        {
            return false;
        }

        self.session.auto_plan_turns += 1;
        info!(
            "Model returned thoughts only; auto-retrying ({}/{max_turns})",
            self.session.auto_plan_turns,
        );
        self.record_and_emit_turn_tokens(prompt_tokens, eval_tokens);
        let prompt = if let Some(handoff) = self.active_workflow_always_handoff() {
            format!(
                "You returned only internal reasoning with no visible response. If workflow step '{}' ({}/{}) is complete, reply with a brief summary (no tool calls) so the workflow advances to the next step ('{}'); otherwise finish this step.",
                handoff.step_label, handoff.step_index, handoff.total_steps, handoff.next_label,
            )
        } else {
            let ask_user_enabled = tools::is_tool_enabled_for_turn(
                tools::ASK_USER_NAME,
                &self.config,
                &self.session.tools,
                self.active_turn_skill(),
            );
            thoughts_only_nudge_prompt(ask_user_enabled).to_string()
        };
        self.session.messages.push(ChatMessage::new("user", prompt));
        self.save_and_emit_chat(Vec::new()).await;
        let turn = self.turn.clone();
        self.spawn_model_turn(&turn).await;
        true
    }

    pub(super) async fn on_stream_done(
        &mut self,
        ev: EngineEvent,
        prompt_tokens: u64,
        eval_tokens: u64,
        tool_calls: Vec<ToolCall>,
        thoughts: Vec<ThoughtPart>,
    ) {
        self.finish_active_task();
        self.session.turns_since_auto_compact =
            self.session.turns_since_auto_compact.saturating_add(1);
        if let Some(raw_est) = self.inflight.flags.last_preflight_raw_tokens.take()
            && prompt_tokens > 0
        {
            self.token_calibration.observe(raw_est, prompt_tokens);
        }
        let final_text = std::mem::take(&mut self.inflight.buffers.stream_buffer);
        self.inflight.buffers.thought_stream_buffer.clear();

        let has_response =
            !final_text.trim().is_empty() || !tool_calls.is_empty() || !thoughts.is_empty();
        let thoughts_only =
            final_text.trim().is_empty() && tool_calls.is_empty() && !thoughts.is_empty();
        if has_response {
            self.session.messages.push(ChatMessage {
                tool_calls: (!tool_calls.is_empty()).then(|| tool_calls.clone()),
                thoughts: (!thoughts.is_empty()).then_some(thoughts),
                ..ChatMessage::new("assistant", final_text)
            });
            self.save_and_emit_chat(Vec::new()).await;
        } else {
            warn!(
                "Stream finished with empty content and no tool calls (Prompt: {prompt_tokens}, Eval: {eval_tokens})"
            );
            self.session.messages.push(ChatMessage::new(
                "error",
                "Model returned an empty response (no content or tool calls).",
            ));
            self.save_and_emit_chat(Vec::new()).await;
        }

        if !tool_calls.is_empty() {
            let _ = self.tx.send(ev);
            self.inflight.tools.pending_tools = VecDeque::from(tool_calls);
            self.process_pending_tools().await;
        } else if has_response {
            if self
                .maybe_nudge_thoughts_only(thoughts_only, prompt_tokens, eval_tokens)
                .await
            {
                return;
            }

            // A thoughts-only turn that could not be retried (e.g. autoloop
            // disabled or turn cap hit) must never evaluate a workflow gate as
            // "done" (which would falsely pass `gate = "always"` steps or burn
            // a `gate = "verdict"` iteration).
            if thoughts_only
                && self.session.workflow.is_active()
                && self.inflight.queued_interjections.is_empty()
            {
                self.record_and_emit_turn_tokens(prompt_tokens, eval_tokens);
                self.abort_workflow_if_active(
                    "step returned only internal thoughts with no visible response",
                )
                .await;
                return;
            }

            if self
                .maybe_continue_workflow(prompt_tokens, eval_tokens)
                .await
            {
                return;
            }

            if self
                .maybe_continue_plan_autoloop(prompt_tokens, eval_tokens)
                .await
            {
                return;
            }

            // If a workflow is still active here (e.g. a `plan`-gated step held
            // for the plan autoloop, but the autoloop hit its turn cap, a tool
            // was declined, or `plan` was disabled), terminate the workflow so
            // its state never dangles across future turns (unless we're only
            // pausing to process a queued user interjection).
            if self.session.workflow.is_active() && self.inflight.queued_interjections.is_empty() {
                self.terminate_stalled_plan_workflow().await;
                return;
            }

            self.session.auto_plan_turns = 0;
            self.inflight.flags.user_declined_tool_in_turn = false;

            let last_response = self
                .session
                .messages
                .last()
                .filter(|m| m.role == "assistant")
                .map_or("", |m| m.content.as_str());
            let after_hooks = skills::collect_after_turn_hooks(
                &self.config,
                self.turn.skill.name.as_deref(),
                self.turn.skill.args.as_deref(),
                self.turn.skill.raw_args.as_deref(),
                &self.turn.skill.inputs,
                last_response,
            );
            if after_hooks.is_empty() {
                self.restore_turn_model_if_needed();
                if !self.session.workflow.is_active()
                    || self.inflight.queued_interjections.is_empty()
                {
                    let _ = self.tx.send(ev);
                }
                self.flush_queued_interjections().await;
            } else {
                self.record_and_emit_turn_tokens(prompt_tokens, eval_tokens);
                self.inflight.tools.pending_stream_done = Some(ev);
                self.spawn_hooks(after_hooks, self.turn.skill.name.clone(), true);
            }
        } else if self.session.workflow.is_active() {
            // A step that produced no output did not complete; abort the active
            // workflow *before/without* sending StreamDone so headless CLI does
            // not exit 0 before seeing WorkflowFailed.
            self.abort_workflow_if_active("step produced an empty response")
                .await;
            self.flush_queued_interjections().await;
        } else {
            self.restore_turn_model_if_needed();
            let _ = self.tx.send(ev);
            self.flush_queued_interjections().await;
        }
    }

    pub(super) async fn on_stream_error(&mut self, ev: EngineEvent, err: String) {
        self.finish_active_task();
        self.inflight.flags.last_preflight_raw_tokens = None;
        let flushed = self.flush_interrupted_stream_buffers("Stream interrupted");
        let wf_reason = format!("stream error: {err}");
        error!("API Error: {err}");
        self.session.messages.push(ChatMessage::new("error", err));
        self.save_session_bg(Vec::new()).await;
        self.abort_workflow_if_active(&wf_reason).await;
        self.restore_turn_model_if_needed();
        let _ = self.tx.send(ev);
        if flushed {
            self.emit_estimated_token_usage();
        }
        self.flush_queued_interjections().await;
    }

    pub(super) async fn on_hook_completed(
        &mut self,
        tool_name: String,
        summary: String,
        output: String,
        truncated: bool,
        after_turn: bool,
    ) {
        self.sync_attachments_if_changed().await;
        self.sync_tool_side_effects(&tool_name);
        info!(
            "Skill hook '{summary}' completed (truncated: {truncated}, after_turn: {after_turn})"
        );
        let mut msg = ChatMessage::new_hook(summary, output, truncated);
        if after_turn {
            msg.include_in_context = false;
        }
        self.session.messages.push(msg);
        self.save_and_emit_chat(Vec::new()).await;
        if !after_turn {
            self.emit_estimated_token_usage();
        }
    }

    pub(super) async fn on_hooks_finished(&mut self, after_turn: bool) {
        self.finish_active_task();
        let _ = self.tx.send(EngineEvent::ToolCompleted);
        if after_turn {
            self.restore_turn_model_if_needed();
            if let Some(done_ev) = self.inflight.tools.pending_stream_done.take() {
                let _ = self.tx.send(done_ev);
            }
            self.flush_queued_interjections().await;
            return;
        }
        if self.flush_queued_interjections().await {
            return;
        }
        let turn = self.turn.clone();
        self.spawn_model_turn(&turn).await;
    }
}

/// Hydrates a cloned message list for a provider turn:
/// - Keeps vision-optimized Base64 payloads only for the most recent
///   `max_inline_image_turns` image-bearing messages (`0` = keep all).
/// - Encodes hydrated images through `SessionImageRegistry::vision_base64_cached`
///   at `vision_max_dim` (`0` = original dimensions), loading bytes from the
///   live file on disk when present or falling back to SQLite `session_images`.
/// - Populates `image_labels` alongside `images` so Gemini and Ollama wire
///   payloads unambiguously label each inline image with its `#N` handle, kind,
///   and dimensions.
/// - Replaces pruned older messages' raw image bytes with a compact `#id`
///   metadata stub so the model can still inspect or edit them via tools.
fn hydrate_single_image(
    maybe_id: Option<u64>,
    maybe_name: Option<&str>,
    sessions: &crate::session::SessionManager,
    session_id: &str,
    registry: &crate::attachments::SessionImageRegistry,
    vision_max_dim: u32,
) -> Option<(String, String)> {
    let entry = maybe_id
        .and_then(|id| registry.get_by_id(id))
        .or_else(|| maybe_name.and_then(|n| registry.find_by_name(n)));
    let raw_bytes = entry
        .as_ref()
        .and_then(|e| std::fs::read(&e.path).ok())
        .or_else(|| maybe_id.and_then(|id| sessions.load_image_by_id(session_id, id)))
        .or_else(|| {
            maybe_name.and_then(|name| {
                sessions
                    .load_images(session_id, &[name.to_string()])
                    .into_iter()
                    .next()
                    .map(|(_, bytes)| bytes)
            })
        })?;
    let fallback_key;
    let cache_key = if let Some(h) = entry
        .as_ref()
        .map(|e| e.content_hash.as_str())
        .filter(|s| !s.is_empty())
    {
        h
    } else if let Some(name) = maybe_name {
        name
    } else {
        fallback_key = maybe_id.map_or_else(String::new, |id| format!("id:{id}"));
        fallback_key.as_str()
    };
    let b64 = registry.vision_base64_cached(cache_key, &raw_bytes, vision_max_dim);
    let label = if let Some(e) = entry.as_ref() {
        let sent_dims = crate::attachments::vision_target_dims(e.dimensions, vision_max_dim);
        let lineage = e.parent_id.map(|p| format!(" ← i#{p}")).unwrap_or_default();
        let pin_tag = if e.pinned { " · pinned" } else { "" };
        if e.dimensions.0 > 0 && e.dimensions.1 > 0 {
            if sent_dims != e.dimensions {
                format!(
                    "i#{} · {} · {} ({}x{} → {}x{}){lineage}{pin_tag}",
                    e.id,
                    e.kind.as_str(),
                    e.name,
                    e.dimensions.0,
                    e.dimensions.1,
                    sent_dims.0,
                    sent_dims.1
                )
            } else {
                format!(
                    "i#{} · {} · {} ({}x{}){lineage}{pin_tag}",
                    e.id,
                    e.kind.as_str(),
                    e.name,
                    e.dimensions.0,
                    e.dimensions.1
                )
            }
        } else {
            format!(
                "i#{} · {} · {}{lineage}{pin_tag}",
                e.id,
                e.kind.as_str(),
                e.name
            )
        }
    } else if let Some(id) = maybe_id {
        match maybe_name {
            Some(name) => format!("i#{id} · {name}"),
            None => format!("i#{id}"),
        }
    } else {
        maybe_name.unwrap_or_default().to_string()
    };
    Some((b64, label))
}

fn hydrate_messages_for_turn(
    mut msgs: Vec<ChatMessage>,
    sessions: &crate::session::SessionManager,
    session_id: &str,
    registry: &crate::attachments::SessionImageRegistry,
    vision_max_dim: u32,
    max_inline_image_turns: usize,
) -> Vec<ChatMessage> {
    let pinned_entries = registry.pinned_entries();
    let pinned_ids: std::collections::HashSet<u64> = pinned_entries.iter().map(|e| e.id).collect();
    let mut hydrated_ids: std::collections::HashSet<u64> = std::collections::HashSet::new();

    let image_msg_indices = crate::attachments::image_bearing_message_indices(&msgs);
    let keep_from_idx =
        crate::attachments::inline_window_start_index(&image_msg_indices, max_inline_image_turns);

    for idx in image_msg_indices {
        let refs: Vec<(Option<u64>, Option<String>)> =
            if let Some(ids) = msgs[idx].image_ids.as_ref().filter(|v| !v.is_empty()) {
                let names = msgs[idx].image_names.as_ref();
                ids.iter()
                    .enumerate()
                    .map(|(i, &id)| (Some(id), names.and_then(|n| n.get(i)).cloned()))
                    .collect()
            } else if let Some(names) = msgs[idx].image_names.as_ref().filter(|v| !v.is_empty()) {
                names.iter().map(|n| (None, Some(n.clone()))).collect()
            } else {
                continue;
            };

        let in_window = idx >= keep_from_idx;
        let mut b64s = Vec::new();
        let mut labels = Vec::new();
        let mut stub_lines = Vec::new();

        for (maybe_id, maybe_name) in &refs {
            let entry = maybe_id
                .and_then(|id| registry.get_by_id(id))
                .or_else(|| maybe_name.as_deref().and_then(|n| registry.find_by_name(n)));
            let resolved_id = maybe_id.or_else(|| entry.as_ref().map(|e| e.id));
            let is_pinned = resolved_id.is_some_and(|id| pinned_ids.contains(&id));

            if in_window || is_pinned {
                if let Some((b64, label)) = hydrate_single_image(
                    *maybe_id,
                    maybe_name.as_deref(),
                    sessions,
                    session_id,
                    registry,
                    vision_max_dim,
                ) {
                    b64s.push(b64);
                    labels.push(label);
                    if let Some(id) = resolved_id {
                        hydrated_ids.insert(id);
                    }
                }
            } else if let Some(entry) = entry {
                let lineage = entry
                    .parent_id
                    .map(|p| format!(" ← i#{p}"))
                    .unwrap_or_default();
                stub_lines.push(format!(
                    "  - i#{} [{}] {} ({}x{}){lineage}",
                    entry.id,
                    entry.kind.as_str(),
                    entry.name,
                    entry.dimensions.0,
                    entry.dimensions.1
                ));
            } else if let Some(id) = maybe_id {
                match maybe_name.as_deref() {
                    Some(name) => {
                        stub_lines.push(format!("  - i#{id} {name} (removed from session catalog)"))
                    }
                    None => stub_lines.push(format!("  - i#{id} (removed from session catalog)")),
                }
            } else if let Some(name) = maybe_name.as_deref() {
                stub_lines.push(format!("  - {name}"));
            }
        }

        if !stub_lines.is_empty() {
            let stub = format!(
                "[Prior image(s) omitted from inline payload to save context — still available via `image_analyze`, `image_gen`, `image_ops`, `face`, or `clipboard`:\n{}\n]",
                stub_lines.join("\n")
            );
            if msgs[idx].content.trim().is_empty() {
                msgs[idx].content = stub;
            } else {
                msgs[idx].content.push_str("\n\n");
                msgs[idx].content.push_str(&stub);
            }
        }

        if b64s.is_empty() {
            msgs[idx].images = None;
            msgs[idx].image_labels = None;
        } else {
            msgs[idx].images = Some(b64s);
            msgs[idx].image_labels = Some(labels);
        }
    }

    // Hydrate any pinned images that are not referenced by any message in `msgs`
    // (e.g., pinned generated outputs or images whose original turn was compacted away).
    let unhydrated_pinned: Vec<_> = pinned_entries
        .into_iter()
        .filter(|e| !hydrated_ids.contains(&e.id))
        .collect();
    if !unhydrated_pinned.is_empty() {
        let mut extra_b64s = Vec::new();
        let mut extra_labels = Vec::new();
        for entry in unhydrated_pinned {
            if let Some((b64, label)) = hydrate_single_image(
                Some(entry.id),
                Some(&entry.name),
                sessions,
                session_id,
                registry,
                vision_max_dim,
            ) {
                extra_b64s.push(b64);
                extra_labels.push(label);
            }
        }
        if !extra_b64s.is_empty() {
            if let Some(last_user) = msgs.iter_mut().rev().find(|m| m.role == "user") {
                last_user
                    .images
                    .get_or_insert_with(Vec::new)
                    .extend(extra_b64s);
                last_user
                    .image_labels
                    .get_or_insert_with(Vec::new)
                    .extend(extra_labels);
            } else {
                msgs.push(ChatMessage {
                    images: Some(extra_b64s),
                    image_labels: Some(extra_labels),
                    ..ChatMessage::new("user", "[Pinned reference image(s)]")
                });
            }
        }
    }

    msgs
}

fn plan_autoloop_prompt(ask_user_enabled: bool) -> &'static str {
    if ask_user_enabled {
        "Continue working through `<plan>`. Work on the FIRST task (the current one), then remove it with `plan` (`action: \"remove\"`) once finished so the next becomes current. If you need user input before proceeding, call `ask_user`."
    } else {
        "Continue working through `<plan>`. Work on the FIRST task (the current one), then remove it with `plan` (`action: \"remove\"`) once finished so the next becomes current."
    }
}

/// Generic continuation nudge used when the model returns only internal
/// thoughts (no visible text, no tool calls). Intentionally not tied to any
/// `<plan>` tasks; it just asks the model to produce a real response.
fn thoughts_only_nudge_prompt(ask_user_enabled: bool) -> &'static str {
    if ask_user_enabled {
        "You returned only internal reasoning with no visible response. Please continue and provide your answer or take the next action. If you need user input before proceeding, call `ask_user`."
    } else {
        "You returned only internal reasoning with no visible response. Please continue and provide your answer or take the next action."
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::ToolFunction;
    use serde_json::json;

    fn test_turn(num_ctx: u32) -> TurnConfig {
        TurnConfig {
            system_prompt: String::new(),
            num_ctx,
            enable_tools: true,
            skill: crate::engine::SkillState::default(),
        }
    }

    #[test]
    fn plan_autoloop_prompt_gates_ask_user_mention() {
        assert!(plan_autoloop_prompt(true).contains("call `ask_user`"));
        assert!(!plan_autoloop_prompt(false).contains("ask_user"));
    }

    #[tokio::test]
    async fn plan_autoloop_pauses_after_user_declines_ask_user() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.plan_autoloop = true;

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg.clone(), tx).unwrap();
        engine.set_save_session(false);
        engine.turn = test_turn(32_768);

        // Seed an active plan task for this session.
        let ctx = tools::ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(engine.session.id.clone()),
            session_tools: tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        };
        <tools::plan::Tool as tools::BlockingTool>::execute(
            tools::plan::PlanArgs {
                action: tools::tasks::Action::Add,
                id: None,
                title: Some("Finish refactor".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        // Simulate the user declining `ask_user` (which sets `user_declined_tool_in_turn`).
        engine.inflight.tools.pending_tools.push_back(ToolCall {
            function: ToolFunction {
                name: tools::ASK_USER_NAME.into(),
                arguments: json!({ "question": "Proceed with Option A?" }),
            },
            thought_signature: None,
        });
        engine
            .handle_resolve_tool(false, false, String::new(), test_turn(32_768))
            .await;
        assert!(engine.inflight.flags.user_declined_tool_in_turn);
        engine.finish_active_task();
        while rx.try_recv().is_ok() {}

        // Model responds with text and no tool calls: autoloop must pause rather than re-prompting.
        engine.inflight.buffers.stream_buffer = "Okay, pausing until you are ready.".into();
        let ev = EngineEvent::StreamDone {
            prompt_tokens: 100,
            eval_tokens: 20,
            tool_calls: vec![],
            thoughts: vec![],
        };
        engine.on_stream_done(ev, 100, 20, vec![], vec![]).await;

        assert_eq!(engine.session.auto_plan_turns, 0);
        assert!(!engine.inflight.flags.user_declined_tool_in_turn);
        assert!(
            engine.session.messages.last().is_some_and(
                |m| m.role == "assistant" && m.content == "Okay, pausing until you are ready."
            ),
            "expected no autoloop continuation prompt after user decline"
        );
        assert!(
            tools::plan::should_autoloop(&engine.config, &engine.session.id),
            "plan tasks should remain intact when autoloop pauses"
        );
        engine.finish_active_task();
    }

    #[tokio::test]
    async fn thoughts_only_response_triggers_autoloop_retry() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.plan_autoloop = true;

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg.clone(), tx).unwrap();
        engine.set_save_session(false);
        engine.turn = test_turn(32_768);

        // Simulate a model response with only thoughts (no text, no tool calls).
        let thoughts = vec![ThoughtPart {
            text: Some("Let me think about this problem...".into()),
            thought_signature: None,
        }];
        let ev = EngineEvent::StreamDone {
            prompt_tokens: 100,
            eval_tokens: 50,
            tool_calls: vec![],
            thoughts: thoughts.clone(),
        };
        engine.on_stream_done(ev, 100, 50, vec![], thoughts).await;

        // The assistant message should have been saved with empty content and thoughts.
        let assistant_msgs: Vec<_> = engine
            .session
            .messages
            .iter()
            .filter(|m| m.role == "assistant")
            .collect();
        assert_eq!(assistant_msgs.len(), 1, "expected one assistant message");
        assert!(assistant_msgs[0].content.trim().is_empty());
        assert!(
            assistant_msgs[0]
                .thoughts
                .as_ref()
                .is_some_and(|t| !t.is_empty())
        );

        // The autoloop retry should have injected a user prompt and incremented the counter.
        assert_eq!(engine.session.auto_plan_turns, 1);
        let last = engine.session.messages.last().unwrap();
        assert_eq!(
            last.role, "user",
            "expected an injected user prompt as the last message"
        );
        assert!(
            last.content.contains("no visible response"),
            "injected prompt should be the thoughts-only nudge, got: {}",
            last.content
        );
    }

    #[tokio::test]
    async fn thoughts_only_no_retry_when_autoloop_disabled() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.plan_autoloop = false; // disabled

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        engine.turn = test_turn(32_768);

        let thoughts = vec![ThoughtPart {
            text: Some("Thinking...".into()),
            thought_signature: None,
        }];
        let ev = EngineEvent::StreamDone {
            prompt_tokens: 100,
            eval_tokens: 50,
            tool_calls: vec![],
            thoughts: thoughts.clone(),
        };
        engine.on_stream_done(ev, 100, 50, vec![], thoughts).await;

        // No retry should have occurred.
        assert_eq!(engine.session.auto_plan_turns, 0);
        let last = engine.session.messages.last().unwrap();
        assert_eq!(
            last.role, "assistant",
            "no injected user prompt expected when autoloop is off"
        );
    }

    #[tokio::test]
    async fn thoughts_only_no_retry_when_plan_tool_disabled() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.plan_autoloop = true;

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        engine.turn = test_turn(32_768);

        // Force-disable the `plan` tool for this session so the autoloop gate fails,
        // even though `plan_autoloop` is enabled.
        engine.session.tools.force_disabled.push("plan".into());

        let thoughts = vec![ThoughtPart {
            text: Some("Thinking...".into()),
            thought_signature: None,
        }];
        let ev = EngineEvent::StreamDone {
            prompt_tokens: 100,
            eval_tokens: 50,
            tool_calls: vec![],
            thoughts: thoughts.clone(),
        };
        engine.on_stream_done(ev, 100, 50, vec![], thoughts).await;

        // No retry should have occurred because the `plan` tool is unavailable.
        assert_eq!(engine.session.auto_plan_turns, 0);
        let last = engine.session.messages.last().unwrap();
        assert_eq!(
            last.role, "assistant",
            "no injected user prompt expected when the plan tool is disabled"
        );
    }

    #[tokio::test]
    async fn standalone_skill_model_restores_on_done_error_and_cancel() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        engine.turn = test_turn(32_768);

        // 1. Simulate active override restored on normal stream completion.
        assert!(engine.switch_model_internal("gemini-4-carbon").is_ok());
        engine.inflight.flags.restore_model_after_turn = Some("qwen3.8:27b".into());
        // Calling update_turn_preserving_skill with a stale 32K TurnConfig must NOT clobber 1M num_ctx.
        let active_ctx = engine.turn.num_ctx;
        assert!(active_ctx > 32_768);
        engine.update_turn_preserving_skill(test_turn(32_768));
        assert_eq!(engine.turn.num_ctx, active_ctx);

        let done_ev = EngineEvent::StreamDone {
            prompt_tokens: 10,
            eval_tokens: 5,
            tool_calls: vec![],
            thoughts: vec![],
        };
        engine.inflight.buffers.stream_buffer = "Done.".into();
        engine.on_stream_done(done_ev, 10, 5, vec![], vec![]).await;
        assert_eq!(engine.model, "qwen3.8:27b");
        assert!(engine.inflight.flags.restore_model_after_turn.is_none());

        // 2. Restored on stream error.
        assert!(engine.switch_model_internal("gemini-4-carbon").is_ok());
        engine.inflight.flags.restore_model_after_turn = Some("qwen3.8:27b".into());
        engine
            .on_stream_error(EngineEvent::StreamError("boom".into()), "boom".into())
            .await;
        assert_eq!(engine.model, "qwen3.8:27b");
        assert!(engine.inflight.flags.restore_model_after_turn.is_none());

        // 3. Restored on user cancel.
        assert!(engine.switch_model_internal("gemini-4-carbon").is_ok());
        engine.inflight.flags.restore_model_after_turn = Some("qwen3.8:27b".into());
        engine.handle_cancel_stream().await;
        assert_eq!(engine.model, "qwen3.8:27b");
        assert!(engine.inflight.flags.restore_model_after_turn.is_none());
    }

    #[test]
    fn record_and_emit_turn_tokens_accumulates_session_totals() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();

        // First turn: 100 prompt + 50 eval.
        engine.record_and_emit_turn_tokens(100, 50);
        assert_eq!(engine.session.total_input_tokens, 100);
        assert_eq!(engine.session.total_output_tokens, 50);

        // Second turn: 200 prompt + 75 eval.
        engine.record_and_emit_turn_tokens(200, 75);
        assert_eq!(engine.session.total_input_tokens, 300);
        assert_eq!(engine.session.total_output_tokens, 125);

        // Zero tokens should be a no-op (no change).
        engine.record_and_emit_turn_tokens(0, 0);
        assert_eq!(engine.session.total_input_tokens, 300);
        assert_eq!(engine.session.total_output_tokens, 125);
    }

    #[test]
    fn reset_transient_state_clears_session_token_totals() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();

        engine.record_and_emit_turn_tokens(500, 250);
        assert_eq!(engine.session.total_input_tokens, 500);
        assert_eq!(engine.session.total_output_tokens, 250);

        engine.session.reset_transient_state();
        assert_eq!(engine.session.total_input_tokens, 0);
        assert_eq!(engine.session.total_output_tokens, 0);
    }

    #[tokio::test]
    async fn failed_skill_model_override_does_not_consume_unsent_images() {
        let tmp = tempfile::tempdir().unwrap();
        let skills_dir = tmp.path().join("skills");
        let skill_dir = skills_dir.join("broken-model");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "+++\nname = \"broken-model\"\ndescription = \"Skill with unreachable model override\"\nmodel = \"nonexistent-ollama:7b\"\n+++\nBody\n",
        )
        .unwrap();

        let src_png = tmp.path().join("pending.png");
        image::ImageBuffer::from_fn(2, 2, |_, _| image::Rgba([255u8, 0, 0, 255]))
            .save(&src_png)
            .unwrap();

        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.app.skills_dir = skills_dir.to_string_lossy().into_owned();
        // Unreachable local port ensures Ollama preflight fails immediately.
        cfg.ollama.base_url = "http://127.0.0.1:1".into();

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);

        let staged = engine.attachments.import_file(&src_png).unwrap();

        let mut turn = test_turn(32_768);
        turn.skill.name = Some("broken-model".into());

        engine
            .handle_send_prompt("Describe this".into(), turn)
            .await;

        let mut saw_preflight_err = false;
        while let Ok(ev) = rx.try_recv() {
            if let EngineEvent::Error(msg) = ev
                && msg.contains("failed preflight")
            {
                saw_preflight_err = true;
            }
        }
        assert!(
            saw_preflight_err,
            "expected skill model override preflight error"
        );
        assert!(
            engine
                .attachments
                .get_by_id(1)
                .is_some_and(|e| e.queued_for_prompt && !e.sent),
            "failed skill model override must not mark unsent images as sent"
        );
        let collected = engine.collect_unsent_images().await;
        assert_eq!(collected.image_ids, Some(vec![1]));
        assert_eq!(collected.image_names.as_ref().map(Vec::len), Some(1));
        assert_eq!(collected.blobs.len(), 1);
        let _ = staged;
    }

    #[test]
    fn hydrate_messages_for_turn_downscales_recent_and_prunes_older_with_stubs() {
        let tmp = tempfile::tempdir().unwrap();
        let sessions =
            crate::session::SessionManager::new(&tmp.path().join("sessions").to_string_lossy())
                .unwrap();
        let registry = crate::attachments::SessionImageRegistry::new().unwrap();

        let img1_path = tmp.path().join("img1.jpg");
        let img2_path = tmp.path().join("img2.jpg");
        let img3_path = tmp.path().join("img3.jpg");
        for (p, w, h) in [
            (&img1_path, 320, 240),
            (&img2_path, 1600, 800),
            (&img3_path, 400, 300),
        ] {
            image::ImageBuffer::from_fn(w, h, |x, y| {
                image::Rgb([(x % 256) as u8, (y % 256) as u8, 100])
            })
            .save_with_format(p, image::ImageFormat::Jpeg)
            .unwrap();
        }

        let s1 = registry.import_file(&img1_path).unwrap();
        let s2 = registry.import_file(&img2_path).unwrap();
        let s3 = registry.import_file(&img3_path).unwrap();
        let n1 = s1.file_name().unwrap().to_string_lossy().into_owned();
        let n2 = s2.file_name().unwrap().to_string_lossy().into_owned();
        let n3 = s3.file_name().unwrap().to_string_lossy().into_owned();

        let msgs = vec![
            ChatMessage {
                image_names: Some(vec![n1.clone()]),
                ..ChatMessage::new("user", "First screenshot")
            },
            ChatMessage::new("assistant", "Got first."),
            ChatMessage {
                image_names: Some(vec![n2.clone()]),
                ..ChatMessage::new("user", "Large photo")
            },
            ChatMessage::new("assistant", "Got second."),
            ChatMessage {
                image_names: Some(vec![n3.clone()]),
                ..ChatMessage::new("user", "Latest photo")
            },
        ];

        // Keep only the latest 2 image turns, downscaling >800px.
        let hydrated = hydrate_messages_for_turn(msgs.clone(), &sessions, "s1", &registry, 800, 2);

        // Turn 0 is pruned: no raw image bytes, metadata stub appended with `i#1` handle.
        assert!(hydrated[0].images.is_none());
        assert!(hydrated[0].content.contains("First screenshot"));
        assert!(hydrated[0].content.contains("i#1 [import]"));
        assert!(hydrated[0].content.contains("320x240"));

        // Turn 2 (1600x800) is hydrated & downscaled to 800x400 JPEG with `i#2` label.
        let b64_2 = &hydrated[2].images.as_ref().unwrap()[0];
        assert!(b64_2.starts_with("/9j/"));
        let decoded_2 = image::load_from_memory(
            &base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64_2).unwrap(),
        )
        .unwrap();
        assert_eq!((decoded_2.width(), decoded_2.height()), (800, 400));
        let labels_2 = hydrated[2].image_labels.as_ref().unwrap();
        assert_eq!(labels_2.len(), 1);
        assert!(labels_2[0].contains("i#2"), "{labels_2:?}");
        assert!(labels_2[0].contains("1600x800 → 800x400"), "{labels_2:?}");

        // Turn 4 (400x300) is hydrated verbatim with `i#3` label.
        assert_eq!(hydrated[4].images.as_ref().map(Vec::len), Some(1));
        let labels_4 = hydrated[4].image_labels.as_ref().unwrap();
        assert!(labels_4[0].contains("i#3"), "{labels_4:?}");
        assert!(labels_4[0].contains("400x300"), "{labels_4:?}");

        // Unlimited (`max_inline_image_turns = 0`) hydrates all 3.
        let all_hydrated = hydrate_messages_for_turn(msgs, &sessions, "s1", &registry, 800, 0);
        assert_eq!(all_hydrated[0].images.as_ref().map(Vec::len), Some(1));
        assert_eq!(all_hydrated[2].images.as_ref().map(Vec::len), Some(1));
        assert_eq!(all_hydrated[4].images.as_ref().map(Vec::len), Some(1));
    }
}
