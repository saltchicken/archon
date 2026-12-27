use super::{CoreEngine, EngineEvent, TurnConfig};
use crate::config::Config;
use crate::session::{self, ChatMessage, SessionManager};
use crate::skills;
use std::collections::BTreeMap;
use std::sync::Arc;
use tracing::{error, info, warn};

pub(super) struct PendingAutoCompact {
    pub(super) turn: TurnConfig,
    pub(super) preserved_trailing: Vec<ChatMessage>,
    /// Tool results and `preserve_on_compact` messages preserved verbatim during compaction.
    /// Re-injected after the summary checkpoint so the model retains access
    /// to exact data (file contents, search results, command output).
    pub(super) preserved_data: Vec<ChatMessage>,
    pub(super) pre_tokens: u64,
    pub(super) compacted_count: usize,
}

/// Result of classifying messages into tiers for tiered compaction.
pub(super) struct CompactionClassification {
    /// Messages sent to the compaction model for summarization
    /// (user prompts, assistant reasoning, tool call metadata).
    pub(super) compactable: Vec<ChatMessage>,
    /// Messages preserved verbatim and re-injected after the summary
    /// (recent tool results, `preserve_on_compact` messages).
    pub(super) preserved: Vec<ChatMessage>,
}

/// Splits `messages` into `(history_to_compact, preserved_trailing)` for
/// pre-flight auto-compaction. If the conversation ends with an unanswered user
/// turn (a `user` message plus any pre-turn `hook`/`local` context messages
/// after the last `assistant` or `tool` message), those trailing messages are
/// preserved verbatim so the resumed model turn still directly answers them.
pub(super) fn split_messages_for_auto_compact(
    messages: &[ChatMessage],
) -> (&[ChatMessage], Vec<ChatMessage>) {
    let last_settled_idx = messages
        .iter()
        .rposition(|m| matches!(m.role.as_str(), "assistant" | "tool"));
    if let Some(idx) = last_settled_idx
        && idx + 1 < messages.len()
    {
        let tail = &messages[idx + 1..];
        let has_trailing_user = tail.iter().any(|m| {
            m.role == "user"
                && (!m.content.trim().is_empty()
                    || m.image_names.as_ref().is_some_and(|i| !i.is_empty())
                    || m.images.as_ref().is_some_and(|i| !i.is_empty()))
        });
        if has_trailing_user {
            return (&messages[..=idx], tail.to_vec());
        }
    }
    (messages, Vec::new())
}

/// Classifies `messages` into tiers for tiered compaction.
pub(super) fn classify_for_compaction(
    messages: &[ChatMessage],
    preserve_tool_results: bool,
    recent_tool_keep: usize,
) -> CompactionClassification {
    // Build the set of auto-preserved tool-result indices. Only active when
    // tool-result preservation is enabled and a keep-limit is configured.
    let preserved_set: std::collections::HashSet<usize> = if preserve_tool_results
        && recent_tool_keep > 0
    {
        let tool_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == "tool" && !m.content.trim().is_empty())
            .map(|(i, _)| i)
            .collect();
        let preserve_start = tool_indices.len().saturating_sub(recent_tool_keep);
        let mut set: std::collections::HashSet<usize> =
            tool_indices[preserve_start..].iter().copied().collect();

        // Ensure the split boundary falls at an assistant-message boundary:
        // for each preserved tool result, also preserve the nearest preceding
        // assistant message that initiated it (has `tool_calls`). This prevents
        // the model from seeing orphaned tool output without understanding the
        // intent behind it (the reasoning, plan, or explanation the assistant
        // provided before calling the tool).
        for &tool_idx in &tool_indices[preserve_start..] {
            for candidate in (0..tool_idx).rev() {
                let msg = &messages[candidate];
                if msg.role == "assistant" && msg.tool_calls.as_ref().is_some_and(|t| !t.is_empty())
                {
                    set.insert(candidate);
                    break;
                }
                // Stop scanning if we hit a user message (turn boundary).
                if msg.role == "user" {
                    break;
                }
            }
        }

        set
    } else {
        std::collections::HashSet::new()
    };

    let mut compactable = Vec::with_capacity(messages.len());
    let mut preserved = Vec::new();

    for (idx, msg) in messages.iter().enumerate() {
        // preserve_on_compact messages are always preserved regardless of role,
        // even when automatic tool-result preservation is disabled.
        if msg.preserve_on_compact || preserved_set.contains(&idx) {
            preserved.push(msg.clone());
        } else {
            compactable.push(msg.clone());
        }
    }

    CompactionClassification {
        compactable,
        preserved,
    }
}

/// Returns `true` when pre-flight auto-compaction should run before sending
/// the next model turn.
pub(super) fn should_auto_compact(
    config: &Config,
    estimated_tokens: u64,
    num_ctx: u32,
    history_to_compact: &[ChatMessage],
    turns_since_auto_compact: u32,
    has_queued_interjections: bool,
    allow_auto_compact: bool,
) -> bool {
    if !allow_auto_compact || !config.app.auto_compact || has_queued_interjections {
        return false;
    }
    let threshold_tokens =
        (f64::from(num_ctx.max(1)) * config.app.effective_auto_compact_threshold()).ceil() as u64;
    if estimated_tokens < threshold_tokens {
        return false;
    }
    if turns_since_auto_compact < config.app.auto_compact_cooldown_turns {
        return false;
    }
    let meaningful_msgs = history_to_compact
        .iter()
        .filter(|m| match m.role.as_str() {
            "error" => false,
            "local" | "hook" => m.include_in_context && !m.content.trim().is_empty(),
            "assistant" => {
                !m.content.trim().is_empty()
                    || m.tool_calls.as_ref().is_some_and(|t| !t.is_empty())
                    || m.thoughts.as_ref().is_some_and(|t| !t.is_empty())
            }
            _ => {
                !m.content.trim().is_empty()
                    || m.image_names.as_ref().is_some_and(|i| !i.is_empty())
                    || m.images.as_ref().is_some_and(|i| !i.is_empty())
            }
        })
        .count();
    meaningful_msgs >= 2
}

/// Appends a session image catalog stub to a compaction summary when images are
/// still available in the session registry so the model retains `#N` handle
/// awareness after earlier turns are summarized away.
pub(super) fn append_image_catalog_stub(summary: &str, catalog_stub: Option<&str>) -> String {
    let trimmed_summary = summary.trim();
    match catalog_stub.map(str::trim).filter(|s| !s.is_empty()) {
        Some(stub) if trimmed_summary.is_empty() => stub.to_string(),
        Some(stub) => format!("{trimmed_summary}\n\n{stub}"),
        None => trimmed_summary.to_string(),
    }
}

/// Builds the replacement message list after a successful compaction.
///
/// When `preserved_data` is non-empty, those messages are re-injected as a
/// single `user` context block between the summary checkpoint and the trailing
/// user prompt so the model retains access to exact data without producing
/// invalid provider payloads (orphaned tool/functionResponse turns).
pub(super) fn build_compacted_messages(
    summary: &str,
    prev_count: usize,
    auto_compact: Option<(u64, Vec<ChatMessage>)>,
    preserved_data: &[ChatMessage],
) -> Vec<ChatMessage> {
    let preserved_clause = if preserved_data.is_empty() {
        String::new()
    } else {
        format!(" {} message(s) preserved verbatim.", preserved_data.len())
    };

    let (header, trailing) = match auto_compact {
        Some((pre_tokens, preserved)) => (
            format!(
                "[Context Auto-Compacted — Prior {prev_count} messages (~{pre_tokens} tokens) summarized into checkpoint below.{preserved_clause}]"
            ),
            Some(preserved),
        ),
        None => (
            format!(
                "[Conversation History Compacted — Prior {prev_count} messages summarized into checkpoint below.{preserved_clause}]"
            ),
            None,
        ),
    };

    let mut out = vec![
        ChatMessage::new("user", header),
        ChatMessage::new(
            "assistant",
            format!("### Compacted Context Checkpoint\n\n{}", summary.trim()),
        ),
    ];

    // Re-inject preserved messages as a single user context block so the model
    // retains access to exact file contents, search results, and command output
    // without producing orphaned tool/functionResponse turns that break provider
    // APIs (Gemini 400, Ollama template errors).
    if !preserved_data.is_empty() {
        let mut blocks = Vec::with_capacity(preserved_data.len());
        for msg in preserved_data {
            if msg.role.as_str() == "tool" {
                let tool = msg.tool_name.as_deref().unwrap_or("tool");
                blocks.push(format!(
                    "<preserved_tool_output tool=\"{tool}\">\n{}\n</preserved_tool_output>",
                    msg.content
                ));
            } else {
                // User/assistant messages: strip orphaned tool_calls to avoid
                // dangling functionCall parts, keep content as-is.
                let body = if msg.tool_calls.as_ref().is_some_and(|t| !t.is_empty()) {
                    format!(
                        "{}\n[tool calls omitted — see checkpoint summary]",
                        msg.content
                    )
                } else {
                    msg.content.clone()
                };
                blocks.push(format!(
                    "<preserved_message role=\"{}\">\n{}\n</preserved_message>",
                    msg.role, body
                ));
            }
        }
        out.push(ChatMessage::new(
            "user",
            format!(
                "[Preserved context ({} message(s)) — reference this data directly when needed]\n\n{}",
                preserved_data.len(),
                blocks.join("\n\n")
            ),
        ));
    }

    if let Some(preserved) = trailing {
        if preserved.is_empty() {
            // Always append a continuation cue when auto-compacting mid-tool-loop
            // so the model knows to resume, regardless of preserved_data.
            out.push(ChatMessage::new(
                "user",
                "Context was automatically compacted. Continue answering the user's request based on the checkpoint summary and preserved context above.",
            ));
        } else {
            out.extend(preserved);
        }
    }

    out
}

impl CoreEngine {
    pub(super) fn resolve_compact_instructions(
        &mut self,
        skill: Option<&str>,
        instructions: Option<String>,
        fallback_on_skill_err: bool,
    ) -> Result<Option<String>, String> {
        // Resolve the effective compaction-guide skill: an explicit `@name`
        // (from `/compact @name`) wins over the `[app] compact_skill` default.
        let effective_skill: Option<String> = skill
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                self.config
                    .app
                    .compact_skill
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        match effective_skill {
            Some(name) => {
                // Re-discover skills from disk so freshly added/edited guide
                // skills are available before we render the instructions.
                self.refresh_skills();
                match self.render_compact_skill(&name, instructions.as_deref()) {
                    Ok(combined) => Ok(Some(combined)),
                    Err(e) if fallback_on_skill_err => {
                        warn!(
                            "Auto-compact skill '@{name}' unavailable ({e}); falling back to default compaction prompt."
                        );
                        Ok(instructions)
                    }
                    Err(e) => Err(e),
                }
            }
            None => Ok(instructions),
        }
    }

    pub(super) fn spawn_compaction_task(
        &mut self,
        messages: Vec<ChatMessage>,
        instructions: Option<String>,
        status_summary: String,
    ) {
        let _ = self.tx.send(EngineEvent::ToolStarted {
            summary: status_summary,
            label: None,
        });

        let provider = self.provider;
        let client = self.client.clone();
        let model = self.model.clone();
        let config = self.config.clone();
        let num_ctx = self.turn.num_ctx;
        let state_anchor = self.config.app.compact_state_anchor;

        self.spawn_with_tx(move |tx| async move {
            let res = provider
                .compact_conversation(
                    client,
                    model,
                    config,
                    num_ctx,
                    &messages,
                    instructions.as_deref(),
                    state_anchor,
                )
                .await;
            match res {
                Ok((summary, prompt_tokens, eval_tokens)) => {
                    let _ = tx.send(EngineEvent::ChatCompacted {
                        res: Ok(summary),
                        prompt_tokens,
                        eval_tokens,
                    });
                }
                Err(err) => {
                    let _ = tx.send(EngineEvent::ChatCompacted {
                        res: Err(err),
                        prompt_tokens: 0,
                        eval_tokens: 0,
                    });
                }
            }
        });
    }

    pub(super) async fn handle_compact_chat(
        &mut self,
        skill: Option<String>,
        instructions: Option<String>,
    ) {
        if self.is_busy() {
            self.emit_error("Cannot compact conversation while a turn or tool approval is active.")
                .await;
            return;
        }

        let has_meaningful_msgs = self
            .session
            .messages
            .iter()
            .any(|m| m.role != "error" && !m.content.trim().is_empty());
        if !has_meaningful_msgs {
            self.emit_error("Conversation is empty; nothing to compact.")
                .await;
            return;
        }

        let instructions =
            match self.resolve_compact_instructions(skill.as_deref(), instructions, false) {
                Ok(inst) => inst,
                Err(e) => {
                    self.emit_error(e).await;
                    return;
                }
            };

        info!(
            "Compacting conversation history ({} messages)",
            self.session.messages.len()
        );

        // Respect preserve_on_compact flags: extract those messages so they are
        // re-injected verbatim after the summary checkpoint.
        let all_messages = self.session.messages.clone();
        let preserved_data: Vec<ChatMessage> = all_messages
            .iter()
            .filter(|m| m.preserve_on_compact)
            .cloned()
            .collect();
        let compactable: Vec<ChatMessage> = all_messages
            .into_iter()
            .filter(|m| !m.preserve_on_compact)
            .collect();

        if preserved_data.is_empty() {
            self.spawn_compaction_task(
                compactable,
                instructions,
                "compacting conversation context".into(),
            );
        } else {
            info!(
                "Manual compact preserving {} message(s) marked preserve_on_compact",
                preserved_data.len()
            );
            // Store preserved data in a side channel so on_chat_compacted can
            // re-inject them after the summary.
            self.inflight.compact.manual_preserved_data = Some(preserved_data);
            self.spawn_compaction_task(
                compactable,
                instructions,
                "compacting conversation context".into(),
            );
        }
    }

    /// Renders a compaction-guide skill's prompt body into the compaction
    /// instructions. Only the skill's **prompt body** is used - tools and hooks
    /// are irrelevant to the one-shot, tool-less compaction call. Free text
    /// passed alongside the skill is exposed to the template as `{{args}}` and
    /// also appended verbatim so the user can add a one-off focus.
    fn render_compact_skill(
        &self,
        name: &str,
        free_instructions: Option<&str>,
    ) -> Result<String, String> {
        let clean = name.trim().trim_start_matches('@');
        let skill = skills::find_skill(&self.config, clean)
            .ok_or_else(|| format!("Compaction skill '@{clean}' not found."))?;
        if skill.is_multi_step() {
            return Err(format!(
                "Compaction skill '@{}' is a multi-step skill and cannot be used as a compaction guide.",
                skill.name
            ));
        }

        // The guide provides static instructions; the user's one-off focus (if
        // any) is exposed to the template as {{args}} and also appended
        // verbatim below so it is never dropped even when the skill body
        // does not reference it.
        let focus = free_instructions
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("");
        let inputs: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        let ctx = skills::TemplateContext {
            skill_name: &skill.name,
            args: focus,
            raw_args: focus,
            last_response: None,
            inputs: &inputs,
        };
        let body = skills::render_template(&skill.prompt, &ctx)
            .trim()
            .to_string();
        if body.is_empty() {
            return Err(format!(
                "Compaction skill '@{}' has an empty prompt body.",
                skill.name
            ));
        }

        let mut out = body;
        if !focus.is_empty() {
            out.push_str("\n\nOne-off focus for this compaction: ");
            out.push_str(focus);
        }
        Ok(out)
    }

    /// Saves a snapshot of the current conversation as a separate session entry
    /// before compaction replaces the context. This preserves the full pre-compaction
    /// history for later review via `/sessions`.
    pub(super) async fn save_compaction_snapshot(&mut self) {
        if !self.config.app.auto_compact_snapshot {
            return;
        }
        if self.session.messages.is_empty() {
            return;
        }

        let sessions = Arc::clone(&self.sessions);
        let current_id = self.session.id.clone();
        let snapshot_id = SessionManager::new_id();
        let model = self.model.clone();
        let sys = self.turn.system_prompt.clone();
        let ctx = self.turn.num_ctx;
        let msgs = self.session.messages.clone();
        let custom_title = self.session.custom_title.clone();

        // Build a snapshot title with the prefix so it's recognizable in the list.
        let base_title = session::effective_title(custom_title.as_deref(), &msgs, false);
        let snapshot_title = format!("{}{}", session::SNAPSHOT_TITLE_PREFIX, base_title);

        // Collect image names referenced by messages so we can copy them.
        let all_image_names: Vec<String> = msgs
            .iter()
            .filter_map(|m| m.image_names.as_ref())
            .flatten()
            .cloned()
            .collect();

        let _ = tokio::task::spawn_blocking(move || {
            // Load existing image blobs from the current session to copy into snapshot.
            let image_blobs: Vec<(String, Vec<u8>)> = if all_image_names.is_empty() {
                Vec::new()
            } else {
                sessions.load_images(&current_id, &all_image_names)
            };

            if let Err(e) = sessions.save(
                &snapshot_id,
                Some(&snapshot_title),
                &model,
                &sys,
                ctx,
                &msgs,
                &image_blobs,
                false, // not a fork
                false, // not pinned
            ) {
                error!("Failed to save compaction snapshot {snapshot_id}: {e}");
            } else {
                let _ = sessions.clone_image_registry(&current_id, &snapshot_id);
                info!(
                    "Saved pre-compaction snapshot as session {snapshot_id} ({} messages)",
                    msgs.len()
                );
            }
        })
        .await;
    }

    pub(super) async fn on_chat_compacted(
        &mut self,
        res: Result<String, String>,
        prompt_tokens: u64,
        eval_tokens: u64,
    ) {
        // Compaction is a real model call (transcript in, summary out) — count it
        // toward the session totals before the post-compaction estimate re-emits.
        self.record_and_emit_turn_tokens(prompt_tokens, eval_tokens);
        self.finish_active_task();
        let _ = self.tx.send(EngineEvent::ToolCompleted);
        let pending_auto = self.inflight.compact.pending_auto_compact.take();
        let manual_preserved = self.inflight.compact.manual_preserved_data.take();

        match res {
            Ok(summary) => {
                self.session.turns_since_auto_compact = 0;
                // Prior tool briefs and argument hints may have been compacted away;
                // allow tools to re-hydrate their working memory once post-compaction
                // while keeping session-level use counts and nudge dedup intact.
                self.session.briefed_knowledge_tools.clear();
                self.session.injected_knowledge_sources.clear();
                self.session.surfaced_knowledge_chunks.clear();
                // Save a snapshot of the full pre-compaction context before it's replaced.
                self.save_compaction_snapshot().await;
                let image_stub = self.attachments.format_catalog_stub();
                let summary_with_images =
                    append_image_catalog_stub(&summary, image_stub.as_deref());
                if let Some(pending) = pending_auto {
                    let prev_count = pending.compacted_count;
                    let pre_tokens = pending.pre_tokens;
                    let preserved_data = pending.preserved_data.clone();
                    let compacted = build_compacted_messages(
                        &summary_with_images,
                        prev_count,
                        Some((pre_tokens, pending.preserved_trailing)),
                        &preserved_data,
                    );
                    if let Some(start) = self.session.workflow.context_start_idx {
                        let idx = start.min(self.session.messages.len());
                        self.session.messages.splice(idx.., compacted);
                    } else {
                        self.session.messages = compacted;
                    }
                    self.save_and_emit_chat(Vec::new()).await;
                    let (_, estimated_tokens) = self.emit_estimated_token_usage_for(&pending.turn);
                    info!(
                        "Auto-compacted conversation ({prev_count} messages, ~{pre_tokens} -> ~{estimated_tokens} tokens, summary eval: {eval_tokens}, {} data message(s) preserved); resuming model turn.",
                        preserved_data.len()
                    );
                    self.spawn_model_turn_inner(&pending.turn, false).await;
                } else {
                    let prev_count = self.session.messages.len();
                    let preserved_ref: &[ChatMessage] = manual_preserved.as_deref().unwrap_or(&[]);
                    self.session.messages = build_compacted_messages(
                        &summary_with_images,
                        prev_count,
                        None,
                        preserved_ref,
                    );
                    self.session.workflow.context_start_idx = None;
                    self.save_and_emit_chat(Vec::new()).await;
                    let estimated_tokens = self.emit_estimated_token_usage();
                    info!(
                        "Conversation compacted from {prev_count} messages to checkpoint (~{estimated_tokens} tokens, summary eval: {eval_tokens}, {} message(s) preserved).",
                        preserved_ref.len()
                    );
                }
            }
            Err(err) => {
                if let Some(pending) = pending_auto {
                    self.session.turns_since_auto_compact = 0;
                    warn!(
                        "Auto-compaction failed ({err}); continuing model turn without compacting."
                    );
                    self.session.messages.push(ChatMessage::new(
                        "error",
                        format!("Auto-compaction failed ({err}); continuing without compacting."),
                    ));
                    self.save_and_emit_chat(Vec::new()).await;
                    self.spawn_model_turn_inner(&pending.turn, false).await;
                } else {
                    error!("Failed to compact conversation: {err}");
                    self.emit_error(format!("Failed to compact conversation: {err}"))
                        .await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::session::ThoughtPart;
    use crate::tools::{ToolCall, ToolFunction};
    use serde_json::json;

    fn test_config(auto_compact: bool, threshold: f64, cooldown: u32) -> Config {
        let mut cfg = Config::default();
        cfg.app.auto_compact = auto_compact;
        cfg.app.auto_compact_threshold = threshold;
        cfg.app.auto_compact_cooldown_turns = cooldown;
        cfg
    }

    fn test_turn(num_ctx: u32) -> TurnConfig {
        TurnConfig {
            system_prompt: String::new(),
            num_ctx,
            enable_tools: true,
            skill: crate::engine::SkillState::default(),
        }
    }

    #[test]
    fn split_messages_preserves_trailing_user_prompt_and_pre_turn_hooks() {
        let msgs = vec![
            ChatMessage::new("user", "first question"),
            ChatMessage::new("assistant", "first answer"),
            ChatMessage::new("user", "second question"),
            ChatMessage::new_hook("git status", "clean", false),
        ];

        let (history, preserved) = split_messages_for_auto_compact(&msgs);
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].content, "first question");
        assert_eq!(history[1].content, "first answer");
        assert_eq!(preserved.len(), 2);
        assert_eq!(preserved[0].content, "second question");
        assert_eq!(preserved[1].role, "hook");
    }

    #[test]
    fn split_messages_preserves_image_only_trailing_user_prompt() {
        let msgs = vec![
            ChatMessage::new("user", "hello"),
            ChatMessage::new("assistant", "hi"),
            ChatMessage {
                image_names: Some(vec!["screen.png".into()]),
                ..ChatMessage::new("user", "")
            },
        ];

        let (history, preserved) = split_messages_for_auto_compact(&msgs);
        assert_eq!(history.len(), 2);
        assert_eq!(preserved.len(), 1);
        assert_eq!(
            preserved[0].image_names.as_deref(),
            Some(&["screen.png".to_string()][..])
        );
    }

    #[test]
    fn split_messages_keeps_all_messages_mid_tool_loop_or_first_turn() {
        let mid_tool = vec![
            ChatMessage::new("user", "read file"),
            ChatMessage {
                tool_calls: Some(vec![ToolCall {
                    function: ToolFunction {
                        name: "read_file".into(),
                        arguments: json!({ "file_path": "a.rs" }),
                    },
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage::new_tool("read_file", "huge file contents", false, false),
        ];
        let (history, preserved) = split_messages_for_auto_compact(&mid_tool);
        assert_eq!(history.len(), 3);
        assert!(preserved.is_empty());

        let first_turn = vec![ChatMessage::new("user", "giant first prompt")];
        let (history, preserved) = split_messages_for_auto_compact(&first_turn);
        assert_eq!(history.len(), 1);
        assert!(preserved.is_empty());
    }

    #[test]
    fn should_auto_compact_enforces_flag_threshold_cooldown_queue_and_min_history() {
        let history = vec![
            ChatMessage::new("user", "question"),
            ChatMessage::new("assistant", "answer"),
        ];

        // Disabled by default.
        let disabled_cfg = test_config(false, 0.75, 5);
        assert!(!should_auto_compact(
            &disabled_cfg,
            900,
            1000,
            &history,
            u32::MAX,
            false,
            true
        ));

        let cfg = test_config(true, 0.75, 5);
        // Below threshold (749 < 750).
        assert!(!should_auto_compact(
            &cfg,
            749,
            1000,
            &history,
            u32::MAX,
            false,
            true
        ));
        // At threshold (750 >= 750) with initial cooldown satisfied.
        assert!(should_auto_compact(
            &cfg,
            750,
            1000,
            &history,
            u32::MAX,
            false,
            true
        ));
        // Blocked while cooldown hasn't elapsed (4 < 5).
        assert!(!should_auto_compact(
            &cfg, 900, 1000, &history, 4, false, true
        ));
        // Allowed once cooldown reaches 5.
        assert!(should_auto_compact(
            &cfg, 900, 1000, &history, 5, false, true
        ));
        // Blocked when queued interjections exist.
        assert!(!should_auto_compact(
            &cfg,
            900,
            1000,
            &history,
            u32::MAX,
            true,
            true
        ));
        // Blocked on resumed turn (`allow_auto_compact = false`) even when cooldown == 0.
        let zero_cooldown = test_config(true, 0.75, 0);
        assert!(!should_auto_compact(
            &zero_cooldown,
            950,
            1000,
            &history,
            0,
            false,
            false
        ));

        // Single-turn prompt with excluded local/hook/error messages is not compacted.
        let single = vec![
            ChatMessage::new("error", "old error"),
            ChatMessage {
                include_in_context: false,
                ..ChatMessage::new("local", "ignored shell output")
            },
            ChatMessage {
                include_in_context: false,
                ..ChatMessage::new_hook("after_hook", "ignored hook output", false)
            },
            ChatMessage::new("user", "only user msg"),
        ];
        assert!(!should_auto_compact(
            &cfg,
            950,
            1000,
            &single,
            u32::MAX,
            false,
            true
        ));

        // Image-only user message + thought-only assistant message count as meaningful.
        let non_text = vec![
            ChatMessage {
                image_names: Some(vec!["shot.png".into()]),
                ..ChatMessage::new("user", "")
            },
            ChatMessage {
                thoughts: Some(vec![ThoughtPart {
                    text: Some("thinking".into()),
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "")
            },
        ];
        assert!(should_auto_compact(
            &cfg,
            950,
            1000,
            &non_text,
            u32::MAX,
            false,
            true
        ));

        // Tool-call-only assistant message counts as meaningful alongside user + tool result.
        let tool_history = vec![
            ChatMessage::new("user", "read huge file"),
            ChatMessage {
                tool_calls: Some(vec![ToolCall {
                    function: ToolFunction {
                        name: "read_file".into(),
                        arguments: json!({ "file_path": "big.rs" }),
                    },
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage::new_tool("read_file", "big output", false, false),
        ];
        assert!(should_auto_compact(
            &cfg,
            900,
            1000,
            &tool_history,
            u32::MAX,
            false,
            true
        ));
    }

    #[test]
    fn build_compacted_messages_handles_manual_trailing_prompt_and_tool_loop_continuation() {
        let manual = build_compacted_messages("Summary body", 12, None, &[]);
        assert_eq!(manual.len(), 2);
        assert_eq!(manual[0].role, "user");
        assert!(manual[0].content.contains("Prior 12 messages"));
        assert_eq!(manual[1].role, "assistant");
        assert!(manual[1].content.contains("Summary body"));

        let trailing = vec![ChatMessage::new("user", "Please refactor foo.rs")];
        let with_trailing =
            build_compacted_messages("Summary body", 8, Some((25_000, trailing)), &[]);
        assert_eq!(with_trailing.len(), 3);
        assert!(with_trailing[0].content.contains("Auto-Compacted"));
        assert!(with_trailing[0].content.contains("~25000 tokens"));
        assert_eq!(with_trailing[1].role, "assistant");
        assert_eq!(with_trailing[2].role, "user");
        assert_eq!(with_trailing[2].content, "Please refactor foo.rs");

        // Mid-tool-loop auto-compaction appends a continuation user cue.
        let mid_tool =
            build_compacted_messages("Tool findings", 5, Some((28_000, Vec::new())), &[]);
        assert_eq!(mid_tool.len(), 3);
        assert_eq!(mid_tool[2].role, "user");
        assert!(mid_tool[2].content.contains("Continue answering"));

        // Preserved tool results are re-injected as a single user context block.
        let preserved = vec![ChatMessage::new_tool(
            "read_file",
            "fn main() {}",
            false,
            false,
        )];
        let with_data = build_compacted_messages(
            "Summary",
            10,
            Some((30_000, vec![ChatMessage::new("user", "next task")])),
            &preserved,
        );
        // header + summary + preserved_block + trailing = 4
        assert_eq!(with_data.len(), 4);
        assert!(with_data[0].content.contains("1 message(s) preserved"));
        assert_eq!(with_data[2].role, "user");
        assert!(with_data[2].content.contains("Preserved context"));
        assert!(with_data[2].content.contains("preserved_tool_output"));
        assert_eq!(with_data[3].content, "next task");
    }

    #[tokio::test]
    async fn cancel_clears_pending_auto_compact_and_failure_falls_back_to_model_turn() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = test_config(true, 0.75, 5);
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.ollama.base_url = "http://127.0.0.1:1".into();

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. Cancelling during auto-compaction clears pending state and emits ToolCompleted.
        engine.inflight.compact.pending_auto_compact = Some(PendingAutoCompact {
            turn: test_turn(32_768),
            preserved_trailing: vec![ChatMessage::new("user", "keep me")],
            preserved_data: Vec::new(),
            pre_tokens: 26_000,
            compacted_count: 4,
        });
        engine.handle_cancel_stream().await;
        assert!(engine.inflight.compact.pending_auto_compact.is_none());
        let mut saw_tool_completed = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, EngineEvent::ToolCompleted) {
                saw_tool_completed = true;
            }
        }
        assert!(
            saw_tool_completed,
            "expected ToolCompleted on cancel during auto-compact"
        );

        // 2. Auto-compact failure logs a warning message, resets cooldown, and
        //    proceeds to start the model turn instead of blocking.
        engine.session.messages = vec![
            ChatMessage::new("user", "old q"),
            ChatMessage::new("assistant", "old a"),
            ChatMessage::new("user", "new q"),
        ];
        engine.session.turns_since_auto_compact = 10;
        engine.inflight.compact.pending_auto_compact = Some(PendingAutoCompact {
            turn: test_turn(32_768),
            preserved_trailing: vec![ChatMessage::new("user", "new q")],
            preserved_data: Vec::new(),
            pre_tokens: 26_000,
            compacted_count: 2,
        });

        engine
            .on_chat_compacted(Err("simulated failure".into()), 0, 0)
            .await;

        assert!(engine.inflight.compact.pending_auto_compact.is_none());
        assert_eq!(engine.session.turns_since_auto_compact, 0);
        assert!(
            engine
                .session
                .messages
                .iter()
                .any(|m| { m.role == "error" && m.content.contains("Auto-compaction failed") }),
            "expected warning message in chat history"
        );
        let mut saw_stream_started = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, EngineEvent::StreamStarted) {
                saw_stream_started = true;
            }
        }
        assert!(
            saw_stream_started,
            "expected resumed model turn to emit StreamStarted after compaction failure"
        );

        // Cleanly abort the spawned background stream task.
        engine.finish_active_task();
    }

    #[tokio::test]
    async fn auto_compact_success_replaces_history_preserves_tail_and_resumes_turn() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = test_config(true, 0.75, 5);
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.ollama.base_url = "http://127.0.0.1:1".into();

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);

        engine.session.messages = vec![
            ChatMessage::new("user", "old q"),
            ChatMessage::new("assistant", "old a"),
            ChatMessage::new("user", "current q"),
        ];
        engine.session.turns_since_auto_compact = 10;
        engine
            .session
            .briefed_knowledge_tools
            .insert("image_gen".into());
        engine
            .session
            .injected_knowledge_sources
            .insert("src-pinned".into());
        engine
            .session
            .surfaced_knowledge_chunks
            .insert(("src-doc".into(), "[image_gen | Roslen]".into()));
        engine
            .session
            .knowledge_tool_use_counts
            .insert("image_gen".into(), 2);
        engine
            .session
            .nudged_knowledge_tools
            .insert("image_gen".into());
        engine.inflight.compact.pending_auto_compact = Some(PendingAutoCompact {
            turn: test_turn(32_768),
            preserved_trailing: vec![ChatMessage::new("user", "current q")],
            preserved_data: Vec::new(),
            pre_tokens: 26_000,
            compacted_count: 2,
        });

        engine
            .on_chat_compacted(Ok("Checkpoint summary".into()), 500, 120)
            .await;

        assert!(engine.inflight.compact.pending_auto_compact.is_none());
        assert_eq!(engine.session.turns_since_auto_compact, 0);
        assert!(engine.session.briefed_knowledge_tools.is_empty());
        assert!(engine.session.injected_knowledge_sources.is_empty());
        assert!(engine.session.surfaced_knowledge_chunks.is_empty());
        assert_eq!(
            engine.session.knowledge_tool_use_counts.get("image_gen"),
            Some(&2)
        );
        assert!(engine.session.nudged_knowledge_tools.contains("image_gen"));
        assert_eq!(engine.session.messages.len(), 3);
        assert!(
            engine.session.messages[0]
                .content
                .contains("Prior 2 messages")
        );
        assert!(
            engine.session.messages[1]
                .content
                .contains("Checkpoint summary")
        );
        assert_eq!(engine.session.messages[2].content, "current q");

        let mut saw_stream_started = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, EngineEvent::StreamStarted) {
                saw_stream_started = true;
            }
        }
        assert!(
            saw_stream_started,
            "expected resumed model turn to emit StreamStarted after compaction success"
        );

        engine.finish_active_task();
    }

    #[tokio::test]
    async fn auto_compact_during_isolated_step_preserves_prior_history_and_context_slice() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = test_config(true, 0.75, 5);
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.ollama.base_url = "http://127.0.0.1:1".into();

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("qwen3.8:27b".into(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // Two prior shared messages, then an isolated step starting at index 2.
        engine.session.messages = vec![
            ChatMessage::new("user", "shared q1"),
            ChatMessage::new("assistant", "shared a1"),
            ChatMessage::new("user", "isolated step prompt"),
            ChatMessage::new("assistant", "isolated step reply"),
            ChatMessage::new("user", "isolated follow-up"),
        ];
        engine.session.workflow.name = Some("wf".into());
        engine.session.workflow.context_start_idx = Some(2);

        engine.inflight.compact.pending_auto_compact = Some(PendingAutoCompact {
            turn: test_turn(32_768),
            preserved_trailing: vec![ChatMessage::new("user", "isolated follow-up")],
            preserved_data: Vec::new(),
            pre_tokens: 26_000,
            compacted_count: 2,
        });

        engine
            .on_chat_compacted(Ok("Isolated summary".into()), 300, 80)
            .await;

        // Shared history (indices 0..2) must remain intact.
        assert_eq!(engine.session.messages.len(), 5);
        assert_eq!(engine.session.messages[0].content, "shared q1");
        assert_eq!(engine.session.messages[1].content, "shared a1");

        // Isolated slice must contain the compacted checkpoint + trailing prompt, never empty.
        assert_eq!(engine.session.workflow.context_start_idx, Some(2));
        let active = engine.active_context_messages();
        assert_eq!(active.len(), 3);
        assert!(active[0].content.contains("Prior 2 messages"));
        assert!(active[1].content.contains("Isolated summary"));
        assert_eq!(active[2].content, "isolated follow-up");

        engine.finish_active_task();
    }

    // ── Tiered compaction tests ────────────────────────────────────────

    #[test]
    fn classify_preserves_recent_tool_results_and_preserve_on_compact() {
        let msgs = vec![
            ChatMessage::new("user", "read the engine code"),
            ChatMessage {
                tool_calls: Some(vec![ToolCall {
                    function: ToolFunction {
                        name: "read_file".into(),
                        arguments: json!({ "file_path": "src/engine.rs" }),
                    },
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage::new_tool(
                "read_file",
                "pub struct CoreEngine { ... } (old)",
                false,
                false,
            ),
            ChatMessage::new("assistant", "The engine uses a state machine pattern."),
            ChatMessage {
                tool_calls: Some(vec![ToolCall {
                    function: ToolFunction {
                        name: "search".into(),
                        arguments: json!({ "pattern": "fn handle_command" }),
                    },
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "")
            },
            ChatMessage::new_tool(
                "search",
                "src/engine.rs:420: fn handle_command...",
                false,
                false,
            ),
            ChatMessage::new("assistant", "Found it at line 420."),
            // preserve_on_compact message — should always be preserved.
            ChatMessage {
                preserve_on_compact: true,
                ..ChatMessage::new("user", "IMPORTANT: do not change the public API")
            },
        ];

        let result = classify_for_compaction(&msgs, true, 2);

        // Preserved: last 2 tool results (indices 2, 5) + their parent assistant
        // messages (indices 1, 4) + 1 preserve_on_compact message (index 7) = 5.
        assert_eq!(result.preserved.len(), 5);
        let preserved_roles: Vec<&str> = result.preserved.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            preserved_roles,
            vec!["assistant", "tool", "assistant", "tool", "user"]
        );

        // Compactable: user prompt (0), assistant reasoning (3), assistant reasoning (6) = 3.
        assert_eq!(result.compactable.len(), 3);
    }

    #[test]
    fn classify_preserves_parent_assistant_with_tool_calls() {
        // Regression test: when a tool result is preserved, the assistant message
        // that initiated it (with tool_calls) must also be preserved so the model
        // retains the intent behind the data.
        let msgs = vec![
            ChatMessage::new("user", "fix the bug in main.rs"),
            // Assistant decides to read the file — this is the "intent" message.
            ChatMessage {
                tool_calls: Some(vec![ToolCall {
                    function: ToolFunction {
                        name: "read_file".into(),
                        arguments: json!({ "file_path": "src/main.rs" }),
                    },
                    thought_signature: None,
                }]),
                ..ChatMessage::new("assistant", "Let me look at the file first.")
            },
            ChatMessage::new_tool("read_file", "fn main() { panic!(\"bug\") }", false, false),
            ChatMessage::new("assistant", "I see the bug. Let me fix it."),
        ];

        // Keep 1 recent tool result.
        let result = classify_for_compaction(&msgs, true, 1);

        // Preserved: assistant (intent) + tool result = 2 messages.
        assert_eq!(result.preserved.len(), 2);
        assert_eq!(result.preserved[0].role, "assistant");
        assert_eq!(
            result.preserved[0].content,
            "Let me look at the file first."
        );
        assert!(result.preserved[0].tool_calls.is_some());
        assert_eq!(result.preserved[1].role, "tool");
        assert_eq!(result.preserved[1].content, "fn main() { panic!(\"bug\") }");

        // Compactable: user prompt + final assistant = 2.
        assert_eq!(result.compactable.len(), 2);
    }

    #[test]
    fn classify_parent_assistant_not_preserved_when_no_tool_calls() {
        // An assistant message WITHOUT tool_calls should NOT be pulled in just
        // because it precedes a preserved tool result. Only the initiating
        // assistant (with tool_calls) is preserved.
        let msgs = vec![
            ChatMessage::new("user", "q"),
            ChatMessage::new("assistant", "Here's what I found:"), // no tool_calls
            ChatMessage::new_tool("search", "result data", false, false),
        ];

        let result = classify_for_compaction(&msgs, true, 1);

        // Only the tool result is preserved; the assistant has no tool_calls so
        // it's not the "initiator" and stays compactable.
        assert_eq!(result.preserved.len(), 1);
        assert_eq!(result.preserved[0].role, "tool");
        assert_eq!(result.compactable.len(), 2);
    }

    #[test]
    fn classify_respects_recent_tool_keep_limit() {
        let msgs = vec![
            ChatMessage::new("user", "q"),
            ChatMessage::new_tool("read_file", "old result 1", false, false),
            ChatMessage::new_tool("search", "old result 2", false, false),
            ChatMessage::new_tool("cargo", "old result 3", false, false),
            ChatMessage::new_tool("repo_map", "recent result 4", false, false),
            ChatMessage::new("assistant", "done"),
        ];

        // Keep only the most recent 2 tool results.
        let result = classify_for_compaction(&msgs, true, 2);
        assert_eq!(result.preserved.len(), 2);
        assert_eq!(result.preserved[0].content, "old result 3");
        assert_eq!(result.preserved[1].content, "recent result 4");

        // Older tool results go to compactable.
        let compactable_tools: Vec<&str> = result
            .compactable
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(compactable_tools, vec!["old result 1", "old result 2"]);
    }

    #[test]
    fn classify_legacy_mode_preserves_nothing() {
        let msgs = vec![
            ChatMessage::new("user", "q"),
            ChatMessage::new_tool("read_file", "big data", false, false),
            ChatMessage::new("assistant", "answer"),
        ];

        // preserve_tool_results = false → everything is compactable.
        let result = classify_for_compaction(&msgs, false, 3);
        assert!(result.preserved.is_empty());
        assert_eq!(result.compactable.len(), 3);

        // recent_tool_keep = 0 → same effect.
        let result = classify_for_compaction(&msgs, true, 0);
        assert!(result.preserved.is_empty());
        assert_eq!(result.compactable.len(), 3);
    }

    #[test]
    fn classify_skips_empty_tool_results() {
        let msgs = vec![
            ChatMessage::new("user", "q"),
            ChatMessage::new_tool("read_file", "   ", false, false), // whitespace-only
            ChatMessage::new_tool("search", "actual data", false, false),
            ChatMessage::new("assistant", "done"),
        ];

        let result = classify_for_compaction(&msgs, true, 1);
        // Only the non-empty tool result is preserved.
        assert_eq!(result.preserved.len(), 1);
        assert_eq!(result.preserved[0].content, "actual data");
    }

    #[test]
    fn build_compacted_messages_with_preserved_data_orders_correctly() {
        let preserved = vec![
            ChatMessage::new_tool("read_file", "fn main() {}", false, false),
            ChatMessage::new_tool("search", "3 matches found", false, false),
        ];
        let trailing = vec![ChatMessage::new("user", "now refactor it")];

        let msgs = build_compacted_messages(
            "## State Anchor\n- Active task: Refactor engine",
            15,
            Some((40_000, trailing)),
            &preserved,
        );

        // Layout: [header, summary, preserved_block, trailing]
        assert_eq!(msgs.len(), 4);
        assert!(msgs[0].content.contains("2 message(s) preserved"));
        assert!(msgs[1].content.contains("State Anchor"));
        assert!(msgs[2].content.contains("Preserved context"));
        assert!(
            msgs[2]
                .content
                .contains("preserved_tool_output tool=\"read_file\"")
        );
        assert!(
            msgs[2]
                .content
                .contains("preserved_tool_output tool=\"search\"")
        );
        assert_eq!(msgs[3].role, "user");
        assert_eq!(msgs[3].content, "now refactor it");
    }

    #[test]
    fn build_compacted_messages_no_preserved_data_no_trailing() {
        let msgs = build_compacted_messages("Summary", 10, None, &[]);
        // Just header + summary (no preserved data, no trailing → no continuation cue
        // because auto_compact is None which means manual compact).
        assert_eq!(msgs.len(), 2);
        // When no messages are preserved, the clause is omitted entirely.
        assert!(!msgs[0].content.contains("preserved verbatim"));
    }

    #[test]
    fn build_compacted_messages_mid_tool_loop_with_preserved_data_appends_continuation() {
        let preserved = vec![ChatMessage::new_tool("read_file", "data", false, false)];
        // auto_compact = Some with empty trailing (mid-tool-loop) + non-empty preserved_data
        let msgs = build_compacted_messages("Summary", 8, Some((20_000, Vec::new())), &preserved);
        // header + summary + preserved_block + continuation_cue = 4
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[3].role, "user");
        assert!(msgs[3].content.contains("Continue answering"));
    }

    #[test]
    fn build_compacted_messages_strips_tool_calls_from_preserved_assistant() {
        // Regression test for parent-assistant preservation: when an assistant
        // message that initiated a tool call is preserved, its `tool_calls` must be
        // stripped in the rendered block so no dangling functionCall parts leak into
        // the provider payload. The intent (content) is kept, with a note.
        let preserved = vec![ChatMessage {
            tool_calls: Some(vec![ToolCall {
                function: ToolFunction {
                    name: "read_file".into(),
                    arguments: json!({ "file_path": "src/main.rs" }),
                },
                thought_signature: None,
            }]),
            ..ChatMessage::new("assistant", "Let me read the file first.")
        }];

        let msgs = build_compacted_messages("Summary", 10, None, &preserved);

        // Layout: [header, summary, preserved_block]
        assert_eq!(msgs.len(), 3);
        let block = &msgs[2].content;
        assert!(block.contains("<preserved_message role=\"assistant\">"));
        assert!(block.contains("Let me read the file first."));
        assert!(block.contains("[tool calls omitted — see checkpoint summary]"));
        // The initiating tool call must NOT leak as a dangling functionCall.
        assert!(!block.contains("read_file"));
        assert!(!block.contains("functionCall"));
    }

    #[test]
    fn classify_preserve_on_compact_respected_when_tool_preservation_off() {
        let msgs = vec![
            ChatMessage::new("user", "q"),
            ChatMessage::new_tool("read_file", "big data", false, false),
            ChatMessage {
                preserve_on_compact: true,
                ..ChatMessage::new("assistant", "important decision")
            },
        ];

        // Even with tool preservation disabled, preserve_on_compact is respected.
        let result = classify_for_compaction(&msgs, false, 3);
        assert_eq!(result.preserved.len(), 1);
        assert_eq!(result.preserved[0].content, "important decision");
        assert_eq!(result.compactable.len(), 2);

        // Same with recent_tool_keep = 0.
        let result = classify_for_compaction(&msgs, true, 0);
        assert_eq!(result.preserved.len(), 1);
        assert_eq!(result.preserved[0].content, "important decision");
    }

    #[test]
    fn append_image_catalog_stub_preserves_session_image_handles_in_checkpoint() {
        assert_eq!(append_image_catalog_stub("Summary body", None), "Summary body");
        assert_eq!(
            append_image_catalog_stub("Summary body", Some("   ")),
            "Summary body"
        );

        let stub = "### Session Images Still Available\n- `#1` [paste] `paste_0001.png` (640x480)";
        let merged = append_image_catalog_stub("Summary body", Some(stub));
        assert!(merged.starts_with("Summary body\n\n### Session Images Still Available"));
        assert!(merged.contains("`#1` [paste]"));

        let msgs = build_compacted_messages(&merged, 10, None, &[]);
        assert!(msgs[1].content.contains("`#1` [paste]"));
    }
}
