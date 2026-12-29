use super::{
    CoreEngine, EngineEvent, PlanTaskItem, PlanUpdateKind, ToolExecSource, TruncatedToolAction,
    TurnConfig,
};
use crate::config;
use crate::session::ChatMessage;
use crate::tools::{self, ToolCall, ToolExecutionOutput};
use std::fmt::Write as _;
use std::sync::Arc;
use tracing::{debug, error, info, warn};

pub(super) struct PendingTruncatedTool {
    pub(super) source: ToolExecSource,
    pub(super) summary: String,
    pub(super) truncated_output: String,
    pub(super) full_output: String,
    pub(super) raw_bytes: usize,
    pub(super) full_cap_bytes: usize,
    pub(super) had_failure: bool,
    pub(super) surfaced_briefs: Option<tools::knowledge::LoadedToolBriefs>,
}

fn parse_plan_arg_id(val: Option<&serde_json::Value>) -> Option<i64> {
    match val? {
        serde_json::Value::Number(n) => n.as_i64(),
        serde_json::Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn parse_plan_update_kind(arguments: &serde_json::Value, output: &str) -> PlanUpdateKind {
    let action = arguments
        .get("action")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("list")
        .trim();
    let first_line = output.lines().next().unwrap_or("").trim();

    match action {
        "add" => {
            let ids = first_line
                .strip_prefix("Added ")
                .map_or_else(
                    || {
                        debug!(
                            "parse_plan_update_kind: 'add' output did not match expected prefix; first_line={first_line:?}"
                        );
                        Vec::new()
                    },
                    |rest| {
                        rest.trim_end_matches('.')
                            .split(',')
                            .filter_map(|tok| tok.trim().strip_prefix('#')?.parse::<i64>().ok())
                            .collect()
                    },
                );
            PlanUpdateKind::Added { ids }
        }
        "update" => {
            let id = if let Some(v) = parse_plan_arg_id(arguments.get("id")) {
                v
            } else {
                debug!(
                    "parse_plan_update_kind: 'update' missing or invalid 'id' argument; arguments={arguments}"
                );
                0
            };
            PlanUpdateKind::Updated { id }
        }
        "remove" => {
            let parsed = first_line.strip_prefix("Removed task #").and_then(|rest| {
                let (id_str, title_part) = rest.split_once(" (\"")?;
                let id = id_str.trim().parse::<i64>().ok()?;
                let title = title_part.strip_suffix("\").")?.to_string();
                Some((id, title))
            });
            let (id, title) = parsed.unwrap_or_else(|| {
                debug!(
                    "parse_plan_update_kind: 'remove' output did not match expected format; first_line={first_line:?}, falling back to argument id"
                );
                (
                    parse_plan_arg_id(arguments.get("id")).unwrap_or(0),
                    String::new(),
                )
            });
            PlanUpdateKind::Removed { id, title }
        }
        "clear" => {
            let removed = output
                .lines()
                .skip(1)
                .filter_map(|line| {
                    let rest = line.trim_start().strip_prefix('#')?;
                    let (id_str, title) = rest.split_once(' ')?;
                    let id = id_str.parse::<i64>().ok()?;
                    Some((id, title.to_string()))
                })
                .collect();
            PlanUpdateKind::Cleared { removed }
        }
        _ => PlanUpdateKind::Listed,
    }
}

struct ToolSideEffect<'a> {
    tool_name: &'a str,
    arguments: &'a serde_json::Value,
    output: &'a str,
    truncated: bool,
    is_error: bool,
    include_in_context: bool,
    surfaced_briefs: Option<tools::knowledge::LoadedToolBriefs>,
}

impl CoreEngine {
    pub(super) fn unresolved_tool_names(&self) -> Vec<String> {
        let mut resolved = 0usize;
        for m in self.session.messages.iter().rev() {
            match m.role.as_str() {
                "tool" => resolved += 1,
                "error" => {}
                "assistant" => {
                    let Some(calls) = m.tool_calls.as_ref() else {
                        return Vec::new();
                    };
                    if resolved >= calls.len() {
                        return Vec::new();
                    }
                    return calls[resolved..]
                        .iter()
                        .map(|tc| tc.function.name.clone())
                        .collect();
                }
                _ => break,
            }
        }
        Vec::new()
    }

    /// Push a prominent, persisted banner announcing a `LoopGuard` intervention.
    /// The nudge tool result itself is collapsed by default in the UI, so
    /// without this banner the intervention would be easy to miss in chat.
    pub(super) fn push_loop_guard_banner(&mut self, nudge: &str) {
        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("LoopGuard".into()),
            ..ChatMessage::new("local", nudge.to_string())
        });
    }

    pub(super) fn close_unresolved_tool_calls(&mut self, message: &str) -> usize {
        let unresolved_names = self.unresolved_tool_names();
        let count = unresolved_names.len();
        self.inflight.tools.pending_tools.clear();
        self.inflight.tools.pending_truncated = None;
        for name in unresolved_names {
            self.session.messages.push(ChatMessage {
                is_declined: true,
                ..ChatMessage::new_tool(name, message, false, false)
            });
        }
        count
    }

    pub(super) fn sync_tool_side_effects(&mut self, tool_name: &str) {
        if tool_name == "skill" {
            self.refresh_skills();
        } else if tool_name == "memory" {
            let memory = config::load_memory();
            self.config.memory = memory.clone();
            let _ = self.tx.send(EngineEvent::MemoryUpdated(memory));
        } else if tool_name == "session" {
            if let Ok(data) = self.sessions.load(&self.session.id) {
                self.session.custom_title = data.custom_title();
                self.session.is_pinned = data.pinned;
                self.emit_chat();
            }
            let list = self.sessions.list();
            let _ = self.tx.send(EngineEvent::SessionsListed(list));
        }
    }

    fn is_call_auto_approved(&self, call: &ToolCall) -> bool {
        if call.function.name == tools::LOAD_TOOLS_NAME {
            return true;
        }
        if call.function.name == tools::ASK_USER_NAME {
            return false;
        }
        // Persistent "trust mode": when enabled in config, auto-approve every
        // tool except the interactive `ask_user` prompt (handled above).
        if self.config.app.auto_approve_all {
            return true;
        }
        // Explicit session approvals ("Always approve") override global rules,
        // including global `!rule` negations.
        if tools::is_auto_approved(call, self.session.auto_approve.iter().map(String::as_str)) {
            return true;
        }
        if tools::is_auto_approved(
            call,
            self.config.app.auto_approve.iter().map(String::as_str),
        ) {
            return true;
        }
        self.active_turn_skill()
            .and_then(|name| crate::skills::find_skill(&self.config, name))
            .is_some_and(|s| s.auto_approve_allows(call))
    }

    pub(super) fn tool_batch_progress(&self) -> (usize, usize) {
        let pending_len = self.inflight.tools.pending_tools.len();
        let total = self
            .session
            .messages
            .iter()
            .rev()
            .find_map(|m| m.tool_calls.as_ref().map(Vec::len))
            .unwrap_or(pending_len)
            .max(pending_len);
        let index = total.saturating_sub(pending_len) + 1;
        (index, total)
    }

    fn prompt_next_tool(&mut self) {
        let Some(call) = self.inflight.tools.pending_tools.front() else {
            return;
        };
        let (index, total) = self.tool_batch_progress();
        let formatted_preview = tools::format_approval(
            call,
            &self.config,
            self.active_turn_skill(),
            Some(self.model.as_str()),
        );
        let _ = self.tx.send(EngineEvent::ToolApprovalRequested {
            formatted_preview,
            index,
            total,
        });
    }

    pub(super) fn context_padded_capture_limit(&self) -> usize {
        let ctx_tokens = self.turn.num_ctx as usize;
        // Reserve at least 25% of the context window (minimum 2048 tokens) for prompt overhead and model response.
        let padding_tokens = (ctx_tokens / 4).max(2048);
        let avail_tokens = ctx_tokens.saturating_sub(padding_tokens).max(512);
        // Roughly ~4 bytes per token, capped to fit within the context window budget.
        avail_tokens.saturating_mul(4)
    }

    fn apply_load_tools_side_effect(&mut self, arguments: &serde_json::Value) -> Vec<String> {
        let Ok(parsed) = tools::parse_args::<tools::executor::load_tools::LoadToolsArgs>(
            arguments,
            tools::LOAD_TOOLS_NAME,
        ) else {
            return Vec::new();
        };
        let Ok(res) = tools::executor::load_tools::resolve_load_tools_request(
            &parsed.names,
            &self.config,
            &self.session.tools,
            self.active_turn_skill(),
        ) else {
            return Vec::new();
        };
        if !res.newly_loaded.is_empty() {
            let core_count = tools::TurnToolSet::new(
                &self.config,
                &self.session.tools,
                self.active_turn_skill(),
            )
            .core()
            .len();
            let evicted = self.session.tools.apply_loaded(
                &res.newly_loaded,
                core_count,
                self.config.app.max_loaded_tools,
            );
            info!(
                "Activated deferred tool(s): {:?} (evicted: {:?})",
                res.newly_loaded, evicted
            );
            let _ = self
                .tx
                .send(EngineEvent::SessionToolsUpdated(self.session.tools.clone()));
        }
        res.newly_loaded
    }

    /// Pre-marks tools and full-inlined source IDs already surfaced before
    /// turn 1 via `<archon_knowledge>` and `<tool_playbooks>` in the system
    /// prompt so `load_tools`, `brief_on_use`, `lookup_on_use`, and
    /// `knowledge:query` never duplicate them (metadata-only, no XML build).
    pub(super) fn ensure_prompt_playbooks_recorded(&mut self) {
        if !self.turn.enable_tools
            || (self.config.tool_playbooks.is_empty() && self.config.archon_knowledge.is_none())
            || !tools::is_tool_enabled_for_turn(
                <tools::knowledge::Tool as tools::ToolMeta>::NAME,
                &self.config,
                &self.session.tools,
                self.turn.skill.name.as_deref(),
            )
        {
            return;
        }
        let prompt_budget = self
            .config
            .active_tool_playbook_budget
            .unwrap_or(self.config.knowledge.max_pinned_brief_bytes);
        let archon_cov = tools::knowledge::prompt_archon_knowledge_coverage(
            &self.config.knowledge,
            self.config.archon_knowledge.as_ref(),
            prompt_budget,
        );
        let archon_rendered: std::collections::HashSet<String> =
            archon_cov.rendered_source_ids.into_iter().collect();
        self.session
            .injected_knowledge_sources
            .extend(archon_cov.inlined_source_ids);

        if !self.config.tool_playbooks.is_empty() {
            let core_tools = tools::TurnToolSet::new(
                &self.config,
                &self.session.tools,
                self.turn.skill.name.as_deref(),
            )
            .core();
            let remaining_budget = prompt_budget.saturating_sub(archon_cov.used_bytes);
            let (covered_tools, prompt_inlined_ids) =
                tools::knowledge::prompt_tool_playbook_coverage_excluding(
                    &self.config.knowledge,
                    &self.config.tool_playbooks,
                    &core_tools,
                    remaining_budget,
                    &archon_rendered,
                );
            self.session.briefed_knowledge_tools.extend(covered_tools);
            self.session
                .injected_knowledge_sources
                .extend(prompt_inlined_ids);
        }
    }

    /// Records briefed tool names and fully-inlined pinned source IDs into
    /// session state so subsequent `brief_on_use`, `lookup_on_use`, and
    /// `knowledge:query` calls do not duplicate already-surfaced content.
    pub(super) fn record_surfaced_tool_briefs(
        &mut self,
        briefs: &tools::knowledge::LoadedToolBriefs,
    ) {
        self.session
            .briefed_knowledge_tools
            .extend(briefs.briefed_tools.iter().cloned());
        self.session
            .injected_knowledge_sources
            .extend(briefs.inlined_source_ids.iter().cloned());
    }

    /// Marks tools whose `load_tools` call already surfaced a working-knowledge
    /// brief in context so `brief_on_use` never duplicates it, and records any
    /// pinned source IDs whose full bodies were inlined for session-wide dedup
    /// across `load_tools`, `/tools +`, `lookup_on_use`, and `knowledge:query`.
    async fn record_load_tools_briefed(
        &mut self,
        newly_loaded: &[String],
        truncated: bool,
        surfaced_briefs: Option<tools::knowledge::LoadedToolBriefs>,
    ) {
        if truncated
            || newly_loaded.is_empty()
            || !tools::is_tool_enabled_for_turn(
                <tools::knowledge::Tool as tools::ToolMeta>::NAME,
                &self.config,
                &self.session.tools,
                self.turn.skill.name.as_deref(),
            )
        {
            return;
        }
        self.ensure_prompt_playbooks_recorded();
        if let Some(briefs) = surfaced_briefs {
            self.record_surfaced_tool_briefs(&briefs);
            return;
        }
        let settings = self.config.knowledge.clone();
        let tools_to_brief = newly_loaded.to_vec();
        let max_output = self.active_max_tool_output_size;
        let already_inlined = self.session.injected_knowledge_sources.clone();
        if let Ok(briefs) = tokio::task::spawn_blocking(move || {
            tools::knowledge::surface_briefs_for_loaded_tools(
                &settings,
                &tools_to_brief,
                Some(max_output),
                max_output,
                &already_inlined,
            )
        })
        .await
        {
            self.record_surfaced_tool_briefs(&briefs);
        }
    }

    async fn maybe_emit_plan_update(
        &self,
        tool_name: &str,
        arguments: &serde_json::Value,
        output: &str,
        is_error: bool,
    ) {
        if is_error || tool_name != "plan" {
            return;
        }
        let kind = parse_plan_update_kind(arguments, output);
        let cfg = self.config.clone();
        let sid = self.session.id.clone();
        let tasks = tokio::task::spawn_blocking(move || {
            tools::plan::fetch_session_plan(&cfg, &sid)
                .into_iter()
                .map(PlanTaskItem::from)
                .collect::<Vec<_>>()
        })
        .await
        .unwrap_or_default();
        let _ = self.tx.send(EngineEvent::PlanUpdated { kind, tasks });
    }

    async fn apply_tool_side_effects(&mut self, effect: ToolSideEffect<'_>) {
        if effect.tool_name == tools::LOAD_TOOLS_NAME && !effect.is_error {
            let newly_loaded = self.apply_load_tools_side_effect(effect.arguments);
            if effect.include_in_context {
                self.record_load_tools_briefed(
                    &newly_loaded,
                    effect.truncated,
                    effect.surfaced_briefs,
                )
                .await;
            }
        }
        if effect.tool_name == <tools::knowledge::Tool as tools::ToolMeta>::NAME
            && !effect.is_error
            && effect.include_in_context
        {
            if let Some(id) = tools::knowledge::extract_full_get_source_id(
                effect.arguments,
                effect.output,
                effect.truncated,
            ) {
                self.session.injected_knowledge_sources.insert(id);
            }
            let chunk_keys = tools::knowledge::extract_query_chunk_keys(
                effect.arguments,
                effect.output,
                effect.truncated,
            );
            if !chunk_keys.is_empty() {
                self.session.surfaced_knowledge_chunks.extend(chunk_keys);
            }
        }
        self.maybe_emit_plan_update(
            effect.tool_name,
            effect.arguments,
            effect.output,
            effect.is_error,
        )
        .await;
        self.sync_tool_side_effects(effect.tool_name);
    }

    /// Attaches session-deduplicated working-knowledge recall hooks (`brief_on_use`
    /// fallback and argument-aware `lookup_on_use`) to a model tool's output.
    async fn attach_tool_knowledge_recall(
        &mut self,
        tool_name: &str,
        arguments: &serde_json::Value,
        failed: bool,
        output: &mut String,
    ) {
        if !tools::is_tool_enabled_for_turn(
            <tools::knowledge::Tool as tools::ToolMeta>::NAME,
            &self.config,
            &self.session.tools,
            self.turn.skill.name.as_deref(),
        ) {
            return;
        }
        let Some(cfg) = self.config.knowledge.tool_config(tool_name).cloned() else {
            return;
        };

        if !self.session.briefed_knowledge_tools.contains(tool_name) || cfg.lookup_on_use {
            self.ensure_prompt_playbooks_recorded();
        }

        // 1. First-use brief fallback (deduplicated per session with
        //    `<tool_playbooks>` and `brief_on_load`, capped to the active
        //    model's `max_tool_output_size`-scaled budget).
        if cfg.brief_on_use
            && self
                .session
                .briefed_knowledge_tools
                .insert(tool_name.to_string())
        {
            let settings = self.config.knowledge.clone();
            let tool = tool_name.to_string();
            let max_pinned_bytes = tools::knowledge::effective_pinned_brief_budget(
                settings.max_pinned_brief_bytes,
                Some(self.active_max_tool_output_size),
            );
            let already_inlined = self.session.injected_knowledge_sources.clone();
            if let Ok(Some(brief)) = tokio::task::spawn_blocking(move || {
                tools::knowledge::format_tool_use_brief_with_budget_and_excluded(
                    &settings,
                    &tool,
                    max_pinned_bytes,
                    &already_inlined,
                )
            })
            .await
            {
                if !output.is_empty() {
                    output.push_str("\n\n");
                }
                output.push_str(&brief.text);
                self.session
                    .injected_knowledge_sources
                    .extend(brief.inlined_source_ids);
            }
        }

        // 2. Argument-aware FTS5 lookup on non-error calls, deduplicated by
        //    full-source `source_id` and previously queried `(source_id, header)` chunks.
        if cfg.lookup_on_use && !failed {
            let settings = self.config.knowledge.clone();
            let tool = tool_name.to_string();
            let args = arguments.clone();
            let excluded = self.session.injected_knowledge_sources.clone();
            let excluded_chunks = self.session.surfaced_knowledge_chunks.clone();
            if let Ok(Some(hints)) = tokio::task::spawn_blocking(move || {
                tools::knowledge::format_tool_use_hints_excluding_chunks(
                    &settings,
                    &tool,
                    &args,
                    &excluded,
                    &excluded_chunks,
                )
            })
            .await
            {
                if !output.is_empty() {
                    output.push_str("\n\n");
                }
                output.push_str(&hints.text);
                self.session
                    .injected_knowledge_sources
                    .extend(hints.source_ids);
            }
        }
    }

    /// Tracks per-session failure/recovery and successful-use state for tools
    /// opted into `nudge_on_recovery` and/or `nudge_on_use`, returning at most
    /// one concise lesson-capture reminder per call.
    pub(super) fn record_tool_knowledge_outcome(
        &mut self,
        tool_name: &str,
        failed: bool,
    ) -> Option<String> {
        if !tools::is_tool_enabled_for_turn(
            <tools::knowledge::Tool as tools::ToolMeta>::NAME,
            &self.config,
            &self.session.tools,
            self.turn.skill.name.as_deref(),
        ) {
            return None;
        }
        let cfg = self.config.knowledge.tool_config(tool_name)?.clone();
        if !cfg.nudge_on_recovery && !cfg.nudge_on_use {
            return None;
        }
        if failed {
            if cfg.nudge_on_recovery {
                self.session
                    .errored_knowledge_tools
                    .insert(tool_name.to_string());
            }
            return None;
        }

        if cfg.nudge_on_use {
            let count = self
                .session
                .knowledge_tool_use_counts
                .entry(tool_name.to_string())
                .or_insert(0);
            *count = count.saturating_add(1);
        }

        if cfg.nudge_on_recovery
            && self.session.errored_knowledge_tools.remove(tool_name)
            && let Some(nudge) =
                tools::knowledge::format_tool_recovery_nudge(&self.config.knowledge, tool_name)
        {
            // Avoid stacking a general-use nudge on top of a recovery nudge in this session.
            self.session
                .nudged_knowledge_tools
                .insert(tool_name.to_string());
            return Some(nudge);
        }

        if cfg.nudge_on_use && !self.session.nudged_knowledge_tools.contains(tool_name) {
            let count = self
                .session
                .knowledge_tool_use_counts
                .get(tool_name)
                .copied()
                .unwrap_or(0);
            if count >= cfg.effective_nudge_on_use_after() {
                self.session
                    .nudged_knowledge_tools
                    .insert(tool_name.to_string());
                return tools::knowledge::format_tool_use_nudge(&self.config.knowledge, tool_name);
            }
        }

        None
    }

    async fn complete_tool_exec(
        &mut self,
        source: ToolExecSource,
        output: String,
        truncated: bool,
        is_error: bool,
        knowledge_failed_outcome: Option<bool>,
    ) {
        self.complete_tool_exec_with_briefs(
            source,
            output,
            truncated,
            is_error,
            knowledge_failed_outcome,
            None,
        )
        .await;
    }

    async fn complete_tool_exec_with_briefs(
        &mut self,
        source: ToolExecSource,
        mut output: String,
        truncated: bool,
        is_error: bool,
        knowledge_failed_outcome: Option<bool>,
        surfaced_briefs: Option<tools::knowledge::LoadedToolBriefs>,
    ) {
        let is_model_tool = matches!(source, ToolExecSource::Model { .. });
        let affects_context = source.include_in_context()
            || matches!(
                &source,
                ToolExecSource::ManualTool { tool_name, .. }
                    if matches!(tool_name.as_str(), "memory" | "plan" | tools::LOAD_TOOLS_NAME)
            );
        let mut appended_message = true;
        match source {
            ToolExecSource::Model {
                tool_name,
                arguments,
                ..
            } => {
                self.inflight
                    .flags
                    .loop_guard
                    .record_outcome(&tool_name, &arguments, is_error);
                self.apply_tool_side_effects(ToolSideEffect {
                    tool_name: &tool_name,
                    arguments: &arguments,
                    output: &output,
                    truncated,
                    is_error,
                    include_in_context: true,
                    surfaced_briefs,
                })
                .await;
                if let Some(failed) = knowledge_failed_outcome {
                    self.attach_tool_knowledge_recall(&tool_name, &arguments, failed, &mut output)
                        .await;
                    if (failed || !self.has_pending_bg_task_for_tool(&tool_name))
                        && let Some(nudge) = self.record_tool_knowledge_outcome(&tool_name, failed)
                    {
                        if !output.is_empty() {
                            output.push_str("\n\n");
                        }
                        output.push_str(&nudge);
                    }
                }
                self.session.messages.push(ChatMessage::new_tool(
                    tool_name, output, truncated, is_error,
                ));
                info!("Tool execution completed and recorded to chat history.");
            }
            ToolExecSource::ManualShell {
                command,
                include_in_context,
            } => {
                self.session.messages.push(ChatMessage {
                    truncated,
                    include_in_context,
                    ..ChatMessage::new("local", format!("$ {command}\n{output}"))
                });
            }
            ToolExecSource::ManualTool {
                tool_name,
                summary,
                arguments,
                include_in_context,
            } => {
                self.apply_tool_side_effects(ToolSideEffect {
                    tool_name: &tool_name,
                    arguments: &arguments,
                    output: &output,
                    truncated,
                    is_error,
                    include_in_context,
                    surfaced_briefs,
                })
                .await;
                let quiet_manual = !include_in_context
                    && !is_error
                    && tools::tool_quiet_manual_on_success(&tool_name, &arguments);
                if quiet_manual {
                    info!("Manual tool {summary} completed quietly: {output}");
                    self.emit_activity_log(crate::engine::ActivityLogLevel::Info, summary, output);
                    appended_message = false;
                } else {
                    if is_error {
                        self.emit_activity_log(
                            crate::engine::ActivityLogLevel::Error,
                            &summary,
                            &output,
                        );
                    }
                    self.session.messages.push(ChatMessage {
                        truncated,
                        include_in_context,
                        tool_name: Some(summary),
                        ..ChatMessage::new("local", output)
                    });
                }
            }
        }

        if appended_message {
            self.save_and_emit_chat(Vec::new()).await;
        }
        if affects_context {
            self.emit_estimated_token_usage();
        }
        let _ = self.tx.send(EngineEvent::ToolCompleted);
        if is_model_tool {
            self.process_pending_tools().await;
        } else {
            self.flush_queued_interjections().await;
        }
    }

    fn spawn_tool_condensation(
        &mut self,
        pending: &PendingTruncatedTool,
        use_full: bool,
        guide_prompt: Option<String>,
    ) {
        let tool_name = match &pending.source {
            ToolExecSource::Model { tool_name, .. } => tool_name.clone(),
            ToolExecSource::ManualShell { .. } => "shell_command".to_string(),
            ToolExecSource::ManualTool { summary, .. } => summary.clone(),
        };
        let mode_label = if use_full { "full" } else { "truncated" };
        let _ = self.tx.send(EngineEvent::ToolStarted {
            summary: format!("condensing ({mode_label}) {}", pending.summary),
            label: None,
        });

        let provider = self.provider;
        let client = self.client.clone();
        let model = self.model.clone();
        let config = self.config.clone();
        let num_ctx = self.turn.num_ctx;
        let limit_used = if use_full {
            pending.full_cap_bytes
        } else {
            self.active_max_tool_output_size
        };
        let source_text = if use_full {
            pending.full_output.clone()
        } else {
            pending.truncated_output.clone()
        };
        let summary = pending.summary.clone();

        let last_user_query = self
            .session
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user" && !m.content.trim().is_empty())
            .map_or_default(|m| m.content.clone());

        self.spawn_with_tx(move |tx| async move {
            let res = provider
                .condense_tool_output(
                    client,
                    model,
                    config,
                    num_ctx,
                    limit_used,
                    &tool_name,
                    &summary,
                    &last_user_query,
                    guide_prompt.as_deref(),
                    &source_text,
                )
                .await;
            let _ = tx.send(EngineEvent::ToolCondensed(res));
        });
    }

    fn spawn_tool_execution(&mut self, call: ToolCall, feedback: Option<String>) {
        let sig = tools::call_signature(&call);
        let label = tools::tool_header_label(&call.function.name, &call.function.arguments);
        let _ = self.tx.send(EngineEvent::ToolStarted {
            summary: sig.clone(),
            label,
        });

        let needs_injected_knowledge = call.function.name == tools::LOAD_TOOLS_NAME
            || call.function.name == <tools::knowledge::Tool as tools::ToolMeta>::NAME;
        if needs_injected_knowledge {
            self.ensure_prompt_playbooks_recorded();
        }
        let injected_knowledge =
            needs_injected_knowledge.then(|| self.session.injected_knowledge_sources.clone());
        let cfg = self.config.clone();
        let active_skill = self.active_turn_skill().map(String::from);
        let session_id = self.session.id.clone();
        let session_tools = self.session.tools.clone();
        let max_out = self.active_max_tool_output_size;
        let full_cap = self.context_padded_capture_limit();
        let attachments = Arc::clone(&self.attachments);
        let bg_tasks = self.background_spawner();
        let source = ToolExecSource::Model {
            tool_name: call.function.name.clone(),
            summary: sig,
            arguments: call.function.arguments.clone(),
        };

        self.spawn_with_tx(move |tx| async move {
            let mut res = tools::execute(
                &call,
                tools::ToolExecEnv::new(&cfg, max_out, full_cap)
                    .with_active_skill(active_skill.as_deref())
                    .with_session_id(Some(session_id.as_str()))
                    .with_session_tools(&session_tools)
                    .with_attachments(Some(&attachments))
                    .with_bg_tasks(bg_tasks.as_ref())
                    .with_injected_knowledge_sources(injected_knowledge.as_ref()),
            )
            .await;
            if let Some(fb) = feedback.filter(|s| !s.is_empty()) {
                let suffix = format!("\n\n[User attached a message]: {fb}");
                res.truncated_output.push_str(&suffix);
                res.full_output.push_str(&suffix);
            }
            let _ = tx.send(EngineEvent::ToolExecFinished(source, res));
        });
    }

    fn format_unavailable_tool_error(&self, tool_name: &str) -> String {
        let is_known =
            tool_name == tools::LOAD_TOOLS_NAME || tools::ALL_TOOL_NAMES.contains(&tool_name);
        let active_skill = self.active_turn_skill();
        let mut msg = if is_known {
            if let Some(skill_name) = active_skill
                && tools::is_tool_session_enabled(tool_name, &self.config, &self.session.tools)
            {
                format!(
                    "Error: Tool '{tool_name}' is not available in the active skill '@{skill_name}'."
                )
            } else {
                format!("Error: Tool '{tool_name}' is disabled for this turn.")
            }
        } else {
            format!("Error: Unknown tool '{tool_name}'.")
        };

        let available =
            tools::TurnToolSet::new(&self.config, &self.session.tools, active_skill).schema_names();
        if available.is_empty() {
            msg.push_str(" No tools are enabled for this turn.");
        } else {
            let _ = write!(
                msg,
                " Available tools for this turn: {}.",
                available.join(", ")
            );
        }

        if let Some(handoff) = self.active_workflow_always_handoff() {
            let _ = write!(
                msg,
                " You are currently on workflow step {}/{} ('{}') of '{}'. Finish this step with a brief text response (no further tool calls) so the workflow can advance to step {}/{} ('{}'), which activates '@{}' and its tools.",
                handoff.step_index,
                handoff.total_steps,
                handoff.step_label,
                handoff.wf_name,
                handoff.step_index + 1,
                handoff.total_steps,
                handoff.next_label,
                handoff.next_skill,
            );
        }

        msg
    }

    pub(super) async fn process_pending_tools(&mut self) {
        // Ensure any in-flight background session save has completed before
        // spawning the next tool, to avoid concurrent WAL write-lock contention.
        self.flush_save_task().await;

        if self.flush_queued_interjections().await {
            return;
        }

        let mut modified = false;

        while let Some(call) = self.inflight.tools.pending_tools.front() {
            // Loop guard: intercept repetitive call patterns or consecutive
            // target-specific failure streaks before prompting, executing, or
            // rejecting. This runs for disabled/unknown tools too — otherwise a
            // model that hammers an unavailable tool (e.g. `read_file` in a step
            // whose skill only allows `git`) would be rejected forever without
            // ever escalating to a nudge or hard abort.
            match self
                .inflight
                .flags
                .loop_guard
                .check_call(&call.function.name, &call.function.arguments)
            {
                tools::loop_guard::LoopGuardAction::Allow => {}
                tools::loop_guard::LoopGuardAction::Nudge(nudge) => {
                    let tool_name = call.function.name.clone();
                    let tool_args = call.function.arguments.clone();
                    warn!(
                        "LoopGuard: blocking repetitive/failing tool call '{tool_name}' — nudging model"
                    );
                    self.session.messages.push(ChatMessage::new_tool(
                        &tool_name,
                        nudge.clone(),
                        false,
                        true,
                    ));
                    // Prominent, persisted banner so the intervention is obvious in
                    // the UI — the tool result above is collapsed by default and
                    // easy to miss.
                    self.push_loop_guard_banner(&nudge);
                    self.close_unresolved_tool_calls(
                        "Skipped remaining tool call after LoopGuard intervention.",
                    );
                    self.inflight
                        .flags
                        .loop_guard
                        .clear_after_nudge(&tool_name, &tool_args);
                    self.save_and_emit_chat(Vec::new()).await;
                    self.emit_estimated_token_usage();
                    let turn = self.turn.clone();
                    self.spawn_model_turn(&turn).await;
                    return;
                }
                tools::loop_guard::LoopGuardAction::Abort(reason) => {
                    let tool_name = call.function.name.clone();
                    warn!(
                        "LoopGuard: hard-aborting turn on persistent '{tool_name}' loop: {reason}"
                    );
                    self.session.messages.push(ChatMessage::new_tool(
                        &tool_name,
                        reason.clone(),
                        false,
                        true,
                    ));
                    self.close_unresolved_tool_calls(
                        "Skipped remaining tool call after LoopGuard abort.",
                    );
                    self.inflight.flags.loop_guard.reset();
                    self.session.auto_plan_turns = 0;
                    self.inflight.flags.user_declined_tool_in_turn = false;
                    self.save_and_emit_chat(Vec::new()).await;
                    self.emit_estimated_token_usage();
                    if self.session.workflow.is_active() {
                        self.abort_workflow_if_active(&reason).await;
                    } else {
                        self.restore_turn_model_if_needed();
                        self.emit_error(reason).await;
                    }
                    self.flush_queued_interjections().await;
                    return;
                }
            }

            if !tools::is_tool_enabled_for_turn(
                &call.function.name,
                &self.config,
                &self.session.tools,
                self.active_turn_skill(),
            ) {
                let call = match self.inflight.tools.pending_tools.pop_front() {
                    Some(c) => c,
                    None => break,
                };
                warn!(
                    "Rejecting disabled tool call '{}' without prompting",
                    call.function.name
                );
                let err_msg = self.format_unavailable_tool_error(&call.function.name);
                self.session.messages.push(ChatMessage::new_tool(
                    &call.function.name,
                    err_msg,
                    false,
                    true,
                ));
                // Record the rejection as a failed outcome so that repeated
                // identical rejections accumulate in the LoopGuard and escalate
                // to a nudge / hard abort instead of looping forever.
                let call_key = tools::loop_guard::LoopGuard::call_key(
                    &call.function.name,
                    &call.function.arguments,
                );
                self.inflight
                    .flags
                    .loop_guard
                    .record(&call.function.name, &call_key);
                self.inflight.flags.loop_guard.record_outcome(
                    &call.function.name,
                    &call.function.arguments,
                    true,
                );
                modified = true;
                continue;
            }

            if !self.is_call_auto_approved(call) {
                if modified {
                    self.save_and_emit_chat(Vec::new()).await;
                    self.emit_estimated_token_usage();
                }
                self.prompt_next_tool();
                return;
            }

            let (index, total) = self.tool_batch_progress();
            let call = match self.inflight.tools.pending_tools.pop_front() {
                Some(c) => c,
                None => break,
            };
            let sig = tools::call_signature(&call);
            info!(
                "Auto-approving tool call '{}' ({index}/{total}, max_tool_output_size: {})",
                sig, self.active_max_tool_output_size
            );

            let call_key = tools::loop_guard::LoopGuard::call_key(
                &call.function.name,
                &call.function.arguments,
            );
            self.inflight
                .flags
                .loop_guard
                .record(&call.function.name, &call_key);

            if modified {
                self.save_and_emit_chat(Vec::new()).await;
                self.emit_estimated_token_usage();
            }
            self.flush_save_task().await;
            self.spawn_tool_execution(call, None);
            return;
        }

        if modified {
            self.save_and_emit_chat(Vec::new()).await;
            self.emit_estimated_token_usage();
        }

        let turn = self.turn.clone();
        self.spawn_model_turn(&turn).await;
    }

    pub(super) async fn handle_resolve_tool(
        &mut self,
        approved: bool,
        always_approve: bool,
        feedback: String,
        turn: TurnConfig,
    ) {
        self.update_turn_preserving_skill(turn);
        let Some(call) = self.inflight.tools.pending_tools.pop_front() else {
            return;
        };

        let sig = tools::call_signature(&call);
        let trimmed_fb = feedback.trim().to_string();

        if call.function.name == tools::ASK_USER_NAME {
            info!("Resolving ask_user prompt. Answered/Approved: {}", approved);
            self.inflight.flags.user_declined_tool_in_turn = !approved;
            let answer = tools::ask_user::resolve_user_answer(
                &call.function.arguments,
                approved,
                &trimmed_fb,
            );
            self.session.messages.push(ChatMessage::new_tool(
                call.function.name,
                answer,
                false,
                false,
            ));
            self.save_and_emit_chat(Vec::new()).await;
            self.emit_estimated_token_usage();
            self.process_pending_tools().await;
            return;
        }

        if approved && always_approve {
            info!("Adding '{}' to session auto-approve rules", sig);
            self.session.auto_approve.insert(sig.clone());
        }

        info!(
            "Resolving tool call: {}. Approved: {}, Always: {} (max_tool_output_size: {})",
            sig, approved, always_approve, self.active_max_tool_output_size
        );

        if approved {
            let call_key = tools::loop_guard::LoopGuard::call_key(
                &call.function.name,
                &call.function.arguments,
            );
            self.inflight
                .flags
                .loop_guard
                .record(&call.function.name, &call_key);
            // Flush any pending background session save to release the WAL
            // write lock before the next tool opens its own connection.
            self.flush_save_task().await;
            self.spawn_tool_execution(call, (!trimmed_fb.is_empty()).then_some(trimmed_fb));
        } else {
            self.inflight.flags.user_declined_tool_in_turn = true;
            let mut internal_out = String::from("The user declined to run this command.");
            if !trimmed_fb.is_empty() {
                let _ = write!(
                    internal_out,
                    " User provided this reason/message: {trimmed_fb}"
                );
            }
            self.session.messages.push(ChatMessage {
                is_declined: true,
                ..ChatMessage::new_tool(call.function.name, internal_out, false, false)
            });
            self.save_and_emit_chat(Vec::new()).await;
            self.emit_estimated_token_usage();
            info!("Tool declination recorded to chat history.");
            self.process_pending_tools().await;
        }
    }

    pub(super) async fn handle_resolve_truncated_tool(
        &mut self,
        action: TruncatedToolAction,
        guide_prompt: String,
        turn: TurnConfig,
    ) {
        self.update_turn_preserving_skill(turn);
        let Some(pending) = self.inflight.tools.pending_truncated.take() else {
            return;
        };
        let trimmed_guide = guide_prompt.trim().to_string();
        let guide_opt = (!trimmed_guide.is_empty()).then_some(trimmed_guide);
        info!(
            "Resolving truncated tool output for '{}': {:?}",
            pending.summary, action
        );

        match action {
            TruncatedToolAction::ProceedTruncated => {
                self.complete_tool_exec(
                    pending.source,
                    pending.truncated_output,
                    true,
                    false,
                    Some(pending.had_failure),
                )
                .await;
            }
            TruncatedToolAction::ProceedFull => {
                let still_truncated = pending.raw_bytes > pending.full_cap_bytes;
                self.complete_tool_exec_with_briefs(
                    pending.source,
                    pending.full_output,
                    still_truncated,
                    false,
                    Some(pending.had_failure),
                    pending.surfaced_briefs,
                )
                .await;
            }
            TruncatedToolAction::Discard => match pending.source {
                ToolExecSource::Model { .. } => {
                    let mut msg = format!(
                        "[DISCARDED: Output from '{}' ({} bytes) exceeded the {} byte limit and was discarded by the user. Try a more targeted query or read smaller ranges.]",
                        pending.summary, pending.raw_bytes, self.active_max_tool_output_size
                    );
                    if let Some(ref note) = guide_opt {
                        let _ = write!(msg, "\n\n[User attached a message]: {note}");
                    }
                    self.complete_tool_exec(pending.source, msg, false, false, None)
                        .await;
                }
                ToolExecSource::ManualShell { .. } | ToolExecSource::ManualTool { .. } => {
                    info!(
                        "Discarded truncated manual command/tool output for '{}'",
                        pending.summary
                    );
                    let _ = self.tx.send(EngineEvent::ToolCompleted);
                    self.emit_chat();
                    self.flush_queued_interjections().await;
                }
            },
            TruncatedToolAction::CondenseTruncated | TruncatedToolAction::CondenseFull => {
                let use_full = matches!(action, TruncatedToolAction::CondenseFull);
                self.spawn_tool_condensation(&pending, use_full, guide_opt);
                self.inflight.tools.pending_truncated = Some(pending);
            }
        }
    }

    pub(super) fn handle_run_shell_command(&mut self, raw_cmd: &str, include_in_context: bool) {
        if self.is_turn_active() {
            return;
        }

        let cmd_str = raw_cmd.trim().to_string();
        let Some(parts) = shlex::split(&cmd_str).filter(|p| !p.is_empty()) else {
            return;
        };

        let prefix = if include_in_context { "!!" } else { "!" };
        info!("Executing manual shell command ({prefix}): {cmd_str}");
        let _ = self.tx.send(EngineEvent::ToolStarted {
            summary: format!("{prefix} {cmd_str}"),
            label: None,
        });

        let cfg = self.config.clone();
        let max_out = self.active_max_tool_output_size;
        let full_cap = self.context_padded_capture_limit();
        let source = ToolExecSource::ManualShell {
            command: cmd_str,
            include_in_context,
        };

        self.spawn_with_tx(move |tx| async move {
            let res =
                tools::run_manual_command(&parts[0], &parts[1..], &cfg, max_out, full_cap).await;
            let _ = tx.send(EngineEvent::ToolExecFinished(source, res));
        });
    }

    pub(super) async fn handle_run_manual_tool(
        &mut self,
        raw_input: String,
        include_in_context: bool,
    ) {
        if self.is_turn_active() {
            return;
        }

        let (call, summary) = match tools::parse_manual_tool_call(&raw_input) {
            Ok(res) => res,
            Err(e) => {
                self.emit_error(e.to_string()).await;
                return;
            }
        };

        let prefix = if include_in_context { "//" } else { "/" };
        let quiet_manual = !include_in_context
            && tools::tool_quiet_manual_on_success(&call.function.name, &call.function.arguments);
        info!("Executing manual tool call ({prefix}): {summary}");
        if !quiet_manual {
            let _ = self.tx.send(EngineEvent::ToolStarted {
                summary: format!("{prefix}{summary}"),
                label: None,
            });
        }

        let cfg = self.config.clone();
        let active_skill = self.active_turn_skill().map(String::from);
        let session_id = self.session.id.clone();
        let session_tools = self.session.tools.clone();
        let max_out = self.active_max_tool_output_size;
        let full_cap = self.context_padded_capture_limit();
        let attachments = Arc::clone(&self.attachments);
        let bg_tasks = self
            .background_spawner()
            .map(|s| s.with_include_in_context(include_in_context));
        let source = ToolExecSource::ManualTool {
            tool_name: call.function.name.clone(),
            summary,
            arguments: call.function.arguments.clone(),
            include_in_context,
        };

        self.spawn_with_tx(move |tx| async move {
            let res = tools::execute_manual(
                &call,
                tools::ToolExecEnv::new(&cfg, max_out, full_cap)
                    .with_active_skill(active_skill.as_deref())
                    .with_session_id(Some(session_id.as_str()))
                    .with_session_tools(&session_tools)
                    .with_attachments(Some(&attachments))
                    .with_bg_tasks(bg_tasks.as_ref()),
            )
            .await;
            let _ = tx.send(EngineEvent::ToolExecFinished(source, res));
        });
    }

    pub(super) async fn on_tool_exec_finished(
        &mut self,
        source: ToolExecSource,
        res: ToolExecutionOutput,
    ) {
        self.finish_active_task();
        self.sync_attachments_if_changed().await;
        if let ToolExecSource::ManualTool { ref tool_name, .. } = source {
            self.sync_tool_side_effects(tool_name);
        }

        let had_failure =
            tools::knowledge::output_indicates_failure(&res.full_output, res.is_error);

        if res.truncated
            && source.include_in_context()
            && self.inflight.queued_interjections.is_empty()
        {
            let (tool_name, modal_summary, index, total) = match &source {
                ToolExecSource::Model {
                    tool_name, summary, ..
                } => {
                    let (idx, tot) = self.tool_batch_progress();
                    (
                        tool_name.clone(),
                        summary.clone(),
                        idx.saturating_sub(1).max(1),
                        tot,
                    )
                }
                ToolExecSource::ManualShell { command, .. } => {
                    ("shell".into(), format!("!! {command}"), 1, 1)
                }
                ToolExecSource::ManualTool {
                    tool_name, summary, ..
                } => (tool_name.clone(), format!("//{summary}"), 1, 1),
            };

            let preview = res.truncated_output.clone();
            let full_cap_bytes = self.context_padded_capture_limit();
            self.inflight.tools.pending_truncated = Some(PendingTruncatedTool {
                source,
                summary: modal_summary.clone(),
                truncated_output: res.truncated_output,
                full_output: res.full_output,
                raw_bytes: res.raw_bytes,
                full_cap_bytes,
                had_failure,
                surfaced_briefs: res.surfaced_briefs,
            });
            let _ = self.tx.send(EngineEvent::TruncatedToolResolutionRequested {
                tool_name,
                summary: modal_summary,
                preview,
                raw_bytes: res.raw_bytes,
                max_size: self.active_max_tool_output_size,
                full_cap_bytes,
                index,
                total,
            });
            return;
        }

        self.complete_tool_exec_with_briefs(
            source,
            res.truncated_output,
            res.truncated,
            res.is_error,
            Some(had_failure),
            res.surfaced_briefs,
        )
        .await;
    }

    pub(super) async fn on_tool_condensed(&mut self, res: Result<String, String>) {
        self.finish_active_task();
        let Some(pending) = self.inflight.tools.pending_truncated.take() else {
            return;
        };

        match res {
            Ok(condensed) => {
                let final_out = format!(
                    "[CONDENSED: Original output from '{}' ({} bytes) exceeded the {} byte limit and was condensed by the model.]\n\n{}",
                    pending.summary,
                    pending.raw_bytes,
                    self.active_max_tool_output_size,
                    condensed.trim()
                );
                self.complete_tool_exec(
                    pending.source,
                    final_out,
                    false,
                    false,
                    Some(pending.had_failure),
                )
                .await;
            }
            Err(err) => {
                error!(
                    "Failed to condense tool output for '{}': {err}",
                    pending.summary
                );
                self.emit_error(format!(
                    "Failed to condense truncated tool output: {err}. Proceeding with truncated output."
                ))
                .await;
                self.complete_tool_exec(
                    pending.source,
                    pending.truncated_output,
                    true,
                    false,
                    Some(pending.had_failure),
                )
                .await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::skills::parse_skill_markdown;
    use crate::tools::ToolFunction;
    use serde_json::json;
    use std::path::Path;
    use tokio::sync::mpsc::unbounded_channel;

    #[test]
    fn skill_auto_approve_applies_only_when_skill_is_active() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.auto_approve = vec!["read_file".to_string()];

        let coder = parse_skill_markdown(
            r#"+++
name = "coder"
command = "coder"
tools = ["edit_file", "read_file", "cargo"]
auto_approve = ["edit_file", "cargo:check"]
+++
Coder."#,
            Path::new("/tmp/coder"),
        )
        .unwrap();
        cfg.skills = crate::skills::resolve_skills(vec![coder]);

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        let edit_call = ToolCall {
            function: ToolFunction {
                name: "edit_file".to_string(),
                arguments: json!({}),
            },
            thought_signature: None,
        };
        let read_call = ToolCall {
            function: ToolFunction {
                name: "read_file".to_string(),
                arguments: json!({}),
            },
            thought_signature: None,
        };
        let cargo_check = ToolCall {
            function: ToolFunction {
                name: "cargo".to_string(),
                arguments: json!({ "action": "check" }),
            },
            thought_signature: None,
        };
        let cargo_fmt = ToolCall {
            function: ToolFunction {
                name: "cargo".to_string(),
                arguments: json!({ "action": "fmt" }),
            },
            thought_signature: None,
        };

        // Without active skill, only global `auto_approve` (`read_file`) applies.
        assert!(engine.is_call_auto_approved(&read_call));
        assert!(!engine.is_call_auto_approved(&edit_call));
        assert!(!engine.is_call_auto_approved(&cargo_check));

        // With `coder` active, skill-level `auto_approve` applies alongside global rules.
        engine.turn.skill.name = Some("coder".to_string());
        assert!(engine.is_call_auto_approved(&read_call));
        assert!(engine.is_call_auto_approved(&edit_call));
        assert!(engine.is_call_auto_approved(&cargo_check));
        assert!(!engine.is_call_auto_approved(&cargo_fmt));
    }

    #[test]
    fn auto_approve_all_toggle_defaults_off_and_overrides_rules() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        // Start with an empty whitelist so only the toggle can auto-approve.
        cfg.app.auto_approve.clear();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        let edit_call = ToolCall {
            function: ToolFunction {
                name: "edit_file".to_string(),
                arguments: json!({}),
            },
            thought_signature: None,
        };
        let ask_call = ToolCall {
            function: ToolFunction {
                name: tools::ASK_USER_NAME.to_string(),
                arguments: json!({ "question": "ok?" }),
            },
            thought_signature: None,
        };

        // Default is off: nothing auto-approved (except load_tools), ask_user never.
        assert!(!engine.config.app.auto_approve_all);
        assert!(!engine.is_call_auto_approved(&edit_call));
        assert!(!engine.is_call_auto_approved(&ask_call));

        // Toggle on: every non-interactive tool is auto-approved, but ask_user still prompts.
        engine.config.app.auto_approve_all = true;
        assert!(engine.is_call_auto_approved(&edit_call));
        assert!(!engine.is_call_auto_approved(&ask_call));
    }

    #[test]
    fn session_auto_approve_overrides_global_negation() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.auto_approve = vec!["git:*".to_string(), "!git:commit".to_string()];

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        let git_status = ToolCall {
            function: ToolFunction {
                name: "git".to_string(),
                arguments: json!({ "action": "status" }),
            },
            thought_signature: None,
        };
        let git_commit = ToolCall {
            function: ToolFunction {
                name: "git".to_string(),
                arguments: json!({ "action": "commit" }),
            },
            thought_signature: None,
        };

        assert!(engine.is_call_auto_approved(&git_status));
        assert!(!engine.is_call_auto_approved(&git_commit));

        // User chooses "Always approve" for `git:commit` in this session.
        engine.session.auto_approve.insert("git:commit".to_string());
        assert!(engine.is_call_auto_approved(&git_commit));
    }

    #[tokio::test]
    async fn core_engine_load_tools_slash_tools_fork_and_reset() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.app.enabled_tools = vec!["read_file".into(), "git".into(), "cargo".into()];
        cfg.app.core_tools = vec!["read_file".into()];

        let (tx, mut rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // `load_tools` is auto-approved even when `config.app.auto_approve` is empty
        // (e.g. upgraded user configs that predate `load_tools`).
        engine.config.app.auto_approve.clear();
        let load_call = ToolCall {
            function: ToolFunction {
                name: tools::LOAD_TOOLS_NAME.to_string(),
                arguments: json!({ "names": ["git"] }),
            },
            thought_signature: None,
        };
        assert!(engine.is_call_auto_approved(&load_call));

        // Applying `load_tools` side effect adds `git` to `session.tools.loaded` and emits event.
        engine.apply_load_tools_side_effect(&load_call.function.arguments);
        assert_eq!(engine.session.tools.loaded, vec!["git"]);
        let mut saw_updated = false;
        while let Ok(ev) = rx.try_recv() {
            if let EngineEvent::SessionToolsUpdated(st) = ev
                && st.loaded == vec!["git"]
            {
                saw_updated = true;
            }
        }
        assert!(saw_updated);

        // `/tools list` stays local-only (`include_in_context == false`).
        engine
            .handle_manage_session_tools(crate::engine::SessionToolsAction::List)
            .await;
        assert!(!engine.session.messages.last().unwrap().include_in_context);

        // `/tools +browser -read_file` force-enables disabled `browser` and disables core `read_file`.
        engine
            .handle_manage_session_tools(crate::engine::SessionToolsAction::Update {
                add: vec!["browser".into()],
                remove: vec!["read_file".into()],
            })
            .await;
        assert!(engine.session.messages.last().unwrap().include_in_context);
        assert!(engine.session.tools.is_force_enabled("browser"));
        assert!(engine.session.tools.is_loaded("browser"));
        assert!(engine.session.tools.is_force_disabled("read_file"));
        assert!(!tools::is_tool_enabled_for_turn(
            "read_file",
            &engine.config,
            &engine.session.tools,
            None,
        ));
        assert!(tools::is_tool_enabled_for_turn(
            "browser",
            &engine.config,
            &engine.session.tools,
            None,
        ));

        // Fork preserves `session.tools`.
        engine
            .session
            .messages
            .push(ChatMessage::new("assistant", "Reply"));
        let fork_idx = engine.session.messages.len() - 1;
        engine.handle_fork_session(fork_idx).await;
        assert_eq!(engine.session.tools.loaded, vec!["git", "browser"]);
        assert!(engine.session.tools.is_force_disabled("read_file"));

        // `/tools reset` clears all overrides back to `core_tools` and informs the model.
        engine
            .handle_manage_session_tools(crate::engine::SessionToolsAction::Reset)
            .await;
        assert!(engine.session.tools.loaded.is_empty());
        assert!(engine.session.tools.force_enabled.is_empty());
        assert!(engine.session.tools.force_disabled.is_empty());
        let reset_msg = engine.session.messages.last().unwrap();
        assert!(reset_msg.include_in_context);
        assert!(reset_msg.content.contains("git, browser"));

        // Reload `git`, then `/reset` clears `session.tools`.
        engine.apply_load_tools_side_effect(&load_call.function.arguments);
        assert_eq!(engine.session.tools.loaded, vec!["git"]);
        engine.handle_reset_chat().await;
        assert!(engine.session.tools.loaded.is_empty());
    }

    #[test]
    fn parse_plan_update_kind_extracts_deltas() {
        assert_eq!(
            parse_plan_update_kind(
                &json!({ "action": "add" }),
                "Added #1, #2.\n\nSession plan (2 total):\n  #1 First\n  #2 Second"
            ),
            PlanUpdateKind::Added { ids: vec![1, 2] }
        );
        assert_eq!(
            parse_plan_update_kind(
                &json!({ "action": "update", "id": 2 }),
                "Updated task #2 (\"Renamed\").\n\nSession plan (2 total):"
            ),
            PlanUpdateKind::Updated { id: 2 }
        );
        assert_eq!(
            parse_plan_update_kind(
                &json!({ "action": "remove", "id": 1 }),
                "Removed task #1 (\"Fix parser (edge)\").\n\nSession plan (1 total):"
            ),
            PlanUpdateKind::Removed {
                id: 1,
                title: "Fix parser (edge)".into()
            }
        );
        assert_eq!(
            parse_plan_update_kind(
                &json!({ "action": "clear" }),
                "Cleared 2 task(s).\n  #2 Second\n  #3 Third"
            ),
            PlanUpdateKind::Cleared {
                removed: vec![(2, "Second".into()), (3, "Third".into())]
            }
        );
        assert_eq!(
            parse_plan_update_kind(&json!({ "action": "list" }), "Session plan (1 total):"),
            PlanUpdateKind::Listed
        );
    }

    #[tokio::test]
    async fn loop_guard_abort_stops_turn_and_emits_error_without_spawning() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        let (tx, mut rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        let args =
            json!({ "files": [{ "file_path": "src/shape.rs", "start_line": 1, "end_line": 8 }] });
        let key = tools::loop_guard::LoopGuard::call_key("read_file", &args);

        // Prime LoopGuard past both soft nudges so the next identical call triggers Abort.
        engine.inflight.flags.loop_guard.record("read_file", &key);
        engine.inflight.flags.loop_guard.record("read_file", &key);
        engine
            .inflight
            .flags
            .loop_guard
            .clear_after_nudge("read_file", &args);
        engine
            .inflight
            .flags
            .loop_guard
            .clear_after_nudge("read_file", &args);

        let call = ToolCall {
            function: ToolFunction {
                name: "read_file".to_string(),
                arguments: args,
            },
            thought_signature: None,
        };
        engine.session.messages.push(ChatMessage {
            tool_calls: Some(vec![call.clone()]),
            ..ChatMessage::new("assistant", "")
        });
        engine.inflight.tools.pending_tools.push_back(call);

        engine.process_pending_tools().await;

        assert!(engine.inflight.tools.pending_tools.is_empty());
        assert!(!engine.is_busy(), "Abort must not spawn another model turn");

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert!(
            events.iter().any(|e| matches!(
                e,
                EngineEvent::Error(msg) if msg.contains("LoopGuard aborted turn")
            )),
            "expected EngineEvent::Error on LoopGuard abort, got {events:?}"
        );
    }

    #[test]
    fn loop_guard_nudge_banner_is_persisted_as_local_message() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        engine.push_loop_guard_banner(
            "⚠️ LoopGuard: You've been calling `read_file` repeatedly with the same parameters.",
        );

        let banner = engine
            .session
            .messages
            .last()
            .expect("expected banner message");
        assert_eq!(banner.role, "local");
        assert!(
            !banner.include_in_context,
            "banner must stay out of model context"
        );
        assert_eq!(banner.tool_name.as_deref(), Some("LoopGuard"));
        assert!(banner.content.contains("LoopGuard"));
    }

    #[tokio::test]
    async fn loop_guard_abort_aborts_active_workflow() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        let (tx, mut rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        engine.session.workflow = crate::engine::WorkflowState {
            name: Some("ship".to_string()),
            step_index: 1,
            iteration: 1,
            ..Default::default()
        };

        let args =
            json!({ "files": [{ "file_path": "src/shape.rs", "start_line": 1, "end_line": 8 }] });
        let key = tools::loop_guard::LoopGuard::call_key("read_file", &args);

        engine.inflight.flags.loop_guard.record("read_file", &key);
        engine.inflight.flags.loop_guard.record("read_file", &key);
        engine
            .inflight
            .flags
            .loop_guard
            .clear_after_nudge("read_file", &args);
        engine
            .inflight
            .flags
            .loop_guard
            .clear_after_nudge("read_file", &args);

        let call = ToolCall {
            function: ToolFunction {
                name: "read_file".to_string(),
                arguments: args,
            },
            thought_signature: None,
        };
        engine.session.messages.push(ChatMessage {
            tool_calls: Some(vec![call.clone()]),
            ..ChatMessage::new("assistant", "")
        });
        engine.inflight.tools.pending_tools.push_back(call);

        engine.process_pending_tools().await;

        assert!(!engine.session.workflow.is_active());
        assert!(!engine.is_busy(), "Abort must not spawn another model turn");

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert!(
            events.iter().any(|e| matches!(
                e,
                EngineEvent::WorkflowFailed { name, reason }
                    if name == "ship" && reason.contains("LoopGuard aborted turn")
            )),
            "expected EngineEvent::WorkflowFailed on LoopGuard abort, got {events:?}"
        );
    }

    #[tokio::test]
    async fn loop_guard_aborts_repeated_disabled_tool_calls() {
        // Regression test for the tesseract `ship`/commit loop: a tool that is
        // disabled for the turn (e.g. `read_file` in a step whose skill only
        // allows `git`) used to be rejected with "Unknown tool" forever, and the
        // rejection path `continue`d *before* the LoopGuard was consulted — so
        // the model could repeat the identical failing call indefinitely.
        // Rejections must now route through the guard so repeated identical
        // calls escalate to a hard abort instead of spinning.
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        let (tx, mut rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        // Force-disable `read_file` so it takes the "disabled/unknown" path.
        engine
            .session
            .tools
            .disable_tools(&["read_file".to_string()]);

        let args =
            json!({ "files": [{ "file_path": "src/main.rs", "start_line": 1, "end_line": 6 }] });
        let key = tools::loop_guard::LoopGuard::call_key("read_file", &args);

        // Prime the guard past both soft nudges so the next identical call aborts.
        engine.inflight.flags.loop_guard.record("read_file", &key);
        engine.inflight.flags.loop_guard.record("read_file", &key);
        engine
            .inflight
            .flags
            .loop_guard
            .clear_after_nudge("read_file", &args);
        engine
            .inflight
            .flags
            .loop_guard
            .clear_after_nudge("read_file", &args);

        let call = ToolCall {
            function: ToolFunction {
                name: "read_file".to_string(),
                arguments: args,
            },
            thought_signature: None,
        };
        engine.session.messages.push(ChatMessage {
            tool_calls: Some(vec![call.clone()]),
            ..ChatMessage::new("assistant", "")
        });
        engine.inflight.tools.pending_tools.push_back(call);

        engine.process_pending_tools().await;

        assert!(engine.inflight.tools.pending_tools.is_empty());
        assert!(!engine.is_busy(), "Abort must not spawn another model turn");

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        assert!(
            events.iter().any(|e| matches!(
                e,
                EngineEvent::Error(msg) if msg.contains("LoopGuard aborted turn")
            )),
            "expected LoopGuard abort for a repeated disabled tool call, got {events:?}"
        );
    }

    #[test]
    fn unavailable_tool_error_lists_available_tools_and_workflow_handoff() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.skills.push(crate::skills::SkillDefinition {
            name: "git-branch".into(),
            description: "branch".into(),
            command: "branch".into(),
            tools: vec!["git".into()],
            tools_restricted: true,
            ..Default::default()
        });
        cfg.skills.push(crate::skills::SkillDefinition {
            name: "coder".into(),
            description: "coder".into(),
            command: "coder".into(),
            tools: vec!["edit_file".into(), "create_file".into(), "plan".into()],
            tools_restricted: true,
            ..Default::default()
        });
        cfg.skills.push(crate::skills::SkillDefinition {
            name: "ship".into(),
            description: "ship".into(),
            command: "ship".into(),
            steps: vec![
                crate::skills::SkillStep {
                    label: "branch".into(),
                    skill: "git-branch".into(),
                    model: None,
                    gate_model: None,
                    context: crate::skills::StepContext::Shared,
                    args: String::new(),
                    gate: crate::skills::Gate::Always,
                    loop_to: None,
                },
                crate::skills::SkillStep {
                    label: "implement".into(),
                    skill: "coder".into(),
                    model: None,
                    gate_model: None,
                    context: crate::skills::StepContext::Shared,
                    args: String::new(),
                    gate: crate::skills::Gate::Plan,
                    loop_to: None,
                },
            ],
            ..Default::default()
        });

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();

        // Step 1 (`branch`, Gate::Always): calling `create_file` explains the skill
        // restriction, lists `git`, and instructs the model to finish so step 2 runs.
        engine.turn.skill.name = Some("git-branch".into());
        engine.session.workflow = crate::engine::WorkflowState {
            name: Some("ship".into()),
            step_index: 0,
            iteration: 0,
            task: "add shapes".into(),
            ..Default::default()
        };
        let err1 = engine.format_unavailable_tool_error("create_file");
        assert!(
            err1.contains("not available in the active skill '@git-branch'"),
            "{err1}"
        );
        assert!(
            err1.contains("Available tools for this turn: git."),
            "{err1}"
        );
        assert!(
            err1.contains("workflow step 1/2 ('branch') of 'ship'"),
            "{err1}"
        );
        assert!(
            err1.contains("step 2/2 ('implement'), which activates '@coder'"),
            "{err1}"
        );

        // Step 2 (`implement`, Gate::Plan): hallucinating `edit` reports unknown tool
        // and lists real tools (`create_file`, `edit_file`) without a handoff hint.
        engine.turn.skill.name = Some("coder".into());
        engine.session.workflow.step_index = 1;
        let err2 = engine.format_unavailable_tool_error("edit");
        assert!(err2.contains("Unknown tool 'edit'"), "{err2}");
        assert!(err2.contains("edit_file"), "{err2}");
        assert!(err2.contains("create_file"), "{err2}");
        assert!(
            !err2.contains("Finish this step"),
            "plan-gated step must not tell model to stop early: {err2}"
        );
    }

    #[tokio::test]
    async fn recovery_nudge_fires_once_after_tool_recovers_from_failure() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.tools.insert(
            "cargo".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["rust-ecosystem".into(), "cargo".into()],
                write_collection: Some("cargo".into()),
                ..config::ToolKnowledgeConfig::default()
            },
        );

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        let model_source = || ToolExecSource::Model {
            tool_name: "cargo".into(),
            summary: "cargo check".into(),
            arguments: json!({"action": "check"}),
        };

        // 1. Initial success with no prior failure produces no nudge.
        engine
            .complete_tool_exec(
                model_source(),
                "Finished dev".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let msg0 = &engine.session.messages.last().unwrap().content;
        assert!(!msg0.contains("Working knowledge:"));

        // 2. Soft command failure (`[Exit code: 101]`) arms the recovery flag without nudging yet.
        engine
            .complete_tool_exec(
                model_source(),
                "error[E0308]: mismatched types\n[Exit code: 101]".into(),
                false,
                false,
                Some(true),
            )
            .await;
        let msg1 = &engine.session.messages.last().unwrap().content;
        assert!(!msg1.contains("Working knowledge:"));
        assert!(engine.session.errored_knowledge_tools.contains("cargo"));

        // 3. Subsequent success emits the recovery nudge once and clears the flag.
        engine
            .complete_tool_exec(
                model_source(),
                "Finished dev".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let msg2 = &engine.session.messages.last().unwrap().content;
        assert!(
            msg2.contains("`cargo` recovered after an earlier error"),
            "expected recovery nudge, got: {msg2}"
        );
        assert!(msg2.contains("collection: \"cargo\""));
        assert!(!engine.session.errored_knowledge_tools.contains("cargo"));

        // 4. Another success does NOT re-emit the nudge.
        engine
            .complete_tool_exec(
                model_source(),
                "Finished dev".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let msg3 = &engine.session.messages.last().unwrap().content;
        assert!(!msg3.contains("Working knowledge:"));

        // 5. Routine plumbing tools (`read_file`) never track or nudge by
        //    default, while unconfigured domain tools (`git`) DO nudge on
        //    recovery even before their collection has any entries.
        let read_source = || ToolExecSource::Model {
            tool_name: "read_file".into(),
            summary: "read_file missing.rs".into(),
            arguments: json!({"files": [{"file_path": "missing.rs"}]}),
        };
        engine
            .complete_tool_exec(
                read_source(),
                "Error: not found".into(),
                false,
                true,
                Some(true),
            )
            .await;
        assert!(!engine.session.errored_knowledge_tools.contains("read_file"));
        engine
            .complete_tool_exec(
                read_source(),
                "fn main() {}".into(),
                false,
                false,
                Some(false),
            )
            .await;
        assert!(
            !engine
                .session
                .messages
                .last()
                .unwrap()
                .content
                .contains("Working knowledge:")
        );

        let git_source = || ToolExecSource::Model {
            tool_name: "git".into(),
            summary: "git status".into(),
            arguments: json!({"action": "status"}),
        };
        engine
            .complete_tool_exec(git_source(), "Error: boom".into(), false, true, Some(true))
            .await;
        assert!(engine.session.errored_knowledge_tools.contains("git"));
        engine
            .complete_tool_exec(git_source(), "clean".into(), false, false, Some(false))
            .await;
        let git_msg = &engine.session.messages.last().unwrap().content;
        assert!(
            git_msg.contains("`git` recovered after an earlier error"),
            "expected cold-start recovery nudge for unconfigured domain tool `git`, got: {git_msg}"
        );
        assert!(git_msg.contains("collection: \"git\""));

        // 6. User-attached feedback suffix on a failing soft command still arms
        //    recovery via `on_tool_exec_finished` (does not misclassify as success).
        let fail_with_feedback = ToolExecutionOutput {
            truncated_output:
                "error[E0308]: bad\n[Exit code: 101]\n\n[User attached a message]: check line 10"
                    .into(),
            full_output:
                "error[E0308]: bad\n[Exit code: 101]\n\n[User attached a message]: check line 10"
                    .into(),
            raw_bytes: 79,
            truncated: false,
            is_error: false,
            surfaced_briefs: None,
        };
        engine
            .on_tool_exec_finished(model_source(), fail_with_feedback)
            .await;
        assert!(engine.session.errored_knowledge_tools.contains("cargo"));
        assert!(
            !engine
                .session
                .messages
                .last()
                .unwrap()
                .content
                .contains("Working knowledge:")
        );

        // 7. Discarding a truncated output (`knowledge_failed_outcome = None`)
        //    must NOT emit a spurious recovery nudge or clear the armed failure flag.
        engine
            .complete_tool_exec(
                model_source(),
                "[DISCARDED: Output exceeded limit]".into(),
                false,
                false,
                None,
            )
            .await;
        assert!(engine.session.errored_knowledge_tools.contains("cargo"));
        assert!(
            !engine
                .session
                .messages
                .last()
                .unwrap()
                .content
                .contains("Working knowledge:")
        );
    }

    #[tokio::test]
    async fn tool_brain_brief_on_use_load_dedup_arg_lookup_and_use_nudge() {
        use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();

        // Core tool (`edit_file`): brief_on_use + inline_pinned + nudge_on_use (default after=1).
        cfg.knowledge.tools.insert(
            "edit_file".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["edit_file".into()],
                nudge_on_use: true,
                ..config::ToolKnowledgeConfig::default()
            },
        );
        // Deferred tool (`image_gen`): brief_on_load + brief_on_use + inline_pinned
        // + lookup_on_use + nudge_on_use_after = 2.
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                lookup_on_use: true,
                nudge_on_use: true,
                nudge_on_use_after: 2,
                ..config::ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("edit_file".into()),
                title: Some("edit_file Playbook".into()),
                content: Some(
                    "Prefer minimal unique hunks and pass start_line on duplicates.".into(),
                ),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("image_gen Playbook".into()),
                content: Some(
                    "Keep prompts concise and avoid over-saturated bloom on krea2_turbo runs."
                        .into(),
                ),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Krea2 Turbo Defaults".into()),
                content: Some("krea2_turbo works best with cfg=1.0 and 6 steps.".into()),
                kind: Some(knowledge::KnowledgeKind::Lesson),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Upscale 4x Settings".into()),
                content: Some("upscale_4x needs denoise=0.25 to preserve skin texture.".into()),
                kind: Some(knowledge::KnowledgeKind::Lesson),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. Always-loaded core tool (`edit_file`) wakes up on first use with pinned content inlined
        //    AND fires `nudge_on_use` (after=1) once.
        let edit_src = || ToolExecSource::Model {
            tool_name: "edit_file".into(),
            summary: "edit_file src/lib.rs".into(),
            arguments: json!({"file_path": "src/lib.rs"}),
        };
        engine
            .complete_tool_exec(
                edit_src(),
                "Edited src/lib.rs".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let e1 = &engine.session.messages.last().unwrap().content;
        assert!(
            e1.contains("Working knowledge for `edit_file`"),
            "expected first-use brief for core tool, got:\n{e1}"
        );
        assert!(
            e1.contains("  Prefer minimal unique hunks"),
            "expected inline pinned playbook body, got:\n{e1}"
        );
        assert!(
            e1.contains("if using `edit_file` uncovered"),
            "expected first-use general learning nudge, got:\n{e1}"
        );

        // 2. Second `edit_file` call does NOT duplicate the brief or the use nudge.
        engine
            .complete_tool_exec(
                edit_src(),
                "Edited src/lib.rs".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let e2 = &engine.session.messages.last().unwrap().content;
        assert_eq!(e2, "Edited src/lib.rs");

        // 3. Deferred tool (`image_gen`) activated via `load_tools` marks `briefed_knowledge_tools`
        //    and records its inlined pinned source ID so call #1 does NOT duplicate the brief or
        //    re-inject the pinned playbook via `lookup_on_use`.
        let load_src = ToolExecSource::Model {
            tool_name: tools::LOAD_TOOLS_NAME.into(),
            summary: "load_tools image_gen".into(),
            arguments: json!({"names": ["image_gen"]}),
        };
        engine
            .complete_tool_exec(
                load_src,
                "Activated tool(s): image_gen".into(),
                false,
                false,
                Some(false),
            )
            .await;
        assert!(engine.session.briefed_knowledge_tools.contains("image_gen"));
        assert_eq!(engine.session.injected_knowledge_sources.len(), 2); // edit_file + image_gen playbooks

        // 4. First `image_gen` call (`krea2_turbo`): no duplicate brief, injects Krea2 Turbo Defaults
        //    (skipping already-inlined playbook!), and does NOT fire `nudge_on_use` yet (after=2).
        let krea_src = || ToolExecSource::Model {
            tool_name: "image_gen".into(),
            summary: "image_gen krea2_turbo".into(),
            arguments: json!({"action": "krea2_turbo", "prompt": "sunset skyline"}),
        };
        engine
            .complete_tool_exec(
                krea_src(),
                "Generated 1 image".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let ig1 = &engine.session.messages.last().unwrap().content;
        assert!(!ig1.contains("Working knowledge for `image_gen` (collection"));
        assert!(
            ig1.contains("[Working knowledge for `image_gen` (matched arguments)]"),
            "expected argument-matched hint, got:\n{ig1}"
        );
        assert!(ig1.contains("Krea2 Turbo Defaults"));
        assert!(
            !ig1.contains("image_gen Playbook"),
            "already-inlined pinned playbook must not be duplicated by lookup_on_use:\n{ig1}"
        );
        assert!(!ig1.contains("if using `image_gen` uncovered"));

        // 5. Failed call does NOT advance successful use count or emit `nudge_on_use`.
        engine
            .complete_tool_exec(krea_src(), "Error: timeout".into(), false, true, Some(true))
            .await;
        assert_eq!(
            engine.session.knowledge_tool_use_counts.get("image_gen"),
            Some(&1)
        );

        // 6. Second successful `image_gen` call (now recovering from step 5's error) with same args:
        //    does NOT re-inject Krea2 Turbo Defaults, emits recovery nudge, and does NOT stack
        //    `nudge_on_use` on top of recovery nudge.
        engine
            .complete_tool_exec(
                krea_src(),
                "Generated 1 image".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let ig2 = &engine.session.messages.last().unwrap().content;
        assert!(!ig2.contains("Krea2 Turbo Defaults"));
        assert!(ig2.contains("`image_gen` recovered after an earlier error"));
        assert!(!ig2.contains("if using `image_gen` uncovered"));
        assert!(engine.session.nudged_knowledge_tools.contains("image_gen"));

        // 7. Third call switching to `upscale_4x` injects the newly relevant source once,
        //    and still does not re-emit `nudge_on_use`.
        let upscale_src = ToolExecSource::Model {
            tool_name: "image_gen".into(),
            summary: "image_gen upscale_4x".into(),
            arguments: json!({"action": "upscale_4x"}),
        };
        engine
            .complete_tool_exec(
                upscale_src,
                "Upscaled image".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let ig3 = &engine.session.messages.last().unwrap().content;
        assert!(ig3.contains("Upscale 4x Settings"));
        assert!(!ig3.contains("if using `image_gen` uncovered"));

        // 8. Chat reset clears all per-session tool-brain tracking state.
        engine.handle_reset_chat().await;
        assert!(engine.session.briefed_knowledge_tools.is_empty());
        assert!(engine.session.injected_knowledge_sources.is_empty());
        assert!(engine.session.knowledge_tool_use_counts.is_empty());
        assert!(engine.session.nudged_knowledge_tools.is_empty());
    }

    #[tokio::test]
    async fn tool_playbooks_prompt_snapshot_delivers_before_use_and_deduplicates_recall() {
        use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "edit_file".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["edit_file".into()],
                lookup_on_use: true,
                ..config::ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                lookup_on_use: true,
                ..config::ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("edit_file".into()),
                title: Some("edit_file Core Playbook".into()),
                content: Some(
                    "## Hunk Rules\n\nUse unique context around replace_all_hunk_marker edits."
                        .into(),
                ),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("edit_file".into()),
                title: Some("Atomic Hunk Gotcha".into()),
                content: Some(
                    "When editing replace_all_hunk_marker targets, pass start_line on duplicates."
                        .into(),
                ),
                kind: Some(knowledge::KnowledgeKind::Lesson),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();

        // Snapshot knowledge collections & tool playbooks onto `cfg` (as Config::load does).
        cfg.reload_knowledge_collections();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. Before turn 1, core tool playbook is rendered in `<tool_playbooks>` in the system prompt.
        let sys_prompt = crate::skills::compose_system_prompt_for_turn(
            "Base prompt",
            None,
            None,
            None,
            &std::collections::BTreeMap::new(),
            &engine.config,
            true,
            &engine.session.tools,
            &[],
        );
        assert!(
            sys_prompt.contains("<tool_playbooks>"),
            "expected <tool_playbooks> block in system prompt:\n{sys_prompt}"
        );
        assert!(sys_prompt.contains("edit_file Core Playbook"));
        assert!(sys_prompt.contains("  ## Hunk Rules"));

        // 2. First `edit_file` call does NOT duplicate the playbook via `brief_on_use`
        //    and skips the already-inlined playbook in `lookup_on_use`, while still
        //    surfacing the matching non-pinned lesson.
        let edit_src = ToolExecSource::Model {
            tool_name: "edit_file".into(),
            summary: "edit_file src/lib.rs".into(),
            arguments: json!({"file_path": "src/lib.rs", "search_string": "replace_all_hunk_marker"}),
        };
        engine
            .complete_tool_exec(
                edit_src,
                "Edited src/lib.rs".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let out = &engine.session.messages.last().unwrap().content;
        assert!(
            !out.contains("Working knowledge for `edit_file` (collection"),
            "playbook already in <tool_playbooks> must not be duplicated by brief_on_use:\n{out}"
        );
        assert!(
            out.contains("Atomic Hunk Gotcha"),
            "matching non-pinned lesson should still surface via lookup_on_use:\n{out}"
        );
        assert!(
            !out.contains("edit_file Core Playbook"),
            "playbook already in <tool_playbooks> must not be duplicated by lookup_on_use:\n{out}"
        );

        // 3. A truncated `load_tools` response must NOT mark newly loaded tools as briefed.
        let trunc_load = ToolExecSource::Model {
            tool_name: tools::LOAD_TOOLS_NAME.into(),
            summary: "load_tools image_gen".into(),
            arguments: json!({"names": ["image_gen"]}),
        };
        engine
            .complete_tool_exec(
                trunc_load,
                "Activated tool schema(s) for next turn: image_gen. [TRUNCATED]".into(),
                true,
                false,
                Some(false),
            )
            .await;
        assert!(
            !engine.session.briefed_knowledge_tools.contains("image_gen"),
            "truncated load_tools output must not suppress subsequent brief_on_use"
        );
    }

    #[tokio::test]
    async fn record_load_tools_briefed_accounts_for_shared_budget_across_mixed_lookup_tools() {
        use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        // Tight pinned budget (2048 bytes): `cargo` (`lookup_on_use = false`) spends
        // ~1700 bytes, leaving < 400 bytes for `image_gen` (`lookup_on_use = true`),
        // so `image_gen`'s 1200-byte playbook degrades to an outline and MUST NOT be
        // added to `injected_knowledge_sources`.
        cfg.knowledge.max_pinned_brief_bytes = 2048;
        cfg.knowledge.tools.insert(
            "cargo".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["cargo".into()],
                lookup_on_use: false,
                ..config::ToolKnowledgeConfig::default()
            },
        );
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                lookup_on_use: true,
                ..config::ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 16_384,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        let cargo_body = format!("## Cargo\n\n{}", "Cargo rule text. ".repeat(100));
        let image_body = format!(
            "## Prompting\n\n{}",
            "Use flux_shared_budget_marker carefully. ".repeat(30)
        );
        assert!(cargo_body.len() > 1500 && cargo_body.len() < 1900);
        assert!(image_body.len() > 1000 && image_body.len() < 1500);

        <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("cargo".into()),
                title: Some("Cargo Large Playbook".into()),
                content: Some(cargo_body),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let ig_add = <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Image Outlined Playbook".into()),
                content: Some(image_body),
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

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        let load_src = ToolExecSource::Model {
            tool_name: tools::LOAD_TOOLS_NAME.into(),
            summary: "load_tools cargo image_gen".into(),
            arguments: json!({"names": ["cargo", "image_gen"]}),
        };
        engine
            .complete_tool_exec(
                load_src,
                "Activated tool schema(s) for next turn: cargo, image_gen.".into(),
                false,
                false,
                Some(false),
            )
            .await;

        assert!(engine.session.briefed_knowledge_tools.contains("cargo"));
        assert!(engine.session.briefed_knowledge_tools.contains("image_gen"));
        assert!(
            !engine.session.injected_knowledge_sources.contains(&ig_id),
            "outlined image_gen playbook (budget spent by earlier cargo tool) must NOT be excluded from lookup_on_use"
        );
    }

    #[tokio::test]
    async fn load_tools_and_full_get_record_injected_sources_for_session_dedup() {
        use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        // `lookup_on_use = false` on `cargo` — `load_tools` must STILL record its
        // full-inlined pinned source ID so subsequent `knowledge:query` calls dedup it.
        cfg.knowledge.tools.insert(
            "cargo".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["cargo".into()],
                lookup_on_use: false,
                ..config::ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 16_384,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };
        let add_cargo = <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("cargo".into()),
                title: Some("Cargo Playbook".into()),
                content: Some("Run fmt, clippy, test, build.".into()),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let cargo_id = add_cargo
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        let add_doc = <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("cargo".into()),
                title: Some("Extra Doc".into()),
                content: Some("# Intro\nHello.\n\n## Details\nMore details.".into()),
                pinned: Some(false),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let doc_id = add_doc
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. `load_tools(["cargo"])` records `cargo_id` even though `lookup_on_use = false`.
        engine
            .complete_tool_exec(
                ToolExecSource::Model {
                    tool_name: tools::LOAD_TOOLS_NAME.into(),
                    summary: "load_tools cargo".into(),
                    arguments: json!({"names": ["cargo"]}),
                },
                "Activated tool schema(s) for next turn: cargo.".into(),
                false,
                false,
                Some(false),
            )
            .await;
        assert!(
            engine
                .session
                .injected_knowledge_sources
                .contains(&cargo_id),
            "load_tools should record inlined pinned source IDs even when lookup_on_use is false"
        );

        // 2. Section-filtered `knowledge(get, ...)` does NOT mark the entire source as injected.
        let section_get_out = format!(
            "[cargo | global] \"Extra Doc\" (id: {doc_id} | locator: note:extra-doc | section: \"Details\")\n\n## Details\nMore details."
        );
        engine
            .complete_tool_exec(
                ToolExecSource::Model {
                    tool_name: "knowledge".into(),
                    summary: "knowledge get".into(),
                    arguments: json!({"action": "get", "id": doc_id, "section": "Details"}),
                },
                section_get_out,
                false,
                false,
                Some(false),
            )
            .await;
        assert!(
            !engine.session.injected_knowledge_sources.contains(&doc_id),
            "section-only get must not exclude the entire source"
        );

        // 3. Full `knowledge(get, ...)` DOES record `doc_id` in `injected_knowledge_sources`.
        let full_get_out = format!(
            "[cargo | global] \"Extra Doc\" (id: {doc_id} | locator: note:extra-doc)\n\n# Intro\nHello.\n\n## Details\nMore details."
        );
        engine
            .complete_tool_exec(
                ToolExecSource::Model {
                    tool_name: "knowledge".into(),
                    summary: "knowledge get".into(),
                    arguments: json!({"action": "get", "id": doc_id}),
                },
                full_get_out,
                false,
                false,
                Some(false),
            )
            .await;
        assert!(
            engine.session.injected_knowledge_sources.contains(&doc_id),
            "full verbatim knowledge:get should record its source ID for session dedup"
        );
    }

    #[tokio::test]
    async fn query_chunks_dedup_lookup_on_use_without_excluding_full_source() {
        use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.tool_knowledge = true;
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                brief_on_load: false,
                brief_on_use: false,
                lookup_on_use: true,
                nudge_on_recovery: false,
                nudge_on_use: false,
                ..config::ToolKnowledgeConfig::default()
            },
        );
        let kb_ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 16_384,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config: cfg.clone(),
            attachments: None,
            bg_tasks: None,
        };

        let add_out = <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("image_gen".into()),
                title: Some("Character LoRA: Roslen".into()),
                content: Some(
                    "## MOSS-Image example\n\nroslen moss_image portrait wearing leatherjacket.\n\n## Krea2 example\n\nroslen krea2 portrait wearing denimjacket."
                        .into(),
                ),
                kind: Some(knowledge::KnowledgeKind::Lesson),
                pinned: Some(false),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let roslen_id = add_out
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. Simulate a `knowledge(query)` that returned only the MOSS-Image example chunk.
        let query_out = format!(
            "Found 1 matching knowledge chunk(s):\n\n1. [image_gen | Character LoRA: Roslen > MOSS-Image example] (id: {roslen_id} | bm25: -6.18 | note:character-lora-roslen | lesson)\nroslen moss_image portrait wearing leatherjacket."
        );
        engine
            .complete_tool_exec(
                ToolExecSource::Model {
                    tool_name: "knowledge".into(),
                    summary: "knowledge query".into(),
                    arguments: json!({"action": "query", "collection": "image_gen", "query": "roslen moss_image"}),
                },
                query_out,
                false,
                false,
                Some(false),
            )
            .await;

        assert!(
            !engine
                .session
                .injected_knowledge_sources
                .contains(&roslen_id),
            "partial knowledge:query must NOT mark the entire source as inlined"
        );
        assert!(engine.session.surfaced_knowledge_chunks.contains(&(
            roslen_id.clone(),
            "[image_gen | Character LoRA: Roslen > MOSS-Image example]".to_string()
        )));

        // 2. Subsequent `image_gen` matching the already-queried chunk produces NO duplicate hint.
        engine
            .complete_tool_exec(
                ToolExecSource::Model {
                    tool_name: "image_gen".into(),
                    summary: "image_gen moss".into(),
                    arguments: json!({"action": "txt2img", "preset": "moss_image", "prompt": "leatherjacket portrait"}),
                },
                "Queued generation.".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let ig_dup = &engine.session.messages.last().unwrap().content;
        assert!(
            !ig_dup.contains("MOSS-Image example"),
            "already-queried chunk must NOT be duplicated by lookup_on_use:\n{ig_dup}"
        );

        // 3. Subsequent `image_gen` matching the UNSEEN sibling chunk from the same source
        //    CAN still surface that chunk.
        engine
            .complete_tool_exec(
                ToolExecSource::Model {
                    tool_name: "image_gen".into(),
                    summary: "image_gen krea".into(),
                    arguments: json!({"action": "txt2img", "preset": "krea2", "prompt": "denimjacket portrait"}),
                },
                "Queued generation.".into(),
                false,
                false,
                Some(false),
            )
            .await;
        let ig_new = &engine.session.messages.last().unwrap().content;
        assert!(
            ig_new.contains("Krea2 example"),
            "unseen sibling chunk from same source should still surface:\n{ig_new}"
        );
    }

    #[tokio::test]
    async fn archon_knowledge_prompt_renders_dedups_query_and_avoids_duplicate_tool_playbook() {
        use crate::tools::{AsyncTool, SessionToolState, ToolContext, knowledge};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = crate::config::Config {
            workspace: Some(tmp.path().to_string_lossy().into_owned()),
            ..crate::config::Config::default()
        };
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        // Bind `archon` collection to core tool `edit_file` as well to verify cross-block dedup.
        cfg.knowledge.tools.insert(
            "edit_file".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["archon".into(), "edit_file".into()],
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );

        let kb_ctx = ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            config: cfg.clone(),
            session_id: Some("archon-kb-test".into()),
            session_tools: SessionToolState::default(),
            active_skill: None,
            attachments: None,
            bg_tasks: None,
        };
        let add_out = <knowledge::Tool as AsyncTool>::execute(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Add,
                collection: Some("archon".into()),
                title: Some("Archon Core Discipline".into()),
                content: Some("ARCHON_UNIQUE_BODY_MARKER: always verify diffs.".into()),
                kind: Some(knowledge::KnowledgeKind::Note),
                pinned: Some(true),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();
        let archon_id = add_out
            .split("note '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap()
            .to_string();

        cfg.reload_knowledge_collections();
        let (tx, _rx) = unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);

        // 1. System prompt renders `<archon_knowledge>` and omits the same source from `<tool_playbooks>`.
        let sys_prompt = crate::skills::compose_system_prompt_for_turn(
            "Base",
            None,
            None,
            None,
            &std::collections::BTreeMap::new(),
            &engine.config,
            true,
            &engine.session.tools,
            &[],
        );
        assert!(
            sys_prompt.contains("<archon_knowledge>"),
            "expected <archon_knowledge> block:\n{sys_prompt}"
        );
        assert_eq!(
            sys_prompt.matches("ARCHON_UNIQUE_BODY_MARKER").count(),
            1,
            "shared pinned playbook must only be rendered once across <archon_knowledge> and <tool_playbooks>:\n{sys_prompt}"
        );

        // 2. `ensure_prompt_playbooks_recorded` records the inlined `archon` source ID
        //    so `knowledge:query` deduplicates it automatically.
        engine.ensure_prompt_playbooks_recorded();
        assert!(
            engine
                .session
                .injected_knowledge_sources
                .contains(&archon_id)
        );
        let query_out = knowledge::execute_with_injected_sources(
            knowledge::KnowledgeArgs {
                action: knowledge::KnowledgeAction::Query,
                collection: Some("archon".into()),
                query: Some("ARCHON_UNIQUE_BODY_MARKER".into()),
                ..Default::default()
            },
            &kb_ctx,
            Some(&engine.session.injected_knowledge_sources),
        )
        .await
        .unwrap();
        assert!(
            query_out.contains("already inlined earlier in this session"),
            "expected dedup pointer for inlined archon playbook:\n{query_out}"
        );
    }
}
