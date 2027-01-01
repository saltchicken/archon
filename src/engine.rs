pub mod background;
mod compaction;
pub mod context_tokens;
mod handlers;
mod pinned_pages;
pub mod protocol;
mod runner;
mod session_ops;
mod turns;
mod workflow;
mod workspace;

pub use background::{
    BackgroundProgress, BackgroundTaskEvent, BackgroundTaskSnapshot, BackgroundTaskSpawner,
    BackgroundTaskSpec, cancel_hook,
};
pub use protocol::{
    EngineCommand, EngineEvent, PlanSource, PlanTaskItem, PlanUpdateKind, SaveMediaTarget,
    SessionKnowledgeAction, SessionToolsAction, SkillState, ToolExecSource, TruncatedToolAction,
    TurnConfig,
};

use crate::attachments::ImageStaging;
use crate::config::Config;
use crate::processes::ProcessRegistry;
use crate::provider::Provider;
use crate::session::{ChatMessage, PinnedPage, SessionManager};
use crate::skills;
use crate::tools::{SessionToolState, ToolCall};
use compaction::PendingAutoCompact;
use context_tokens::TokenCalibration;
use reqwest::Client;
use runner::PendingTruncatedTool;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};
use tokio::{
    sync::mpsc::{UnboundedReceiver, UnboundedSender},
    task::JoinHandle,
};
use tracing::info;
use turns::QueuedInterjection;

/// Runs a blocking closure on the thread pool and flattens its `anyhow::Result`
/// out of the `spawn_blocking` join result, so callers get a single
/// `anyhow::Result<R>` instead of unwrapping a nested `Result<Result<_, _>>`.
/// If the closure panics, the `JoinError` is converted into an `anyhow::Error`.
pub(super) async fn spawn_and_flatten<R, F>(f: F) -> anyhow::Result<R>
where
    R: Send + 'static,
    F: FnOnce() -> anyhow::Result<R> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(anyhow::Error::from)
        .and_then(|r| r)
}

/// Persistent session state that survives across turns and is serialized to disk.
/// Contrast with `InFlightState`, which holds transient per-turn state reset on
/// turn completion or cancellation.
struct ActiveSessionState {
    id: String,
    is_fork: bool,
    is_pinned: bool,
    custom_title: Option<String>,
    messages: Vec<ChatMessage>,
    pinned_pages: Vec<PinnedPage>,
    auto_approve: HashSet<String>,
    executed_skill_hooks: HashSet<String>,
    /// Tools with `knowledge.tools.<name>.nudge_on_recovery` enabled that have
    /// failed earlier in this session and have not yet recovered. Cleared on
    /// recovery, session load/fork, or chat reset.
    errored_knowledge_tools: HashSet<String>,
    /// Tools whose working-knowledge brief has already been surfaced in this
    /// session (via `load_tools` or first use), preventing duplicate briefs.
    briefed_knowledge_tools: HashSet<String>,
    /// Knowledge `source_id`s already inlined in a brief or injected via
    /// `lookup_on_use` in this session, preventing duplicate injections.
    injected_knowledge_sources: HashSet<String>,
    /// Individual `(source_id, hit_header)` chunks already surfaced verbatim
    /// by `knowledge(action: "query")` in this session, preventing
    /// `lookup_on_use` from re-injecting the same snippet without marking
    /// multi-chunk sources as fully inlined in `injected_knowledge_sources`.
    surfaced_knowledge_chunks: HashSet<(String, String)>,
    /// Count of completed successful uses per opted-in tool in this session
    /// (used to trigger `nudge_on_use` at `nudge_on_use_after`).
    knowledge_tool_use_counts: HashMap<String, u32>,
    /// Tools that have already emitted a `nudge_on_use` (or recovery nudge)
    /// reminder in this session so general learning nudges never repeat.
    nudged_knowledge_tools: HashSet<String>,
    auto_plan_turns: usize,
    turns_since_auto_compact: u32,
    /// Cumulative input (prompt) tokens consumed across all model calls this
    /// session — main turns, compaction, and plan auto-loop. Reset on load/fork.
    total_input_tokens: u64,
    /// Cumulative output (eval/completion) tokens consumed this session.
    total_output_tokens: u64,
    tools: SessionToolState,
    /// Active workflow run (transient; cleared on completion, failure, or reset).
    workflow: WorkflowState,
}

/// Transient state for an in-progress declarative workflow run.
#[derive(Debug, Clone, Default)]
pub struct WorkflowState {
    /// Name of the active workflow (`None` when no workflow is running).
    pub name: Option<String>,
    /// Index into the workflow's `steps` of the step that just started.
    pub step_index: usize,
    /// Number of loop cycles taken so far (gate-fail → loop-back).
    pub iteration: usize,
    /// The workflow's invocation argument, passed to steps via `{{task}}`.
    pub task: String,
    /// Model active before the workflow started (restored on workflow exit).
    pub original_model: Option<String>,
    /// Start index into `session.messages` when the active step uses
    /// `context = "isolated"`. `None` means full shared history.
    pub context_start_idx: Option<usize>,
}

impl WorkflowState {
    pub fn is_active(&self) -> bool {
        self.name.is_some()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

impl ActiveSessionState {
    fn new() -> Self {
        Self {
            id: SessionManager::new_id(),
            is_fork: false,
            is_pinned: false,
            custom_title: None,
            messages: Vec::new(),
            pinned_pages: Vec::new(),
            auto_approve: HashSet::new(),
            executed_skill_hooks: HashSet::new(),
            errored_knowledge_tools: HashSet::new(),
            briefed_knowledge_tools: HashSet::new(),
            injected_knowledge_sources: HashSet::new(),
            surfaced_knowledge_chunks: HashSet::new(),
            knowledge_tool_use_counts: HashMap::new(),
            nudged_knowledge_tools: HashSet::new(),
            auto_plan_turns: 0,
            turns_since_auto_compact: u32::MAX,
            total_input_tokens: 0,
            total_output_tokens: 0,
            tools: SessionToolState::default(),
            workflow: WorkflowState::default(),
        }
    }

    /// Clears all per-session working-knowledge tracking sets and counters.
    pub(super) fn clear_tool_knowledge_state(&mut self) {
        self.errored_knowledge_tools.clear();
        self.briefed_knowledge_tools.clear();
        self.injected_knowledge_sources.clear();
        self.surfaced_knowledge_chunks.clear();
        self.knowledge_tool_use_counts.clear();
        self.nudged_knowledge_tools.clear();
    }

    /// Clears per-session working-knowledge tracking for a single tool.
    pub(super) fn clear_tool_knowledge_state_for(&mut self, tool_name: &str) {
        self.errored_knowledge_tools.remove(tool_name);
        self.briefed_knowledge_tools.remove(tool_name);
        self.knowledge_tool_use_counts.remove(tool_name);
        self.nudged_knowledge_tools.remove(tool_name);
    }

    /// Resets per-session transient bookkeeping (auto-approve rules, executed
    /// hooks, the plan-loop counter, and the auto-compact cooldown) to defaults.
    /// Used when loading or forking a session; `tools` overrides are handled
    /// separately since forks intentionally preserve them.
    fn reset_transient_state(&mut self) {
        self.auto_approve.clear();
        self.executed_skill_hooks.clear();
        self.clear_tool_knowledge_state();
        self.auto_plan_turns = 0;
        self.turns_since_auto_compact = u32::MAX;
        self.total_input_tokens = 0;
        self.total_output_tokens = 0;
        self.workflow.clear();
    }
}

/// The currently active background task (model stream or compaction).
#[derive(Default)]
struct TaskSlot {
    active_task: Option<JoinHandle<()>>,
    internal_rx: Option<UnboundedReceiver<EngineEvent>>,
}

impl TaskSlot {
    fn finish(&mut self) -> bool {
        self.internal_rx = None;
        self.active_task
            .take()
            .inspect(tokio::task::JoinHandle::abort)
            .is_some()
    }

    fn is_active(&self) -> bool {
        self.active_task.is_some()
    }
}

/// Pending tool-call pipeline state (truncated tools, queued calls, deferred stream-done).
#[derive(Default)]
struct ToolPipeline {
    pending_truncated: Option<PendingTruncatedTool>,
    pending_tools: VecDeque<ToolCall>,
    pending_stream_done: Option<EngineEvent>,
}

/// Compaction-related in-flight state.
#[derive(Default)]
struct CompactState {
    pending_auto_compact: Option<PendingAutoCompact>,
    /// Messages preserved verbatim during manual `/compact` (set by
    /// `handle_compact_chat`, consumed by `on_chat_compacted`).
    manual_preserved_data: Option<Vec<ChatMessage>>,
}

/// Accumulated streaming text buffers.
#[derive(Default)]
struct StreamBuffers {
    stream_buffer: String,
    thought_stream_buffer: String,
}

/// Per-turn flags and calibration state.
#[derive(Default)]
struct TurnFlags {
    last_preflight_raw_tokens: Option<u64>,
    user_declined_tool_in_turn: bool,
    loop_guard: crate::tools::loop_guard::LoopGuard,
    /// Model to restore after a standalone leaf-skill turn with a `model`
    /// override completes or is cancelled.
    restore_model_after_turn: Option<String>,
}

/// Transient in-flight state for the currently active (or most recently
/// completed) turn. All fields are reset by `abort_all()` when a turn is
/// cancelled or completes. Contrast with `ActiveSessionState`, which persists
/// across turns and is saved to disk.
#[derive(Default)]
struct InFlightState {
    task: TaskSlot,
    tools: ToolPipeline,
    compact: CompactState,
    buffers: StreamBuffers,
    flags: TurnFlags,
    queued_interjections: Vec<QueuedInterjection>,
}

impl InFlightState {
    fn abort_all(&mut self) {
        self.task.finish();
        self.tools.pending_truncated = None;
        self.tools.pending_stream_done = None;
        self.compact.pending_auto_compact = None;
        self.compact.manual_preserved_data = None;
        self.queued_interjections.clear();
        self.tools.pending_tools.clear();
        self.buffers.stream_buffer.clear();
        self.buffers.thought_stream_buffer.clear();
        self.flags.last_preflight_raw_tokens = None;
        self.flags.user_declined_tool_in_turn = false;
        self.flags.loop_guard.reset();
        self.flags.restore_model_after_turn = None;
    }
}

pub struct CoreEngine {
    model: String,
    provider: Provider,
    config: Config,
    /// Snapshot of `config.knowledge` as loaded from disk,
    /// used by `/knowledge reset` to revert runtime overrides cleanly.
    default_knowledge: crate::config::KnowledgeSettings,
    client: Client,
    attachments: Arc<ImageStaging>,
    last_emitted_attachments_rev: u64,
    last_emitted_videos_rev: u64,
    last_emitted_audios_rev: u64,
    last_emitted_files_rev: u64,
    sessions: Arc<SessionManager>,
    session: ActiveSessionState,
    turn: TurnConfig,
    active_max_tool_output_size: usize,
    token_calibration: TokenCalibration,
    save_session: bool,
    allow_background_tasks: bool,
    inflight: InFlightState,
    bg_spawner: BackgroundTaskSpawner,
    bg_rx: UnboundedReceiver<BackgroundTaskEvent>,
    pending_bg_completions: Vec<background::CompletedBgTask>,
    save_task: Option<JoinHandle<()>>,
    tx: UnboundedSender<EngineEvent>,
}

impl CoreEngine {
    pub fn new(
        model: String,
        mut config: Config,
        tx: UnboundedSender<EngineEvent>,
    ) -> anyhow::Result<Self> {
        let provider = config.provider_for(&model);
        let session = ActiveSessionState::new();
        let attachments = Arc::new(ImageStaging::new()?);
        attachments.set_session_id(Some(session.id.clone()));
        let sessions = Arc::new(SessionManager::new(&config.app.history_dir)?);
        let client = provider.build_client(&config)?;
        let num_ctx = config.context_for_model(&model);
        let active_max_tool_output_size = config.max_tool_output_for_model(&model);
        config.active_tool_playbook_budget =
            Some(crate::tools::knowledge::effective_pinned_brief_budget(
                config.knowledge.max_pinned_brief_bytes,
                Some(active_max_tool_output_size),
            ));
        let default_knowledge = config.knowledge.clone();
        let (bg_spawner, bg_rx) = BackgroundTaskSpawner::new();

        Ok(Self {
            model,
            provider,
            config,
            default_knowledge,
            client,
            attachments,
            last_emitted_attachments_rev: 0,
            last_emitted_videos_rev: 0,
            last_emitted_audios_rev: 0,
            last_emitted_files_rev: 0,
            sessions,
            session,
            turn: TurnConfig {
                system_prompt: String::new(),
                num_ctx,
                enable_tools: true,
                skill: SkillState::default(),
            },
            active_max_tool_output_size,
            token_calibration: TokenCalibration::new(),
            save_session: true,
            allow_background_tasks: true,
            inflight: InFlightState::default(),
            bg_spawner,
            bg_rx,
            pending_bg_completions: Vec::new(),
            save_task: None,
            tx,
        })
    }

    pub fn set_save_session(&mut self, save: bool) {
        self.save_session = save;
    }

    /// Enable or disable asynchronous background tool execution (disabled in
    /// headless CLI mode so one-shot invocations wait for completion instead of
    /// exiting before background tasks finish).
    pub fn set_allow_background_tasks(&mut self, allow: bool) {
        self.allow_background_tasks = allow;
    }

    pub(super) fn background_spawner(&self) -> Option<BackgroundTaskSpawner> {
        self.allow_background_tasks.then(|| self.bg_spawner.clone())
    }

    fn finish_active_task(&mut self) -> bool {
        self.inflight.task.finish()
    }

    fn is_turn_active(&self) -> bool {
        self.inflight.task.is_active()
    }

    /// True when the engine is mid-turn or has pending tool approvals / queued
    /// messages — a state-changing command (switch model/workspace, compact)
    /// must be rejected until this settles.
    fn is_busy(&self) -> bool {
        self.is_turn_active()
            || self.inflight.tools.pending_truncated.is_some()
            || !self.inflight.tools.pending_tools.is_empty()
            || !self.inflight.queued_interjections.is_empty()
    }

    fn spawn_with_tx<F, Fut>(&mut self, f: F)
    where
        F: FnOnce(UnboundedSender<EngineEvent>) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        self.inflight.task.internal_rx = Some(rx);
        let progress_tx = tx.clone();
        let active_model = self.model.clone();
        self.inflight.task.active_task = Some(tokio::spawn(async move {
            crate::tools::executor::progress::TOOL_PROGRESS_TX
                .scope(
                    progress_tx,
                    crate::tools::executor::progress::TOOL_ACTIVE_MODEL.scope(active_model, f(tx)),
                )
                .await;
        }));
    }

    fn abort_active_state(&mut self) {
        self.inflight.abort_all();
    }

    async fn emit_error(&mut self, err: impl Into<String>) {
        let err = err.into();
        self.session
            .messages
            .push(ChatMessage::new("error", err.clone()));
        self.save_session_bg(Vec::new()).await;
        let _ = self.tx.send(EngineEvent::Error(err));
    }

    fn refresh_skills(&mut self) {
        self.config.skills = skills::discover_skills_with_groups(
            &self.config.app.skills_dir,
            &self.config.tool_groups,
        );
        let _ = self
            .tx
            .send(EngineEvent::SkillsUpdated(self.config.skills.clone()));
    }

    fn emit_model_config(&self) {
        let _ = self.tx.send(EngineEvent::ModelConfigUpdated {
            model: self.model.clone(),
            num_ctx: self.turn.num_ctx,
            max_tool_output_size: self.active_max_tool_output_size,
        });
    }

    fn update_turn_preserving_skill(&mut self, new_turn: TurnConfig) {
        let old_skill = std::mem::take(&mut self.turn.skill);
        let override_active = self.session.workflow.is_active()
            || self.inflight.flags.restore_model_after_turn.is_some();
        let active_num_ctx = self.turn.num_ctx;
        self.turn = new_turn;
        if override_active {
            self.turn.num_ctx = active_num_ctx;
        }
        if let Some(ref name) = old_skill.name {
            let tools_ok = self.turn.enable_tools
                || (!self.inflight.tools.pending_tools.is_empty() || self.is_turn_active());
            if skills::check_skill_activation(name, tools_ok, &self.config).is_ok() {
                self.turn.enable_tools = tools_ok;
                self.turn.skill = old_skill;
            }
        }
    }

    pub(super) fn sync_active_tool_playbook_budget(&mut self) {
        self.config.active_tool_playbook_budget =
            Some(crate::tools::knowledge::effective_pinned_brief_budget(
                self.config.knowledge.max_pinned_brief_bytes,
                Some(self.active_max_tool_output_size),
            ));
    }

    fn reset_skill_and_sync_model_limits(&mut self) {
        self.turn.skill.clear();
        self.turn.num_ctx = self.config.context_for_model(&self.model);
        self.active_max_tool_output_size = self.config.max_tool_output_for_model(&self.model);
        self.sync_active_tool_playbook_budget();
        self.emit_model_config();
    }

    fn active_turn_skill(&self) -> Option<&str> {
        self.turn.skill.name.as_deref()
    }

    /// Returns the slice of `session.messages` visible to the current turn.
    /// During an isolated workflow step, only messages at or after
    /// `context_start_idx` are exposed; otherwise the full session history is used.
    pub(super) fn active_context_messages(&self) -> &[ChatMessage] {
        match self.session.workflow.context_start_idx {
            Some(start) => {
                let idx = start.min(self.session.messages.len());
                &self.session.messages[idx..]
            }
            None => &self.session.messages,
        }
    }

    fn estimate_context_tokens_for(&self, turn: &TurnConfig) -> (u64, u64) {
        let image_dims_by_id = self.attachments.dims_by_id();
        let image_dims_by_name = self.attachments.dims_by_name();
        let pinned_image_ids = self.attachments.pinned_image_ids();
        let breakdown = context_tokens::estimate_turn_tokens_with_registry(
            &self.config,
            self.active_context_messages(),
            turn,
            Some(self.session.id.as_str()),
            &self.session.tools,
            &self.session.pinned_pages,
            Some(&image_dims_by_id),
            Some(&image_dims_by_name),
            Some(&pinned_image_ids),
        );
        let raw = breakdown.total();
        let calibrated = self.token_calibration.apply(raw);
        (raw, calibrated)
    }

    fn emit_estimated_token_usage_for(&self, turn: &TurnConfig) -> (u64, u64) {
        let (raw, calibrated) = self.estimate_context_tokens_for(turn);
        let _ = self.tx.send(EngineEvent::TokenUsageUpdated {
            tokens: calibrated,
            is_estimate: true,
            session_input_tokens: self.session.total_input_tokens,
            session_output_tokens: self.session.total_output_tokens,
        });
        (raw, calibrated)
    }

    fn emit_estimated_token_usage(&self) -> u64 {
        self.emit_estimated_token_usage_for(&self.turn).1
    }

    fn emit_exact_token_usage(&self, tokens: u64) {
        let _ = self.tx.send(EngineEvent::TokenUsageUpdated {
            tokens,
            is_estimate: false,
            session_input_tokens: self.session.total_input_tokens,
            session_output_tokens: self.session.total_output_tokens,
        });
    }

    /// Accumulates a completed model call's exact token counts into the session
    /// running totals, then emits the updated usage event. No-op when both are
    /// zero (nothing to count and no UI update needed).
    fn record_and_emit_turn_tokens(&mut self, prompt_tokens: u64, eval_tokens: u64) {
        if prompt_tokens == 0 && eval_tokens == 0 {
            return;
        }
        self.session.total_input_tokens = self
            .session
            .total_input_tokens
            .saturating_add(prompt_tokens);
        self.session.total_output_tokens =
            self.session.total_output_tokens.saturating_add(eval_tokens);
        self.emit_exact_token_usage(prompt_tokens.saturating_add(eval_tokens));
    }

    pub async fn run(mut self, mut cmd_rx: UnboundedReceiver<EngineCommand>) {
        self.emit_estimated_token_usage();
        self.emit_prompt_history().await;
        loop {
            tokio::select! {
                maybe_cmd = cmd_rx.recv() => match maybe_cmd {
                    Some(cmd) => self.handle_command(cmd).await,
                    None => break,
                },
                maybe_ev = async {
                    match self.inflight.task.internal_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => match maybe_ev {
                    Some(ev) => self.handle_internal_event(ev).await,
                    None => {
                        self.finish_active_task();
                    }
                },
                maybe_bg = self.bg_rx.recv() => {
                    if let Some(ev) = maybe_bg {
                        self.handle_background_event(ev).await;
                    }
                }
            }
            self.flush_pending_bg_completions().await;
        }

        self.finish_active_task();

        info!("Shutting down CoreEngine, terminating background jobs...");
        let aborted_bg = self.bg_spawner.abort_all();
        if aborted_bg > 0 {
            info!("Shutting down: aborted {aborted_bg} running background tool task(s)");
        }
        ProcessRegistry::global().shutdown().await;
        crate::tools::browser::BrowserRegistry::global()
            .shutdown()
            .await;

        info!("Shutting down CoreEngine, awaiting pending session save...");
        self.flush_save_task().await;
        info!("All background tasks completely flushed.");
    }

    async fn handle_command(&mut self, cmd: EngineCommand) {
        match &cmd {
            // Turn & stream lifecycle
            EngineCommand::SendPrompt { .. }
            | EngineCommand::CancelStream
            | EngineCommand::CompactChat { .. }
            | EngineCommand::SwitchModel { .. } => self.dispatch_turn(cmd).await,
            // Tool execution & approval
            EngineCommand::ResolveTool { .. }
            | EngineCommand::ResolveTruncatedTool { .. }
            | EngineCommand::RunShellCommand { .. }
            | EngineCommand::RunManualTool { .. }
            | EngineCommand::ManageSessionTools(_) => self.dispatch_tool(cmd).await,
            // Session management
            EngineCommand::RefreshSessions
            | EngineCommand::RecordPromptHistory(_)
            | EngineCommand::RefreshPromptHistory
            | EngineCommand::LoadSession(_)
            | EngineCommand::ForkSession(_)
            | EngineCommand::RenameSession(_)
            | EngineCommand::TogglePinSession(_)
            | EngineCommand::DeleteSession(_)
            | EngineCommand::ResetChat => self.dispatch_session(cmd).await,
            // Config & memory
            EngineCommand::SetMemory(_)
            | EngineCommand::TogglePreserveOnCompact(_)
            | EngineCommand::SetAutoApproveAll(_)
            | EngineCommand::ManageKnowledge(_) => self.dispatch_config(cmd).await,
            // UI / attachments / pinned pages
            EngineCommand::PasteClipboard
            | EngineCommand::ImportFile(_)
            | EngineCommand::ClearImages
            | EngineCommand::ToggleImageQueued(_)
            | EngineCommand::ToggleImagePinned(_)
            | EngineCommand::RemoveImage(_)
            | EngineCommand::ToggleVideoQueued(_)
            | EngineCommand::RemoveVideo(_)
            | EngineCommand::ToggleAudioQueued(_)
            | EngineCommand::RemoveAudio(_)
            | EngineCommand::SaveMedia { .. }
            | EngineCommand::ToggleFileInline(_)
            | EngineCommand::RemoveFile { .. }
            | EngineCommand::PinPage { .. }
            | EngineCommand::UnpinPage(_)
            | EngineCommand::ListPinnedPages
            | EngineCommand::ListBackgroundTasks
            | EngineCommand::CancelBackgroundTask(_) => self.dispatch_ui(cmd).await,
            // Working directory
            EngineCommand::ChangeDir(_) => self.dispatch_workspace(cmd).await,
            // Plan import
            EngineCommand::ImportPlan { .. } => self.dispatch_plan(cmd).await,
        }
    }

    async fn dispatch_turn(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::SendPrompt { prompt, turn } => {
                self.handle_send_prompt(prompt, turn).await;
            }
            EngineCommand::CancelStream => {
                self.handle_cancel_stream().await;
            }
            EngineCommand::CompactChat {
                skill,
                instructions,
            } => {
                self.handle_compact_chat(skill, instructions).await;
            }
            EngineCommand::SwitchModel {
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                self.handle_switch_model(model, num_ctx, max_tool_output_size)
                    .await;
            }
            _ => unreachable!("dispatch_turn called with non-turn command"),
        }
    }

    async fn dispatch_tool(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::ResolveTool {
                approved,
                always_approve,
                feedback,
                turn,
            } => {
                self.handle_resolve_tool(approved, always_approve, feedback, turn)
                    .await;
            }
            EngineCommand::ResolveTruncatedTool {
                action,
                guide_prompt,
                turn,
            } => {
                self.handle_resolve_truncated_tool(action, guide_prompt, turn)
                    .await;
            }
            EngineCommand::RunShellCommand {
                command,
                include_in_context,
            } => {
                self.handle_run_shell_command(&command, include_in_context);
            }
            EngineCommand::RunManualTool {
                raw_input,
                include_in_context,
            } => {
                self.handle_run_manual_tool(raw_input, include_in_context)
                    .await;
            }
            EngineCommand::ManageSessionTools(action) => {
                self.handle_manage_session_tools(action).await;
            }
            _ => unreachable!("dispatch_tool called with non-tool command"),
        }
    }

    async fn dispatch_session(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::RefreshSessions => {
                info!("Refreshing sessions list");
                self.emit_sessions(None).await;
            }
            EngineCommand::RecordPromptHistory(prompt) => {
                self.handle_record_prompt_history(prompt).await;
            }
            EngineCommand::RefreshPromptHistory => {
                self.emit_prompt_history().await;
            }
            EngineCommand::LoadSession(session_id) => {
                self.handle_load_session(session_id).await;
            }
            EngineCommand::ForkSession(msg_idx) => {
                self.handle_fork_session(msg_idx).await;
            }
            EngineCommand::RenameSession(new_title) => {
                self.handle_rename_session(new_title).await;
            }
            EngineCommand::TogglePinSession(maybe_id) => {
                self.handle_toggle_pin_session(maybe_id).await;
            }
            EngineCommand::DeleteSession(session_id) => {
                self.handle_delete_session(session_id).await;
            }
            EngineCommand::ResetChat => {
                self.handle_reset_chat().await;
            }
            _ => unreachable!("dispatch_session called with non-session command"),
        }
    }

    async fn dispatch_config(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::SetMemory(memory) => {
                self.handle_set_memory(memory).await;
            }
            EngineCommand::TogglePreserveOnCompact(msg_idx) => {
                self.handle_toggle_preserve_on_compact(msg_idx).await;
            }
            EngineCommand::SetAutoApproveAll(enabled) => {
                self.handle_set_auto_approve_all(enabled).await;
            }
            EngineCommand::ManageKnowledge(action) => {
                self.handle_manage_knowledge(action).await;
            }
            _ => unreachable!("dispatch_config called with non-config command"),
        }
    }

    async fn dispatch_ui(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::PasteClipboard => {
                info!("Pasting media from clipboard");
                self.handle_paste_clipboard().await;
            }
            EngineCommand::ImportFile(path) => {
                info!("Importing file: {}", path.display());
                self.handle_import_file(path).await;
            }
            EngineCommand::ClearImages => {
                info!("Clearing removable session images");
                self.handle_clear_images().await;
            }
            EngineCommand::ToggleImageQueued(id) => {
                info!("Toggling prompt queue for image i#{id}");
                self.handle_toggle_image_queued(id).await;
            }
            EngineCommand::ToggleImagePinned(id) => {
                info!("Toggling pin for image i#{id}");
                self.handle_toggle_image_pinned(id).await;
            }
            EngineCommand::RemoveImage(id) => {
                info!("Removing image i#{id}");
                self.handle_remove_image(id).await;
            }
            EngineCommand::ToggleVideoQueued(id) => {
                info!("Toggling prompt queue for video v#{id}");
                self.handle_toggle_video_queued(id).await;
            }
            EngineCommand::RemoveVideo(id) => {
                info!("Removing video v#{id}");
                self.handle_remove_video(id).await;
            }
            EngineCommand::ToggleAudioQueued(id) => {
                info!("Toggling prompt queue for audio a#{id}");
                self.handle_toggle_audio_queued(id).await;
            }
            EngineCommand::RemoveAudio(id) => {
                info!("Removing audio a#{id}");
                self.handle_remove_audio(id).await;
            }
            EngineCommand::SaveMedia {
                target,
                custom_name,
                from_modal,
            } => {
                self.handle_save_media(target, custom_name, from_modal);
            }
            EngineCommand::ToggleFileInline(id) => {
                info!("Toggling inline content pin for file f#{id}");
                self.handle_toggle_file_inline(id).await;
            }
            EngineCommand::RemoveFile { id, is_dir } => {
                info!(
                    "Removing attached {} #{id}",
                    if is_dir { "directory" } else { "file" }
                );
                self.handle_remove_file(id, is_dir).await;
            }
            EngineCommand::PinPage {
                url,
                tab_id,
                mode,
                selector,
            } => {
                self.handle_pin_page(url, tab_id, mode, selector).await;
            }
            EngineCommand::UnpinPage(target) => {
                self.handle_unpin_page(target).await;
            }
            EngineCommand::ListPinnedPages => {
                self.handle_list_pinned_pages().await;
            }
            EngineCommand::ListBackgroundTasks => {
                self.handle_list_background_tasks().await;
            }
            EngineCommand::CancelBackgroundTask(target) => {
                self.handle_cancel_background_task(target).await;
            }
            _ => unreachable!("dispatch_ui called with non-UI command"),
        }
    }

    async fn dispatch_workspace(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::ChangeDir(target) => {
                self.handle_change_dir(target).await;
            }
            _ => unreachable!("dispatch_workspace called with non-cwd command"),
        }
    }

    async fn dispatch_plan(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::ImportPlan { source, replace } => {
                self.handle_import_plan(source, replace).await;
            }
            _ => unreachable!("dispatch_plan called with non-plan command"),
        }
    }

    async fn handle_internal_event(&mut self, ev: EngineEvent) {
        match ev {
            EngineEvent::StreamStarted => {
                self.inflight.buffers.stream_buffer.clear();
                self.inflight.buffers.thought_stream_buffer.clear();
                let _ = self.tx.send(ev);
            }
            EngineEvent::StreamThoughtChunk(ref chunk) => {
                self.inflight.buffers.thought_stream_buffer.push_str(chunk);
                let _ = self.tx.send(ev);
            }
            EngineEvent::StreamChunk(ref chunk) => {
                self.inflight.buffers.stream_buffer.push_str(chunk);
                let _ = self.tx.send(ev);
            }
            EngineEvent::StreamDone {
                prompt_tokens,
                eval_tokens,
                ref tool_calls,
                ref thoughts,
            } => {
                let calls = tool_calls.clone();
                let th = thoughts.clone();
                self.on_stream_done(ev, prompt_tokens, eval_tokens, calls, th)
                    .await;
            }
            EngineEvent::StreamError(ref err) => {
                let err_msg = err.clone();
                self.on_stream_error(ev, err_msg).await;
            }
            EngineEvent::ToolExecFinished(source, res) => {
                self.on_tool_exec_finished(source, res).await;
            }
            EngineEvent::ToolCondensed(res) => {
                self.on_tool_condensed(res).await;
            }
            EngineEvent::ChatCompacted {
                res,
                prompt_tokens,
                eval_tokens,
            } => {
                self.on_chat_compacted(res, prompt_tokens, eval_tokens)
                    .await;
            }
            EngineEvent::HookCompleted {
                tool_name,
                summary,
                output,
                truncated,
                after_turn,
            } => {
                self.on_hook_completed(tool_name, summary, output, truncated, after_turn)
                    .await;
            }
            EngineEvent::HooksFinished { after_turn } => {
                self.on_hooks_finished(after_turn).await;
            }
            other => {
                let _ = self.tx.send(other);
            }
        }
    }
}
