//! Engine-managed asynchronous background tasks launched by tools.
//!
//! Unlike [`crate::processes::ProcessRegistry`] (which owns OS child processes
//! with stdout/stderr pipes and process groups), this module manages pure async
//! Tokio tasks such as long-running HTTP polls (e.g. ComfyUI `image_gen txt2img`).
//!
//! A tool receives an optional [`BackgroundTaskSpawner`] via `ToolContext`:
//! - In interactive TUI sessions, the spawner is present so tools can
//!   submit work synchronously (surfacing immediate validation / connectivity
//!   errors) and hand off polling + download to a background Tokio task.
//! - In headless CLI, subagents, hooks, and tests, the spawner is `None` so
//!   tools cleanly fall back to synchronous execution.
//!
//! Completed results are delivered over `CoreEngine`'s event loop and buffered
//! while the engine is busy (streaming, running a tool, awaiting approval, or
//! processing queued interjections) so they never corrupt unresolved tool-call
//! pairing or wipe an in-progress UI stream.

use super::{CoreEngine, EngineEvent};
use crate::session::ChatMessage;
use std::{
    collections::HashMap,
    fmt::Write as _,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{
    sync::mpsc::{self, UnboundedReceiver, UnboundedSender},
    task::AbortHandle,
};
use tracing::{debug, info};

/// Maximum time an async cancellation hook (e.g. ComfyUI `/queue` delete or
/// `/interrupt`) is allowed to run before being timed out.
const CANCEL_HOOK_TIMEOUT_SECS: u64 = 5;

/// Optional async cleanup callback invoked best-effort when a background task
/// is cancelled (e.g. removing a queued ComfyUI prompt or interrupting an active
/// GPU render).
pub type BackgroundCancelHook =
    Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = ()> + Send>> + Send>;

/// Construct a [`BackgroundCancelHook`] from an async closure.
pub fn cancel_hook<F, Fut>(f: F) -> BackgroundCancelHook
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    Box::new(move || Box::pin(f()))
}

fn spawn_cancel_hook(hook: BackgroundCancelHook) {
    tokio::spawn(async move {
        let _ = tokio::time::timeout(Duration::from_secs(CANCEL_HOOK_TIMEOUT_SECS), hook()).await;
    });
}

/// Metadata describing a background task launched by a tool.
#[derive(Debug, Clone)]
pub struct BackgroundTaskSpec {
    /// Originating session ID. Completions are only injected when this matches
    /// the active session, preventing stale output from leaking across `/reset`
    /// or session switches.
    pub session_id: String,
    /// Tool identifier displayed on the delivered `local` message (e.g.
    /// `"image_gen:txt2img"`).
    pub tool_name: String,
    /// Short human-readable label for status / error messages.
    pub label: String,
    /// Whether the delivered `local` message should be included in model
    /// context on subsequent turns.
    pub include_in_context: bool,
    /// Optional external correlation key (e.g. a ComfyUI server + `prompt_id`)
    /// so another tool action can cancel matching tasks via
    /// [`BackgroundTaskSpawner::cancel_by_external_key_without_hook`].
    pub external_key: Option<String>,
    /// When `true`, successful completion clears the task quietly via
    /// [`BackgroundTaskEvent::Removed`] without appending a transcript
    /// message (errors are still delivered via
    /// [`BackgroundTaskEvent::Finished`]).
    pub quiet_on_success: bool,
}

/// Point-in-time snapshot of an active background task for diagnostics or UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundTaskSnapshot {
    pub id: String,
    pub session_id: String,
    pub tool_name: String,
    pub label: String,
    pub status: String,
    pub elapsed_secs: u64,
}

/// Internal lifecycle events sent from background tasks to [`crate::engine::CoreEngine`].
#[derive(Debug, Clone)]
pub enum BackgroundTaskEvent {
    /// A new background task was registered and started running.
    Started { id: String },
    /// Periodic progress update from a running background task.
    Progress { id: String, status: String },
    /// A background task was cancelled or exited abnormally (e.g. panicked)
    /// without producing a [`Self::Finished`] event.
    Removed { id: String },
    /// A background task with `quiet_on_success: true` finished successfully.
    /// Refreshes active job snapshots and records the output in logs / the
    /// in-app Activity modal without injecting a message into chat history.
    FinishedQuiet {
        id: String,
        tool_name: String,
        label: String,
        output: String,
    },
    /// Terminal completion of a background task.
    Finished {
        id: String,
        session_id: String,
        tool_name: String,
        label: String,
        output: Result<String, String>,
        include_in_context: bool,
    },
}

struct ActiveBgTask {
    seq: u64,
    id: String,
    session_id: String,
    tool_name: String,
    label: String,
    status: String,
    started_at: Instant,
    abort_handle: AbortHandle,
    on_cancel: Option<BackgroundCancelHook>,
    external_key: Option<String>,
}

impl ActiveBgTask {
    fn snapshot(&self) -> BackgroundTaskSnapshot {
        BackgroundTaskSnapshot {
            id: self.id.clone(),
            session_id: self.session_id.clone(),
            tool_name: self.tool_name.clone(),
            label: self.label.clone(),
            status: self.status.clone(),
            elapsed_secs: self.started_at.elapsed().as_secs(),
        }
    }
}

/// Drop guard that ensures a background task's registry entry is always removed
/// whether the task completes normally, panics, or is aborted.
///
/// Unless disarmed right before sending [`BackgroundTaskEvent::Finished`], if
/// this guard is the one that removes the entry (e.g. on panic), it emits
/// [`BackgroundTaskEvent::Removed`] so the engine refreshes UI snapshots.
struct CleanupGuard {
    id: String,
    tasks: Arc<Mutex<HashMap<String, ActiveBgTask>>>,
    notify_on_drop: Option<UnboundedSender<BackgroundTaskEvent>>,
}

impl CleanupGuard {
    fn disarm(&mut self) {
        self.notify_on_drop = None;
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        let removed = {
            let mut map = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.remove(&self.id).is_some()
        };
        if removed && let Some(tx) = self.notify_on_drop.take() {
            let _ = tx.send(BackgroundTaskEvent::Removed {
                id: self.id.clone(),
            });
        }
    }
}

/// Handle passed into a spawned background task for emitting live progress.
#[derive(Clone)]
pub struct BackgroundProgress {
    id: String,
    tx: UnboundedSender<BackgroundTaskEvent>,
    tasks: Arc<Mutex<HashMap<String, ActiveBgTask>>>,
}

impl BackgroundProgress {
    /// Record a human-readable progress status for this task.
    pub fn report(&self, status: impl Into<String>) {
        let status = status.into();
        {
            let mut map = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(task) = map.get_mut(&self.id) {
                task.status.clone_from(&status);
            }
        }
        let _ = self.tx.send(BackgroundTaskEvent::Progress {
            id: self.id.clone(),
            status,
        });
    }

    /// Update the task's external correlation key (e.g. when a multi-step
    /// background task advances to a new ComfyUI `prompt_id`).
    pub fn set_external_key(&self, external_key: Option<String>) {
        let mut map = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(task) = map.get_mut(&self.id) {
            task.external_key = external_key;
        }
    }
}

/// Cheaply cloneable spawner for engine-managed background tasks.
#[derive(Clone)]
pub struct BackgroundTaskSpawner {
    tx: UnboundedSender<BackgroundTaskEvent>,
    tasks: Arc<Mutex<HashMap<String, ActiveBgTask>>>,
    next_id: Arc<AtomicU64>,
    /// Ceiling applied to spawned tasks' `include_in_context` flag. Defaults
    /// to `true`; local-only manual `/tool` calls clone a handle with `false`
    /// so background completions never leak into model context.
    include_in_context: bool,
}

impl BackgroundTaskSpawner {
    /// Create a new spawner paired with the receiver polled by `CoreEngine::run`.
    pub fn new() -> (Self, UnboundedReceiver<BackgroundTaskEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let spawner = Self {
            tx,
            tasks: Arc::new(Mutex::new(HashMap::new())),
            next_id: Arc::new(AtomicU64::new(0)),
            include_in_context: true,
        };
        (spawner, rx)
    }

    /// Return a cloned handle that caps `include_in_context` for tasks spawned
    /// through it (used by manual `/tool` invocations where `allow == false`).
    pub fn with_include_in_context(&self, allow: bool) -> Self {
        Self {
            include_in_context: self.include_in_context && allow,
            ..self.clone()
        }
    }

    /// Spawn a background Tokio task, returning its unique task ID (e.g. `"bg-1"`).
    ///
    /// Convenience wrapper around [`Self::spawn_with_cancel`] with no external
    /// cancellation hook.
    #[cfg(test)]
    pub fn spawn<F, Fut>(&self, spec: BackgroundTaskSpec, f: F) -> String
    where
        F: FnOnce(BackgroundProgress) -> Fut + Send + 'static,
        Fut: Future<Output = anyhow::Result<String>> + Send + 'static,
    {
        self.spawn_with_cancel(spec, None, f)
    }

    /// Spawn a background Tokio task with an optional async cancellation hook,
    /// returning its unique task ID (e.g. `"bg-1"`).
    ///
    /// The task entry is inserted into the active table while holding the mutex
    /// before releasing it, guaranteeing strict insert-before-remove ordering
    /// even when the spawned future completes immediately on another worker thread.
    pub fn spawn_with_cancel<F, Fut>(
        &self,
        spec: BackgroundTaskSpec,
        on_cancel: Option<BackgroundCancelHook>,
        f: F,
    ) -> String
    where
        F: FnOnce(BackgroundProgress) -> Fut + Send + 'static,
        Fut: Future<Output = anyhow::Result<String>> + Send + 'static,
    {
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("bg-{seq}");

        let progress = BackgroundProgress {
            id: id.clone(),
            tx: self.tx.clone(),
            tasks: Arc::clone(&self.tasks),
        };
        let tx = self.tx.clone();
        let tasks_for_guard = Arc::clone(&self.tasks);
        let id_for_task = id.clone();
        let session_id = spec.session_id.clone();
        let tool_name = spec.tool_name.clone();
        let label = spec.label.clone();
        let include_in_context = spec.include_in_context && self.include_in_context;
        let quiet_on_success = spec.quiet_on_success;

        let mut map = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let handle = tokio::spawn(async move {
            let mut guard = CleanupGuard {
                id: id_for_task.clone(),
                tasks: tasks_for_guard,
                notify_on_drop: Some(tx.clone()),
            };
            let output = f(progress).await.map_err(|e| format!("{e:#}"));
            // Disarm the abnormal-exit notification and drop the registry entry
            // BEFORE delivering Finished/Removed so any snapshot taken by the
            // receiver already excludes this task.
            guard.disarm();
            drop(guard);
            if quiet_on_success && let Ok(output) = output {
                let _ = tx.send(BackgroundTaskEvent::FinishedQuiet {
                    id: id_for_task,
                    tool_name,
                    label,
                    output,
                });
            } else {
                let _ = tx.send(BackgroundTaskEvent::Finished {
                    id: id_for_task,
                    session_id,
                    tool_name,
                    label,
                    output,
                    include_in_context,
                });
            }
        });

        map.insert(
            id.clone(),
            ActiveBgTask {
                seq,
                id: id.clone(),
                session_id: spec.session_id,
                tool_name: spec.tool_name,
                label: spec.label,
                status: "running".to_string(),
                started_at: Instant::now(),
                abort_handle: handle.abort_handle(),
                on_cancel,
                external_key: spec.external_key,
            },
        );
        // Send Started while still holding the mutex so it is strictly ordered
        // before any Progress/Removed/Finished event from the spawned task.
        let _ = self
            .tx
            .send(BackgroundTaskEvent::Started { id: id.clone() });
        drop(map);

        id
    }

    /// Number of currently running background tasks.
    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Snapshot of all currently running background tasks, sorted chronologically
    /// by creation order.
    pub fn snapshot(&self) -> Vec<BackgroundTaskSnapshot> {
        let map = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut entries: Vec<&ActiveBgTask> = map.values().collect();
        entries.sort_by_key(|t| t.seq);
        entries.into_iter().map(ActiveBgTask::snapshot).collect()
    }

    /// Abort a single running task by ID and fire its optional async
    /// cancellation hook best-effort. Returns `true` if the task was found.
    pub fn cancel(&self, id: &str) -> bool {
        let on_cancel = {
            let mut map = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(mut task) = map.remove(id) else {
                return false;
            };
            task.abort_handle.abort();
            let _ = self
                .tx
                .send(BackgroundTaskEvent::Removed { id: id.to_string() });
            task.on_cancel.take()
        };
        if let Some(hook) = on_cancel {
            spawn_cancel_hook(hook);
        }
        true
    }

    /// Abort all running tasks whose optional `external_key` matches `predicate`
    /// without invoking their external cancellation hooks (used when the
    /// external system — e.g. ComfyUI via `comfyui interrupt` — has already
    /// been cancelled directly). Emits `Removed` events and returns the
    /// cancelled task IDs in chronological creation order.
    pub fn cancel_by_external_key_without_hook<F>(&self, mut predicate: F) -> Vec<String>
    where
        F: FnMut(&str) -> bool,
    {
        let mut map = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut matched: Vec<(u64, String)> = map
            .values()
            .filter(|t| t.external_key.as_deref().is_some_and(&mut predicate))
            .map(|t| (t.seq, t.id.clone()))
            .collect();
        matched.sort_by_key(|(seq, _)| *seq);
        let mut ids = Vec::with_capacity(matched.len());
        for (_, id) in matched {
            if let Some(task) = map.remove(&id) {
                task.abort_handle.abort();
                let _ = self.tx.send(BackgroundTaskEvent::Removed {
                    id: task.id.clone(),
                });
                ids.push(task.id);
            }
        }
        ids
    }

    /// Abort all running tasks, fire each task's optional cancellation hook
    /// best-effort, and emit `Removed` events so UIs clear immediately.
    /// Returns the cancelled task IDs in chronological creation order.
    pub fn cancel_all(&self) -> Vec<String> {
        let (ids, hooks) = {
            let mut map = self
                .tasks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut entries: Vec<ActiveBgTask> = map.drain().map(|(_, t)| t).collect();
            entries.sort_by_key(|t| t.seq);
            let mut ids = Vec::with_capacity(entries.len());
            let mut hooks = Vec::new();
            for mut task in entries {
                task.abort_handle.abort();
                let _ = self.tx.send(BackgroundTaskEvent::Removed {
                    id: task.id.clone(),
                });
                ids.push(task.id);
                if let Some(hook) = task.on_cancel.take() {
                    hooks.push(hook);
                }
            }
            (ids, hooks)
        };
        for hook in hooks {
            spawn_cancel_hook(hook);
        }
        ids
    }

    /// Abort all currently running background tasks and clear the registry.
    /// Returns the number of tasks aborted. Called during engine shutdown.
    pub fn abort_all(&self) -> usize {
        let mut map = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = map.len();
        for (_, task) in map.drain() {
            task.abort_handle.abort();
        }
        count
    }
}

/// Format a human-readable summary of active background tasks (used by `/jobs`).
pub fn format_background_task_list(tasks: &[BackgroundTaskSnapshot]) -> String {
    if tasks.is_empty() {
        return "No active background tasks.".to_string();
    }
    let mut out = format!("{} active background task(s):\n", tasks.len());
    for t in tasks {
        let status = t.status.trim();
        let detail = if status.is_empty() || status == "running" {
            format!("{}s", t.elapsed_secs)
        } else {
            format!("{status}, {}s", t.elapsed_secs)
        };
        let _ = writeln!(out, "  {} [{}] — {} ({detail})", t.id, t.tool_name, t.label);
    }
    out.trim_end().to_string()
}

/// A finished background task buffered until [`CoreEngine`] is idle so it never
/// mutates `session.messages` mid-stream or between unresolved tool calls.
pub(super) struct CompletedBgTask {
    id: String,
    session_id: String,
    tool_name: String,
    label: String,
    output: Result<String, String>,
    include_in_context: bool,
}

impl CoreEngine {
    pub(super) fn emit_background_tasks(&self) {
        let _ = self.tx.send(EngineEvent::BackgroundTasksUpdated(
            self.bg_spawner.snapshot(),
        ));
    }

    /// Emit a local-only status message for `/jobs` commands, buffering it
    /// safely when the engine is busy so an active stream or tool batch is
    /// never clobbered by `ChatUpdated`.
    async fn emit_jobs_local_message(&mut self, text: String) {
        if self.is_busy() || self.inflight.compact.pending_auto_compact.is_some() {
            self.pending_bg_completions.push(CompletedBgTask {
                id: "jobs".to_string(),
                session_id: self.session.id.clone(),
                tool_name: "jobs".to_string(),
                label: "/jobs".to_string(),
                output: Ok(text),
                include_in_context: false,
            });
            return;
        }
        self.session.messages.push(ChatMessage {
            include_in_context: false,
            tool_name: Some("jobs".to_string()),
            ..ChatMessage::new("local", text)
        });
        self.save_and_emit_chat(Vec::new()).await;
    }

    pub(super) async fn handle_list_background_tasks(&mut self) {
        let tasks = self.bg_spawner.snapshot();
        self.emit_background_tasks();
        let report = format_background_task_list(&tasks);
        self.emit_jobs_local_message(report).await;
    }

    pub(super) async fn handle_cancel_background_task(&mut self, target: Option<String>) {
        let msg = match target.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) if !id.eq_ignore_ascii_case("all") => {
                if self.bg_spawner.cancel(id) {
                    info!("User cancelled background task {id}");
                    format!("Cancelled background task {id}.")
                } else {
                    format!(
                        "No active background task with id '{id}'. Use `/jobs` to list running tasks."
                    )
                }
            }
            _ => {
                let cancelled = self.bg_spawner.cancel_all();
                if cancelled.is_empty() {
                    "No active background tasks to cancel.".to_string()
                } else {
                    info!(
                        "User cancelled {} background task(s): {:?}",
                        cancelled.len(),
                        cancelled
                    );
                    format!(
                        "Cancelled {} background task(s): {}.",
                        cancelled.len(),
                        cancelled.join(", ")
                    )
                }
            }
        };
        self.emit_background_tasks();
        self.emit_jobs_local_message(msg).await;
    }

    pub(super) async fn handle_background_event(&mut self, ev: BackgroundTaskEvent) {
        match ev {
            BackgroundTaskEvent::Started { id } => {
                let snapshot = self.bg_spawner.snapshot();
                if let Some(task) = snapshot.iter().find(|t| t.id == id) {
                    crate::logger::notice(
                        crate::logger::LogLevel::Info,
                        &task.tool_name,
                        format!("started {} ({id})", task.label),
                    );
                } else {
                    debug!("Background task {id} started");
                }
                let _ = self.tx.send(EngineEvent::BackgroundTasksUpdated(snapshot));
            }
            BackgroundTaskEvent::Progress { id, status } => {
                debug!("Background task {id}: {status}");
                self.emit_background_tasks();
            }
            BackgroundTaskEvent::Removed { id } => {
                crate::logger::notice(
                    crate::logger::LogLevel::Info,
                    "bg",
                    format!("{id} stopped/removed"),
                );
                self.emit_background_tasks();
            }
            BackgroundTaskEvent::FinishedQuiet {
                id,
                tool_name,
                label,
                output,
            } => {
                crate::logger::notice(
                    crate::logger::LogLevel::Info,
                    &tool_name,
                    format!("{label} ({id}) — {output}"),
                );
                self.emit_background_tasks();
            }
            BackgroundTaskEvent::Finished {
                id,
                session_id,
                tool_name,
                label,
                mut output,
                include_in_context,
            } => {
                if session_id == self.session.id {
                    match &output {
                        Ok(text) => crate::logger::notice(
                            crate::logger::LogLevel::Info,
                            &tool_name,
                            format!(
                                "{label} ({id}) finished: {}",
                                crate::session::truncate_str(text, 600)
                            ),
                        ),
                        Err(err) => crate::logger::notice(
                            crate::logger::LogLevel::Error,
                            &tool_name,
                            format!("{label} ({id}) failed: {err}"),
                        ),
                    }
                } else {
                    info!(
                        "Background task {id} ({tool_name}: {label}) finished in another session (ok={})",
                        output.is_ok()
                    );
                }
                self.emit_background_tasks();
                self.sync_attachments_if_changed().await;
                if include_in_context && session_id == self.session.id {
                    let base_tool = tool_name.split(':').next().unwrap_or(&tool_name);
                    let skill_collections = crate::skills::active_skill_knowledge_collections(
                        &self.config,
                        self.turn.skill.name.as_deref(),
                    );
                    let should_lookup = self
                        .config
                        .knowledge
                        .should_lookup_error_for_tool(base_tool, !skill_collections.is_empty())
                        && crate::tools::is_tool_enabled_for_turn(
                            <crate::tools::knowledge::Tool as crate::tools::ToolMeta>::NAME,
                            &self.config,
                            &self.session.tools,
                            self.turn.skill.name.as_deref(),
                        );
                    if should_lookup {
                        let error_text = match &output {
                            Err(err) => Some(err.clone()),
                            Ok(text)
                                if crate::tools::knowledge::output_indicates_failure(
                                    text, false,
                                ) =>
                            {
                                Some(text.clone())
                            }
                            Ok(_) => None,
                        };
                        if let Some(err_text) = error_text {
                            let settings = self.config.knowledge.clone();
                            let tool = base_tool.to_string();
                            if let Some(hint) = tokio::task::spawn_blocking(move || {
                                crate::tools::knowledge::format_tool_error_hints_with_extra_collections(
                                    &settings,
                                    &tool,
                                    &err_text,
                                    &skill_collections,
                                )
                            })
                            .await
                            .ok()
                            .flatten()
                            {
                                match &mut output {
                                    Err(err) => {
                                        err.push_str("\n\n");
                                        err.push_str(&hint);
                                    }
                                    Ok(text) => {
                                        text.push_str("\n\n");
                                        text.push_str(&hint);
                                    }
                                }
                            }
                        }
                    }
                }
                self.pending_bg_completions.push(CompletedBgTask {
                    id,
                    session_id,
                    tool_name,
                    label,
                    output,
                    include_in_context,
                });
                self.flush_pending_bg_completions().await;
            }
        }
    }

    /// Returns `true` when `tool_name` (base name without `:subaction`) has an
    /// active or buffered background task in the current session, used to avoid
    /// firing a premature recovery nudge when a tool merely queues work into
    /// the background.
    pub(super) fn has_pending_bg_task_for_tool(&self, tool_name: &str) -> bool {
        self.bg_spawner.snapshot().iter().any(|t| {
            t.session_id == self.session.id && t.tool_name.split(':').next() == Some(tool_name)
        }) || self.pending_bg_completions.iter().any(|t| {
            t.session_id == self.session.id && t.tool_name.split(':').next() == Some(tool_name)
        })
    }

    /// Drains all buffered background completions into `self.session.messages`
    /// when their originating `session_id` matches the active session (dropping
    /// completions from inactive sessions).
    ///
    /// Returns `(appended_any, affects_context)`. Callers must ensure there are
    /// no unresolved tool calls or active streams before calling this.
    pub(super) fn drain_bg_completions_into_current_session(&mut self) -> (bool, bool) {
        if self.pending_bg_completions.is_empty() {
            return (false, false);
        }

        let mut appended = false;
        let mut affects_context = false;
        for item in std::mem::take(&mut self.pending_bg_completions) {
            if item.session_id != self.session.id {
                info!(
                    "Background task {} ({}) finished for inactive session {} (current: {}); skipping injection",
                    item.id, item.label, item.session_id, self.session.id
                );
                continue;
            }
            let base_tool = item
                .tool_name
                .split(':')
                .next()
                .unwrap_or(&item.tool_name)
                .to_string();
            let msg = match item.output {
                Ok(mut text) => {
                    if item.include_in_context {
                        let failed =
                            crate::tools::knowledge::output_indicates_failure(&text, false);
                        if let Some(nudge) = self.record_tool_knowledge_outcome(&base_tool, failed)
                        {
                            if !text.is_empty() {
                                text.push_str("\n\n");
                            }
                            text.push_str(&nudge);
                        }
                    }
                    ChatMessage {
                        include_in_context: item.include_in_context,
                        tool_name: Some(item.tool_name),
                        ..ChatMessage::new("local", text)
                    }
                }
                Err(err) => {
                    if item.include_in_context {
                        let _ = self.record_tool_knowledge_outcome(&base_tool, true);
                    }
                    ChatMessage {
                        is_error: true,
                        include_in_context: item.include_in_context,
                        tool_name: Some(item.tool_name),
                        ..ChatMessage::new(
                            "local",
                            format!(
                                "Background task '{}' ({}) failed: {err}",
                                item.label, item.id
                            ),
                        )
                    }
                }
            };
            self.session.messages.push(msg);
            appended = true;
            affects_context |= item.include_in_context;
        }
        (appended, affects_context)
    }

    /// Flush buffered background completions once the engine is completely idle
    /// (no active stream/tool task, no pending approvals/modals, no queued
    /// interjections, and no pending auto-compaction).
    pub(super) async fn flush_pending_bg_completions(&mut self) {
        if self.pending_bg_completions.is_empty()
            || self.is_busy()
            || self.inflight.compact.pending_auto_compact.is_some()
        {
            return;
        }
        let (appended, affects_context) = self.drain_bg_completions_into_current_session();
        if appended {
            self.save_and_emit_chat(Vec::new()).await;
            if affects_context {
                self.emit_estimated_token_usage();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use tokio::sync::oneshot;

    fn sample_spec(session_id: &str) -> BackgroundTaskSpec {
        BackgroundTaskSpec {
            session_id: session_id.to_string(),
            tool_name: "image_gen:txt2img".to_string(),
            label: "txt2img [a cat]".to_string(),
            include_in_context: true,
            external_key: None,
            quiet_on_success: false,
        }
    }

    #[tokio::test]
    async fn spawner_reports_progress_and_finishes_cleanly() {
        let (spawner, mut rx) = BackgroundTaskSpawner::new();
        let (gate_tx, gate_rx) = oneshot::channel::<()>();

        let id = spawner.spawn(sample_spec("sess-1"), move |progress| async move {
            progress.report("sampling... 5s elapsed");
            let _ = gate_rx.await;
            Ok("Generated 1 image(s)".to_string())
        });
        assert_eq!(id, "bg-1");
        assert_eq!(spawner.active_count(), 1);

        // Started arrives strictly before Progress.
        let started_ev = rx.recv().await.expect("expected Started event");
        assert!(
            matches!(started_ev, BackgroundTaskEvent::Started { id: ref ev_id } if ev_id == "bg-1")
        );

        // Wait for the progress event and verify snapshot reflects it.
        let ev = rx.recv().await.expect("expected Progress event");
        match ev {
            BackgroundTaskEvent::Progress { id: ev_id, status } => {
                assert_eq!(ev_id, "bg-1");
                assert_eq!(status, "sampling... 5s elapsed");
            }
            other => panic!("unexpected event: {other:?}"),
        }
        let snap = spawner.snapshot();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].status, "sampling... 5s elapsed");

        // Let the task complete and verify cleanup happens before Finished arrives.
        let _ = gate_tx.send(());
        let done = rx.recv().await.expect("expected Finished event");
        match done {
            BackgroundTaskEvent::Finished {
                id: ev_id,
                session_id,
                tool_name,
                label,
                output,
                include_in_context,
            } => {
                assert_eq!(ev_id, "bg-1");
                assert_eq!(session_id, "sess-1");
                assert_eq!(tool_name, "image_gen:txt2img");
                assert_eq!(label, "txt2img [a cat]");
                assert_eq!(output, Ok("Generated 1 image(s)".to_string()));
                assert!(include_in_context);
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert_eq!(spawner.active_count(), 0);
    }

    #[tokio::test]
    async fn spawner_abort_all_cancels_running_tasks_without_finished_event() {
        let (spawner, mut rx) = BackgroundTaskSpawner::new();

        let _id1 = spawner.spawn(sample_spec("sess-1"), |_progress| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });
        let _id2 = spawner.spawn(sample_spec("sess-1"), |_progress| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });
        assert_eq!(spawner.active_count(), 2);

        let aborted = spawner.abort_all();
        assert_eq!(aborted, 2);
        assert_eq!(spawner.active_count(), 0);

        // Give the runtime a tick to observe cancellation; only the initial
        // Started events should be in the channel (never Finished).
        tokio::task::yield_now().await;
        let mut saw_finished = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, BackgroundTaskEvent::Finished { .. }) {
                saw_finished = true;
            }
        }
        assert!(!saw_finished, "aborted tasks must not emit Finished");
    }

    #[tokio::test]
    async fn spawner_cleans_up_entry_if_task_panics() {
        let (spawner, mut rx) = BackgroundTaskSpawner::new();

        let _id = spawner.spawn(sample_spec("sess-1"), |_progress| async move {
            panic!("boom");
        });

        // Wait briefly for the spawned task to unwind and run its CleanupGuard.
        for _ in 0..50 {
            if spawner.active_count() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(spawner.active_count(), 0);
        // Should emit Started + Removed (never Finished) so UI refreshes cleanly.
        let mut saw_removed = false;
        let mut saw_finished = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                BackgroundTaskEvent::Removed { .. } => saw_removed = true,
                BackgroundTaskEvent::Finished { .. } => saw_finished = true,
                _ => {}
            }
        }
        assert!(
            saw_removed,
            "panicked task should emit Removed for UI cleanup"
        );
        assert!(!saw_finished, "panicked task must not emit Finished");
    }

    #[tokio::test]
    async fn spawner_surfaces_task_error_in_finished_event() {
        let (spawner, mut rx) = BackgroundTaskSpawner::new();

        let id = spawner.spawn(sample_spec("sess-err"), |_progress| async move {
            anyhow::bail!("ComfyUI generation failed");
        });

        let started_ev = rx.recv().await.expect("expected Started event");
        assert!(
            matches!(started_ev, BackgroundTaskEvent::Started { id: ref ev_id } if ev_id == &id)
        );

        let ev = rx.recv().await.expect("expected Finished event");
        match ev {
            BackgroundTaskEvent::Finished {
                id: ev_id, output, ..
            } => {
                assert_eq!(ev_id, id);
                let err = output.unwrap_err();
                assert!(err.contains("ComfyUI generation failed"), "{err}");
            }
            other => panic!("unexpected event: {other:?}"),
        }
        assert_eq!(spawner.active_count(), 0);
    }

    #[tokio::test]
    async fn engine_delivers_bg_completion_immediately_when_idle() {
        use crate::config::Config;
        use crate::engine::EngineEvent;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-1".into(),
                session_id: sid,
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [a cabin]".into(),
                output: Ok("Generated 1 image(s) via Krea2 Turbo.".into()),
                include_in_context: true,
            })
            .await;

        assert_eq!(engine.session.messages.len(), 1);
        let msg = &engine.session.messages[0];
        assert_eq!(msg.role, "local");
        assert!(msg.include_in_context);
        assert!(!msg.is_error);
        assert_eq!(msg.tool_name.as_deref(), Some("image_gen:txt2img"));
        assert!(msg.content.contains("Krea2 Turbo"));

        let mut saw_chat = false;
        let mut saw_tokens = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineEvent::ChatUpdated { .. } => saw_chat = true,
                EngineEvent::TokenUsageUpdated { .. } => saw_tokens = true,
                _ => {}
            }
        }
        assert!(saw_chat, "expected ChatUpdated after idle bg delivery");
        assert!(
            saw_tokens,
            "expected TokenUsageUpdated when include_in_context=true"
        );
    }

    #[tokio::test]
    async fn engine_buffers_bg_completion_while_busy_and_flushes_when_idle() {
        use crate::config::Config;
        use crate::tools::{ToolCall, ToolFunction};
        use serde_json::json;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        // Simulate an unresolved assistant tool call awaiting approval.
        let call = ToolCall {
            function: ToolFunction {
                name: "read_file".into(),
                arguments: json!({}),
            },
            thought_signature: None,
        };
        engine.session.messages.push(ChatMessage {
            tool_calls: Some(vec![call.clone()]),
            ..ChatMessage::new("assistant", "")
        });
        engine.inflight.tools.pending_tools.push_back(call);
        assert!(engine.is_busy());

        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-1".into(),
                session_id: sid,
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [a cabin]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: true,
            })
            .await;

        // Must stay buffered — messages unchanged, unresolved_tool_names intact,
        // no ChatUpdated (only BackgroundTasksUpdated is safe while busy).
        assert_eq!(engine.session.messages.len(), 1);
        assert_eq!(engine.unresolved_tool_names(), vec!["read_file"]);
        assert_eq!(engine.pending_bg_completions.len(), 1);
        let mut saw_bg_updated = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineEvent::BackgroundTasksUpdated(tasks) => {
                    assert!(tasks.is_empty());
                    saw_bg_updated = true;
                }
                other => panic!("unexpected event while busy: {other:?}"),
            }
        }
        assert!(
            saw_bg_updated,
            "expected BackgroundTasksUpdated on Finished"
        );

        // Resolve the pending tool call so the engine becomes idle, then flush.
        engine.close_unresolved_tool_calls("done");
        assert!(!engine.is_busy());
        engine.flush_pending_bg_completions().await;

        assert!(engine.pending_bg_completions.is_empty());
        assert_eq!(engine.session.messages.len(), 3);
        let last = engine.session.messages.last().unwrap();
        assert_eq!(last.role, "local");
        assert_eq!(last.tool_name.as_deref(), Some("image_gen:txt2img"));
    }

    #[tokio::test]
    async fn engine_drops_bg_completion_for_inactive_session() {
        use crate::config::Config;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);

        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-1".into(),
                session_id: "some-other-session".into(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [stale]".into(),
                output: Ok("Stale result".into()),
                include_in_context: true,
            })
            .await;

        assert!(engine.session.messages.is_empty());
        while let Ok(ev) = rx.try_recv() {
            assert!(
                matches!(ev, EngineEvent::BackgroundTasksUpdated(_)),
                "unexpected event for inactive session: {ev:?}"
            );
        }
    }

    #[tokio::test]
    async fn engine_formats_failed_bg_completion_as_error_local_message() {
        use crate::config::Config;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-2".into(),
                session_id: sid,
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [broken]".into(),
                output: Err("ComfyUI timed out".into()),
                include_in_context: true,
            })
            .await;

        assert_eq!(engine.session.messages.len(), 1);
        let msg = &engine.session.messages[0];
        assert_eq!(msg.role, "local");
        assert!(msg.is_error);
        assert!(msg.include_in_context);
        assert!(msg.content.contains("txt2img [broken]"));
        assert!(msg.content.contains("bg-2"));
        assert!(msg.content.contains("ComfyUI timed out"));
    }

    #[tokio::test]
    async fn engine_run_delivers_bg_event_and_aborts_active_tasks_on_shutdown() {
        use crate::config::Config;
        use crate::engine::{EngineCommand, EngineEvent};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<EngineCommand>();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let mut engine = CoreEngine::new("test-model".into(), cfg, ev_tx).unwrap();
        engine.set_save_session(false);

        let sid = engine.session.id.clone();
        let spawner = engine.background_spawner().expect("enabled by default");

        // Spawn one task that finishes quickly and one that blocks forever.
        spawner.spawn(sample_spec(&sid), |_progress| async move {
            Ok("Rendered image at /tmp/out.png".into())
        });
        spawner.spawn(sample_spec(&sid), |_progress| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });

        let handle = tokio::spawn(engine.run(cmd_rx));

        // Wait for ChatUpdated carrying the finished background result.
        let mut saw_rendered = false;
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(std::time::Duration::from_millis(200), ev_rx.recv()).await {
                Ok(Some(EngineEvent::ChatUpdated { messages, .. })) => {
                    if messages.iter().any(|m| {
                        m.role == "local"
                            && m.include_in_context
                            && m.content.contains("/tmp/out.png")
                    }) {
                        saw_rendered = true;
                        break;
                    }
                }
                Ok(Some(_)) => {}
                _ => break,
            }
        }
        assert!(
            saw_rendered,
            "expected CoreEngine::run to deliver completed bg task via ChatUpdated"
        );
        assert_eq!(
            spawner.active_count(),
            1,
            "the long-running task should still be active before shutdown"
        );

        // Close cmd_tx to trigger CoreEngine shutdown; remaining bg task must be aborted.
        drop(cmd_tx);
        handle.await.unwrap();
        assert_eq!(
            spawner.active_count(),
            0,
            "CoreEngine shutdown must abort all remaining background tasks"
        );
    }

    #[tokio::test]
    async fn engine_headless_opt_out_disables_background_spawner() {
        use crate::config::Config;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        assert!(engine.background_spawner().is_some());

        engine.set_allow_background_tasks(false);
        assert!(engine.background_spawner().is_none());
    }

    #[tokio::test]
    async fn spawner_with_include_in_context_false_caps_delivered_flag() {
        let (spawner, mut rx) = BackgroundTaskSpawner::new();
        let local_only = spawner.with_include_in_context(false);

        // Even when the tool spec requests `include_in_context: true`, a
        // local-only spawner (used by manual `/tool`) must cap it to `false`.
        local_only.spawn(sample_spec("sess-1"), |_progress| async move {
            Ok("Local-only image".into())
        });

        let mut finished1 = None;
        while let Some(ev) = rx.recv().await {
            if let BackgroundTaskEvent::Finished { .. } = ev {
                finished1 = Some(ev);
                break;
            }
        }
        match finished1.expect("expected Finished event") {
            BackgroundTaskEvent::Finished {
                include_in_context,
                output,
                ..
            } => {
                assert!(!include_in_context);
                assert_eq!(output, Ok("Local-only image".into()));
            }
            other => panic!("unexpected event: {other:?}"),
        }

        // The original spawner remains unaffected (`include_in_context == true`).
        spawner.spawn(sample_spec("sess-1"), |_progress| async move {
            Ok("Context image".into())
        });
        let mut finished2 = None;
        while let Some(ev) = rx.recv().await {
            if let BackgroundTaskEvent::Finished { .. } = ev {
                finished2 = Some(ev);
                break;
            }
        }
        match finished2.expect("expected Finished event") {
            BackgroundTaskEvent::Finished {
                include_in_context, ..
            } => assert!(include_in_context),
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[tokio::test]
    async fn spawner_snapshot_sorts_chronologically_beyond_nine_tasks() {
        let (spawner, _rx) = BackgroundTaskSpawner::new();
        for _ in 0..10 {
            spawner.spawn(sample_spec("sess-1"), |_progress| async move {
                std::future::pending::<anyhow::Result<String>>().await
            });
        }
        let ids: Vec<String> = spawner.snapshot().into_iter().map(|s| s.id).collect();
        assert_eq!(
            ids,
            vec![
                "bg-1", "bg-2", "bg-3", "bg-4", "bg-5", "bg-6", "bg-7", "bg-8", "bg-9", "bg-10"
            ]
        );
        spawner.abort_all();
    }

    #[tokio::test]
    async fn engine_flush_queued_interjections_inserts_bg_completion_before_user_followup() {
        use crate::config::Config;
        use crate::engine::{SkillState, TurnConfig, turns::QueuedInterjection};

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        // Queue a user interjection (making the engine busy) and then deliver a
        // background completion so it gets buffered.
        engine
            .inflight
            .queued_interjections
            .push(QueuedInterjection {
                msg: ChatMessage::new("user", "Now edit that image"),
                new_images: Vec::new(),
                turn: TurnConfig {
                    system_prompt: String::new(),
                    num_ctx: 8192,
                    enable_tools: true,
                    skill: SkillState::default(),
                },
            });

        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-1".into(),
                session_id: sid,
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [a fox]".into(),
                output: Ok("Generated 1 image(s) at /tmp/fox.png".into()),
                include_in_context: true,
            })
            .await;
        assert_eq!(engine.pending_bg_completions.len(), 1);
        assert!(engine.session.messages.is_empty());

        let flushed = engine.flush_queued_interjections().await;
        assert!(flushed);
        engine.finish_active_task();

        assert!(engine.pending_bg_completions.is_empty());
        assert_eq!(engine.session.messages.len(), 2);
        assert_eq!(engine.session.messages[0].role, "local");
        assert!(engine.session.messages[0].content.contains("/tmp/fox.png"));
        assert_eq!(engine.session.messages[1].role, "user");
        assert_eq!(engine.session.messages[1].content, "Now edit that image");
    }

    #[tokio::test]
    async fn engine_emits_background_tasks_updated_on_start_progress_and_cancel() {
        use crate::config::Config;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        let spawner = engine.background_spawner().unwrap();
        let (gate_tx, gate_rx) = oneshot::channel::<()>();
        let id = spawner.spawn(sample_spec(&sid), move |progress| async move {
            progress.report("sampling... 5s elapsed");
            let _ = gate_rx.await;
            Ok("done".into())
        });

        // Drain Started + Progress from engine.bg_rx into handle_background_event.
        let ev1 = engine.bg_rx.recv().await.unwrap();
        assert!(matches!(ev1, BackgroundTaskEvent::Started { .. }));
        engine.handle_background_event(ev1).await;

        let ev2 = engine.bg_rx.recv().await.unwrap();
        assert!(matches!(ev2, BackgroundTaskEvent::Progress { .. }));
        engine.handle_background_event(ev2).await;

        // Cancel the task → emits Removed → BackgroundTasksUpdated(empty).
        assert!(spawner.cancel(&id));
        let ev3 = engine.bg_rx.recv().await.unwrap();
        assert!(matches!(ev3, BackgroundTaskEvent::Removed { .. }));
        engine.handle_background_event(ev3).await;
        drop(gate_tx);

        let mut snapshots = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let EngineEvent::BackgroundTasksUpdated(list) = ev {
                snapshots.push(list);
            }
        }
        assert_eq!(snapshots.len(), 3);
        assert_eq!(snapshots[0].len(), 1);
        assert_eq!(snapshots[0][0].id, "bg-1");
        assert_eq!(snapshots[1].len(), 1);
        assert_eq!(snapshots[1][0].status, "sampling... 5s elapsed");
        assert!(snapshots[2].is_empty());
    }

    #[tokio::test]
    async fn cancel_and_cancel_all_invoke_cancel_hooks() {
        use std::sync::atomic::AtomicUsize;

        let (spawner, mut rx) = BackgroundTaskSpawner::new();
        let calls = Arc::new(AtomicUsize::new(0));

        let c1 = Arc::clone(&calls);
        let id1 = spawner.spawn_with_cancel(
            sample_spec("sess-1"),
            Some(cancel_hook(move || async move {
                c1.fetch_add(1, Ordering::SeqCst);
            })),
            |_progress| async move { std::future::pending::<anyhow::Result<String>>().await },
        );

        let c2 = Arc::clone(&calls);
        let _id2 = spawner.spawn_with_cancel(
            sample_spec("sess-1"),
            Some(cancel_hook(move || async move {
                c2.fetch_add(1, Ordering::SeqCst);
            })),
            |_progress| async move { std::future::pending::<anyhow::Result<String>>().await },
        );

        let c3 = Arc::clone(&calls);
        let _id3 = spawner.spawn_with_cancel(
            sample_spec("sess-1"),
            Some(cancel_hook(move || async move {
                c3.fetch_add(1, Ordering::SeqCst);
            })),
            |_progress| async move { std::future::pending::<anyhow::Result<String>>().await },
        );

        assert!(spawner.cancel(&id1));
        assert!(!spawner.cancel("bg-999"));
        assert_eq!(spawner.active_count(), 2);

        let cancelled = spawner.cancel_all();
        assert_eq!(cancelled, vec!["bg-2", "bg-3"]);
        assert_eq!(spawner.active_count(), 0);

        // Wait briefly for the spawned cancel hooks to run.
        for _ in 0..50 {
            if calls.load(Ordering::SeqCst) == 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Verify Removed events were emitted for all 3 cancelled tasks.
        let mut removed_ids = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let BackgroundTaskEvent::Removed { id } = ev {
                removed_ids.push(id);
            }
        }
        assert_eq!(removed_ids, vec!["bg-1", "bg-2", "bg-3"]);
    }

    #[tokio::test]
    async fn engine_list_and_cancel_commands_emit_local_messages_and_snapshots() {
        use crate::config::Config;

        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".into(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        // Empty list.
        engine.handle_list_background_tasks().await;
        assert_eq!(engine.session.messages.len(), 1);
        assert!(!engine.session.messages[0].include_in_context);
        assert!(
            engine.session.messages[0]
                .content
                .contains("No active background tasks")
        );

        // Spawn two tasks, list them, cancel one, then cancel remaining.
        let spawner = engine.background_spawner().unwrap();
        let id1 = spawner.spawn(sample_spec(&sid), |_progress| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });
        let _id2 = spawner.spawn(sample_spec(&sid), |_progress| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });

        engine.handle_list_background_tasks().await;
        let list_msg = &engine.session.messages.last().unwrap().content;
        assert!(
            list_msg.contains("2 active background task(s)"),
            "{list_msg}"
        );
        assert!(list_msg.contains(&id1), "{list_msg}");

        engine
            .handle_cancel_background_task(Some(id1.clone()))
            .await;
        assert!(
            engine
                .session
                .messages
                .last()
                .unwrap()
                .content
                .contains("Cancelled background task bg-1")
        );
        assert_eq!(spawner.active_count(), 1);

        engine.handle_cancel_background_task(None).await;
        assert!(
            engine
                .session
                .messages
                .last()
                .unwrap()
                .content
                .contains("Cancelled 1 background task(s): bg-2")
        );
        assert_eq!(spawner.active_count(), 0);

        // Confirm BackgroundTasksUpdated events were emitted.
        let mut saw_empty_snapshot = false;
        while let Ok(ev) = rx.try_recv() {
            if let EngineEvent::BackgroundTasksUpdated(list) = ev
                && list.is_empty()
            {
                saw_empty_snapshot = true;
            }
        }
        assert!(saw_empty_snapshot);
    }

    #[tokio::test]
    async fn background_task_working_knowledge_hints_and_recovery_nudges() {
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
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                ..crate::config::ToolKnowledgeConfig::default()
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
                collection: Some("image_gen".into()),
                content: Some(
                    "Flux Krea2 Turbo requires cfg=1.0 and 4 to 8 steps in ComfyUI.".into(),
                ),
                title: Some("Krea2 Turbo Defaults".into()),
                ..Default::default()
            },
            &kb_ctx,
        )
        .await
        .unwrap();

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        // 1. Background failure with `include_in_context = true` attaches error hint & arms recovery.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-1".into(),
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [sunset]".into(),
                output: Err("ComfyUI rejected flux-krea2 workflow due to bad cfg".into()),
                include_in_context: true,
            })
            .await;
        let err_msg = &engine.session.messages.last().unwrap().content;
        assert!(
            err_msg.contains("[Working knowledge match for `image_gen`]"),
            "expected knowledge match on async failure, got:\n{err_msg}"
        );
        assert!(err_msg.contains("Krea2 Turbo Defaults"));
        assert!(engine.session.errored_knowledge_tools.contains("image_gen"));

        // 2. Active background job suppresses premature recovery on the sync `Queued` handoff.
        let spawner = engine.bg_spawner.clone();
        let (gate_tx, gate_rx) = oneshot::channel::<()>();
        let _bg_id = spawner.spawn(
            BackgroundTaskSpec {
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [retry]".into(),
                include_in_context: true,
                external_key: None,
                quiet_on_success: false,
            },
            move |_| async move {
                let _ = gate_rx.await;
                Ok("Generated 1 image(s)".into())
            },
        );
        assert!(engine.has_pending_bg_task_for_tool("image_gen"));
        let _ = gate_tx.send(());

        // 3. Subsequent async `Ok` completion emits recovery nudge once and clears the flag.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-2".into(),
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [retry]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: true,
            })
            .await;
        let ok_msg = &engine.session.messages.last().unwrap().content;
        assert!(
            ok_msg.contains("`image_gen` recovered after an earlier error"),
            "expected recovery nudge on async success, got:\n{ok_msg}"
        );
        assert!(ok_msg.contains("collection: \"image_gen\""));
        assert!(!engine.session.errored_knowledge_tools.contains("image_gen"));

        // 4. Another async `Ok` does NOT re-emit the nudge.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-3".into(),
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [third]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: true,
            })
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

        // 5. Local-only (`include_in_context = false`) background failure emits no hint and does not arm recovery.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-4".into(),
                session_id: sid,
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [manual]".into(),
                output: Err("ComfyUI rejected flux-krea2 workflow due to bad cfg".into()),
                include_in_context: false,
            })
            .await;
        let local_msg = &engine.session.messages.last().unwrap().content;
        assert!(!local_msg.contains("Working knowledge"));
        assert!(!engine.session.errored_knowledge_tools.contains("image_gen"));
    }

    #[tokio::test]
    async fn background_tool_use_nudge_fires_once_at_threshold_on_async_completion() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = crate::config::Config::default();
        cfg.app.history_dir = tmp.path().join("sessions").to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        cfg.knowledge.db_path = tmp
            .path()
            .join("knowledge.db")
            .to_string_lossy()
            .into_owned();
        cfg.knowledge.tools.insert(
            "image_gen".into(),
            crate::config::ToolKnowledgeConfig {
                collections: vec!["image_gen".into()],
                nudge_on_use: true,
                nudge_on_use_after: 2,
                ..crate::config::ToolKnowledgeConfig::default()
            },
        );

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut engine = CoreEngine::new("test-model".to_string(), cfg, tx).unwrap();
        engine.set_save_session(false);
        let sid = engine.session.id.clone();

        // 1. Local-only (`include_in_context = false`) completion does not advance count or nudge.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-local".into(),
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [manual]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: false,
            })
            .await;
        assert!(engine.session.knowledge_tool_use_counts.is_empty());

        // 2. First in-context success increments count to 1 (< 2): no nudge yet.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-1".into(),
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [first]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: true,
            })
            .await;
        assert_eq!(
            engine.session.knowledge_tool_use_counts.get("image_gen"),
            Some(&1)
        );
        assert!(
            !engine
                .session
                .messages
                .last()
                .unwrap()
                .content
                .contains("Working knowledge:")
        );

        // 3. Second in-context success hits threshold (2) and emits `nudge_on_use` once.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-2".into(),
                session_id: sid.clone(),
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [second]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: true,
            })
            .await;
        let msg2 = &engine.session.messages.last().unwrap().content;
        assert!(
            msg2.contains("if using `image_gen` uncovered"),
            "expected general use nudge on 2nd async completion, got:\n{msg2}"
        );
        assert!(engine.session.nudged_knowledge_tools.contains("image_gen"));

        // 4. Third in-context success does NOT re-emit the nudge.
        engine
            .handle_background_event(BackgroundTaskEvent::Finished {
                id: "bg-3".into(),
                session_id: sid,
                tool_name: "image_gen:txt2img".into(),
                label: "txt2img [third]".into(),
                output: Ok("Generated 1 image(s)".into()),
                include_in_context: true,
            })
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
    }

    #[tokio::test]
    async fn cancel_by_external_key_without_hook_aborts_matching_and_skips_hooks() {
        use std::sync::atomic::AtomicBool;

        let (spawner, mut rx) = BackgroundTaskSpawner::new();
        let hook_fired = Arc::new(AtomicBool::new(false));
        let hook_flag = Arc::clone(&hook_fired);

        let mut spec1 = sample_spec("s1");
        spec1.external_key = Some("comfyui:http://host:8188/ p-1".into());
        let id1 = spawner.spawn_with_cancel(
            spec1,
            Some(cancel_hook(move || async move {
                hook_flag.store(true, Ordering::SeqCst);
            })),
            |_| async move { std::future::pending::<anyhow::Result<String>>().await },
        );

        let mut spec2 = sample_spec("s1");
        spec2.external_key = Some("comfyui:http://host:8188/ p-2".into());
        let id2 = spawner.spawn(spec2, |_| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });

        let id3 = spawner.spawn(sample_spec("s1"), |_| async move {
            std::future::pending::<anyhow::Result<String>>().await
        });

        let cancelled =
            spawner.cancel_by_external_key_without_hook(|k| k == "comfyui:http://host:8188/ p-1");
        assert_eq!(cancelled, vec![id1.clone()]);
        assert_eq!(spawner.active_count(), 2);

        let mut removed_ids = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let BackgroundTaskEvent::Removed { id } = ev {
                removed_ids.push(id);
            }
        }
        assert_eq!(removed_ids, vec![id1]);

        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            !hook_fired.load(Ordering::SeqCst),
            "expected cancel hook not to fire"
        );

        let remaining: Vec<String> = spawner.snapshot().into_iter().map(|t| t.id).collect();
        assert_eq!(remaining, vec![id2, id3]);
        spawner.abort_all();
    }

    #[tokio::test]
    async fn set_external_key_updates_cancellation_matching() {
        let (spawner, _rx) = BackgroundTaskSpawner::new();
        let (updated_tx, updated_rx) = tokio::sync::oneshot::channel();

        let mut spec = sample_spec("s1");
        spec.external_key = Some("comfyui:http://host:8188/ p-1".into());
        let id = spawner.spawn(spec, move |progress| async move {
            progress.set_external_key(Some("comfyui:http://host:8188/ p-2".into()));
            let _ = updated_tx.send(());
            std::future::pending::<anyhow::Result<String>>().await
        });

        updated_rx.await.unwrap();

        // Stale key no longer matches.
        assert!(
            spawner
                .cancel_by_external_key_without_hook(|k| k == "comfyui:http://host:8188/ p-1")
                .is_empty()
        );
        assert_eq!(spawner.active_count(), 1);

        // Updated key cancels the running task.
        assert_eq!(
            spawner.cancel_by_external_key_without_hook(|k| k == "comfyui:http://host:8188/ p-2"),
            vec![id]
        );
        assert_eq!(spawner.active_count(), 0);
    }

    #[tokio::test]
    async fn quiet_on_success_emits_removed_for_ok_and_finished_for_err() {
        let (spawner, mut rx) = BackgroundTaskSpawner::new();

        let mut ok_spec = sample_spec("s1");
        ok_spec.tool_name = "tts:speak".into();
        ok_spec.include_in_context = false;
        ok_spec.quiet_on_success = true;
        let ok_id = spawner.spawn(ok_spec, |_| async move { Ok("played".into()) });

        let ev_started = rx.recv().await.expect("expected Started");
        assert!(matches!(ev_started, BackgroundTaskEvent::Started { ref id } if id == &ok_id));
        let ev_done = rx
            .recv()
            .await
            .expect("expected FinishedQuiet for quiet success");
        assert!(matches!(
            ev_done,
            BackgroundTaskEvent::FinishedQuiet {
                ref id,
                ref output,
                ..
            } if id == &ok_id && output == "played"
        ));
        assert_eq!(spawner.active_count(), 0);

        let mut err_spec = sample_spec("s1");
        err_spec.tool_name = "tts:speak".into();
        err_spec.include_in_context = false;
        err_spec.quiet_on_success = true;
        let err_id = spawner.spawn(err_spec, |_| async move { anyhow::bail!("audio failed") });

        let ev_started2 = rx.recv().await.expect("expected Started");
        assert!(matches!(ev_started2, BackgroundTaskEvent::Started { ref id } if id == &err_id));
        let ev_done2 = rx.recv().await.expect("expected Finished for error");
        assert!(matches!(
            ev_done2,
            BackgroundTaskEvent::Finished {
                ref id,
                output: Err(ref msg),
                ..
            } if id == &err_id && msg.contains("audio failed")
        ));
        assert_eq!(spawner.active_count(), 0);
    }
}
