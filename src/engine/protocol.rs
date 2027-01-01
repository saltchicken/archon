use super::BackgroundTaskSnapshot;
use crate::{
    attachments::ImageAttachment,
    audio_registry::AudioAttachment,
    config::Memory,
    file_registry::FileAttachment,
    session::{ChatMessage, PinnedPage, SessionSummary, ThoughtPart},
    skills::SkillDefinition,
    tools::{SessionToolState, ToolCall, ToolExecutionOutput, browser::CaptureMode},
    video_registry::VideoAttachment,
};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionToolsAction {
    List,
    Update {
        add: Vec<String>,
        remove: Vec<String>,
    },
    Reset,
}

/// Session-scoped `/knowledge` management actions (runtime-only; not persisted
/// to `config.toml`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionKnowledgeAction {
    /// Display working-knowledge status, bound tools, active skill collections,
    /// and indexed collections from `knowledge.db`.
    Status,
    /// Toggle the master `knowledge.tool_knowledge` switch for this session.
    SetMaster(bool),
    /// Enable (`+<tool>[=<col1,col2>]`) and/or disable (`-<tool>`) per-tool
    /// working knowledge bindings for this session.
    UpdateTools {
        enable: Vec<(String, Vec<String>)>,
        disable: Vec<String>,
    },
    /// Refresh the `<knowledge>` collection catalog snapshot from `knowledge.db`.
    Reload,
    /// Restore `config.knowledge` back to the loaded config defaults.
    Reset,
}

#[derive(Debug, Clone)]
pub enum ToolExecSource {
    Model {
        tool_name: String,
        summary: String,
        arguments: serde_json::Value,
    },
    ManualShell {
        command: String,
        include_in_context: bool,
    },
    ManualTool {
        tool_name: String,
        summary: String,
        arguments: serde_json::Value,
        include_in_context: bool,
    },
}

impl ToolExecSource {
    pub fn include_in_context(&self) -> bool {
        match self {
            Self::Model { .. } => true,
            Self::ManualShell {
                include_in_context, ..
            }
            | Self::ManualTool {
                include_in_context, ..
            } => *include_in_context,
        }
    }
}

/// Skill-related state for a turn. All fields are `None`/empty when no
/// skill is active.
#[derive(Debug, Clone, Default)]
pub struct SkillState {
    pub name: Option<String>,
    pub args: Option<String>,
    pub raw_args: Option<String>,
    pub inputs: BTreeMap<String, serde_json::Value>,
}

impl SkillState {
    pub fn is_active(&self) -> bool {
        self.name.is_some()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug, Clone)]
pub struct TurnConfig {
    pub system_prompt: String,
    pub num_ctx: u32,
    pub enable_tools: bool,
    pub skill: SkillState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncatedToolAction {
    ProceedTruncated,
    ProceedFull,
    CondenseTruncated,
    CondenseFull,
    Discard,
}

/// Where a Markdown plan to import comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanSource {
    /// A file on disk (absolute, or relative to the workspace root).
    File(PathBuf),
    /// The current system clipboard text.
    Clipboard,
}

/// Source target for [`EngineCommand::SaveMedia`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SaveMediaTarget {
    ImageHandle(u64),
    VideoHandle(u64),
    AudioHandle(u64),
    /// Direct local media file path (e.g. from right-clicking an inline preview).
    Path {
        path: PathBuf,
        kind: Option<crate::external_files::MediaFileKind>,
    },
}

#[derive(Debug)]
pub enum EngineCommand {
    PasteClipboard,
    ImportFile(PathBuf),
    /// Import a Markdown plan (from a file or the clipboard) into the current session's plan.
    ImportPlan {
        source: PlanSource,
        replace: bool,
    },
    ClearImages,
    /// Toggle whether session image `#id` is queued in the prompt attachment tray.
    ToggleImageQueued(u64),
    /// Toggle whether session image `#id` is pinned (pixels stay hydrated across turns).
    ToggleImagePinned(u64),
    /// Remove a single image `#id` from the session registry.
    RemoveImage(u64),
    /// Toggle whether session video `v#id` is queued in the prompt attachment tray.
    ToggleVideoQueued(u64),
    /// Remove a single video `v#id` from the session registry.
    RemoveVideo(u64),
    /// Toggle whether session audio `a#id` is queued in the prompt attachment tray.
    ToggleAudioQueued(u64),
    /// Remove a single audio `a#id` from the session registry.
    RemoveAudio(u64),
    /// Copy a tracked or inline media file into the persistent media output
    /// directory (`app.media_save_dir`, defaulting to `~/.local/share/archon/output`).
    SaveMedia {
        target: SaveMediaTarget,
        custom_name: Option<String>,
        from_modal: bool,
    },
    /// Toggle inline content pinning (`ref` ↔ `inline`) for attached file `f#id`.
    ToggleFileInline(u64),
    /// Remove a single attached file (`is_dir = false`) or directory (`is_dir = true`).
    RemoveFile {
        id: u64,
        is_dir: bool,
    },
    SendPrompt {
        prompt: String,
        turn: TurnConfig,
    },
    CancelStream,
    ResolveTool {
        approved: bool,
        always_approve: bool,
        feedback: String,
        turn: TurnConfig,
    },
    ResolveTruncatedTool {
        action: TruncatedToolAction,
        guide_prompt: String,
        turn: TurnConfig,
    },
    LoadSession(String),
    ForkSession(usize),
    RenameSession(String),
    TogglePinSession(Option<String>),
    DeleteSession(String),
    RefreshSessions,
    /// Persist a submitted prompt in the shared cross-session prompt history.
    RecordPromptHistory(String),
    /// Re-read the shared cross-session prompt history from SQLite.
    RefreshPromptHistory,
    ResetChat,
    CompactChat {
        skill: Option<String>,
        instructions: Option<String>,
    },
    SwitchModel {
        model: String,
        num_ctx: u32,
        max_tool_output_size: usize,
    },
    ChangeDir(String),
    SetMemory(Memory),
    /// Toggle blanket auto-approval of all tool calls (except interactive
    /// `ask_user`) for the current session. Runtime-only; not persisted to disk.
    SetAutoApproveAll(bool),
    RunShellCommand {
        command: String,
        include_in_context: bool,
    },
    RunManualTool {
        raw_input: String,
        include_in_context: bool,
    },
    ManageSessionTools(SessionToolsAction),
    /// Inspect or adjust per-tool working knowledge bindings for the current session (`/knowledge`).
    ManageKnowledge(SessionKnowledgeAction),
    PinPage {
        url: Option<String>,
        tab_id: Option<String>,
        mode: Option<CaptureMode>,
        selector: Option<String>,
    },
    UnpinPage(Option<String>),
    ListPinnedPages,
    /// List active engine-managed background tasks in chat (local-only).
    ListBackgroundTasks,
    /// Cancel one background task by ID (`Some(id)`) or all active background
    /// tasks (`None`).
    CancelBackgroundTask(Option<String>),
    /// Toggle `preserve_on_compact` on the message at the given index.
    TogglePreserveOnCompact(usize),
}

/// Lightweight projection of a task in the active session plan for UI/CLI display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanTaskItem {
    pub id: i64,
    pub title: String,
    pub notes: String,
}

impl From<crate::tools::tasks::TaskRow> for PlanTaskItem {
    fn from(row: crate::tools::tasks::TaskRow) -> Self {
        Self {
            id: row.id,
            title: row.title,
            notes: row.notes,
        }
    }
}

/// What mutated or surfaced the session plan in [`EngineEvent::PlanUpdated`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanUpdateKind {
    Imported {
        source: String,
        replaced: bool,
        imported_count: usize,
    },
    Added {
        ids: Vec<i64>,
    },
    Updated {
        id: i64,
    },
    Removed {
        id: i64,
        title: String,
    },
    Cleared {
        removed: Vec<(i64, String)>,
    },
    Listed,
    Seeded,
    Loaded,
}

#[derive(Debug, Clone)]
pub enum EngineEvent {
    AttachmentsUpdated(Vec<ImageAttachment>),
    VideosUpdated(Vec<VideoAttachment>),
    AudiosUpdated(Vec<AudioAttachment>),
    FilesUpdated(Vec<FileAttachment>),
    ChatUpdated {
        session_id: String,
        session_title: String,
        is_fork: bool,
        is_pinned: bool,
        messages: Vec<ChatMessage>,
        queued_messages: Vec<ChatMessage>,
        num_ctx: u32,
    },
    QueuedInterjectionsUpdated(Vec<ChatMessage>),
    StreamStarted,
    StreamThoughtChunk(String),
    StreamChunk(String),
    StreamDone {
        prompt_tokens: u64,
        eval_tokens: u64,
        tool_calls: Vec<ToolCall>,
        thoughts: Vec<ThoughtPart>,
    },
    StreamError(String),
    Error(String),
    /// A workflow step is about to start (progress feedback).
    WorkflowStep {
        name: String,
        label: String,
        skill: String,
        index: usize,
        total: usize,
        iteration: usize,
    },
    /// A workflow finished all of its steps successfully.
    WorkflowCompleted {
        name: String,
        iterations: usize,
    },
    /// A workflow stopped early (gate failed with no loop target, max iterations
    /// reached, or a step could not start).
    WorkflowFailed {
        name: String,
        reason: String,
    },
    ToolStarted {
        summary: String,
        label: Option<String>,
    },
    /// Emitted when a model-initiated tool call is actually dispatched for
    /// execution (after approval, if any). Used by the UI to append allowlisted
    /// calls to the session's in-memory prompt history.
    ModelToolExecuted(ToolCall),
    ToolCompleted,
    ToolExecFinished(ToolExecSource, ToolExecutionOutput),
    HookCompleted {
        tool_name: String,
        summary: String,
        output: String,
        truncated: bool,
        after_turn: bool,
    },
    HooksFinished {
        after_turn: bool,
    },
    ToolApprovalRequested {
        formatted_preview: String,
        index: usize,
        total: usize,
    },
    TruncatedToolResolutionRequested {
        tool_name: String,
        summary: String,
        preview: String,
        raw_bytes: usize,
        max_size: usize,
        full_cap_bytes: usize,
        index: usize,
        total: usize,
    },
    ToolCondensed(Result<String, String>),
    ChatCompacted {
        res: Result<String, String>,
        prompt_tokens: u64,
        eval_tokens: u64,
    },
    TokenUsageUpdated {
        tokens: u64,
        is_estimate: bool,
        /// Cumulative input tokens consumed this session (all model calls).
        session_input_tokens: u64,
        /// Cumulative output tokens consumed this session (all model calls).
        session_output_tokens: u64,
    },
    SessionsListed(Vec<SessionSummary>),
    PromptHistoryLoaded(Vec<String>),
    SkillsUpdated(Vec<SkillDefinition>),
    MemoryUpdated(Memory),
    ModelConfigUpdated {
        model: String,
        num_ctx: u32,
        max_tool_output_size: usize,
    },
    CwdChanged(String),
    SessionToolsUpdated(SessionToolState),
    PinnedPagesUpdated(Vec<PinnedPage>),
    /// Targeted update: a message's `preserve_on_compact` flag was toggled.
    MessagePreserveUpdated {
        msg_idx: usize,
        preserve_on_compact: bool,
    },
    /// Session plan was imported, loaded, seeded, inspected, or modified.
    PlanUpdated {
        kind: PlanUpdateKind,
        tasks: Vec<PlanTaskItem>,
    },
    /// Snapshot of currently running engine-managed background tool tasks.
    /// Emitted whenever a task starts, reports progress, finishes, or is
    /// cancelled/aborted; empty when no background tasks are active.
    BackgroundTasksUpdated(Vec<BackgroundTaskSnapshot>),
    /// Result of an async [`EngineCommand::SaveMedia`] operation.
    MediaSaved {
        label: String,
        result: Result<crate::media_save::SaveMediaResult, String>,
        from_modal: bool,
    },
}
