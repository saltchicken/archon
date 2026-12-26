//! Wire protocol for the web frontend.
//!
//! Provides serde-tagged `WireCommand` / `WireEvent` enums that mirror the
//! engine's `EngineCommand` / `EngineEvent`, plus lightweight wire structs for
//! types that don't derive `Serialize`/`Deserialize` in the core crate.

use crate::{
    attachments::ImageAttachment,
    config::{Config, Memory, MemoryScope, ModelPreset},
    engine::{
        BackgroundTaskSnapshot,
        protocol::{
            EngineCommand, EngineEvent, PlanSource, PlanTaskItem, PlanUpdateKind,
            SessionKnowledgeAction, SessionToolsAction, SkillState, ToolExecSource,
            TruncatedToolAction, TurnConfig,
        },
    },
    session::{ChatMessage, PinnedPage, SessionSummary, ThoughtPart},
    skills::SkillDefinition,
    tools::{SessionToolState, ToolCall, ToolExecutionOutput, browser::CaptureMode},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ─────────────────────────────────────────────────────────────────────────────
// Wire structs for non-serializable core types
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireMemory {
    pub enabled: bool,
    pub items: Vec<String>,
}

impl From<&Memory> for WireMemory {
    fn from(m: &Memory) -> Self {
        Self {
            enabled: m.enabled,
            items: m.items.clone(),
        }
    }
}

impl From<WireMemory> for Memory {
    fn from(w: WireMemory) -> Self {
        Self {
            enabled: w.enabled,
            items: w.items,
        }
    }
}

/// Sanitized config projection for the web frontend. Excludes API keys and
/// other credentials that would be visible in browser DevTools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    pub models: Vec<ModelPreset>,
}

impl From<&Config> for WireConfig {
    fn from(c: &Config) -> Self {
        Self {
            workspace: c.workspace.clone(),
            models: c.models.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSessionSummary {
    pub id: String,
    pub title: String,
    pub messages: usize,
    pub pinned: bool,
}

impl From<&SessionSummary> for WireSessionSummary {
    fn from(s: &SessionSummary) -> Self {
        Self {
            id: s.id.clone(),
            title: s.title.clone(),
            messages: s.messages,
            pinned: s.pinned,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSkillDefinition {
    pub name: String,
    pub description: String,
    pub command: String,
    pub extends: Vec<String>,
    pub is_abstract: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub tools: Vec<String>,
    pub excluded_tools: Vec<String>,
    pub tools_restricted: bool,
    pub auto_approve: Vec<String>,
    pub excluded_auto_approve: Vec<String>,
    pub hooks: Vec<crate::skills::SkillHook>,
    pub args: Vec<crate::skills::SkillArgDef>,
    pub steps: Vec<crate::skills::SkillStep>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir_path: Option<String>,
    pub inherited_dirs: Vec<String>,
    pub resolution_errors: Vec<String>,
}

impl From<&SkillDefinition> for WireSkillDefinition {
    fn from(s: &SkillDefinition) -> Self {
        Self {
            name: s.name.clone(),
            description: s.description.clone(),
            command: s.command.clone(),
            extends: s.extends.clone(),
            is_abstract: s.is_abstract,
            model: s.model.clone(),
            tools: s.tools.clone(),
            excluded_tools: s.excluded_tools.clone(),
            tools_restricted: s.tools_restricted,
            auto_approve: s.auto_approve.clone(),
            excluded_auto_approve: s.excluded_auto_approve.clone(),
            hooks: s.hooks.clone(),
            args: s.args.clone(),
            steps: s.steps.clone(),
            max_iterations: s.max_iterations,
            prompt: s.prompt.clone(),
            dir_path: s
                .dir_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            inherited_dirs: s
                .inherited_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            resolution_errors: s.resolution_errors.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireImageAttachment {
    pub path: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub size_kb: u64,
}

impl From<&ImageAttachment> for WireImageAttachment {
    fn from(a: &ImageAttachment) -> Self {
        Self {
            path: a.path.to_string_lossy().into_owned(),
            name: a.name.clone(),
            width: a.dimensions.0,
            height: a.dimensions.1,
            size_kb: a.size_kb,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WireToolExecSource {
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

impl From<&ToolExecSource> for WireToolExecSource {
    fn from(s: &ToolExecSource) -> Self {
        match s {
            ToolExecSource::Model {
                tool_name,
                summary,
                arguments,
            } => Self::Model {
                tool_name: tool_name.clone(),
                summary: summary.clone(),
                arguments: arguments.clone(),
            },
            ToolExecSource::ManualShell {
                command,
                include_in_context,
            } => Self::ManualShell {
                command: command.clone(),
                include_in_context: *include_in_context,
            },
            ToolExecSource::ManualTool {
                tool_name,
                summary,
                arguments,
                include_in_context,
            } => Self::ManualTool {
                tool_name: tool_name.clone(),
                summary: summary.clone(),
                arguments: arguments.clone(),
                include_in_context: *include_in_context,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireToolExecutionOutput {
    pub truncated_output: String,
    pub full_output: String,
    pub raw_bytes: usize,
    pub truncated: bool,
    pub is_error: bool,
}

impl From<&ToolExecutionOutput> for WireToolExecutionOutput {
    fn from(o: &ToolExecutionOutput) -> Self {
        Self {
            truncated_output: o.truncated_output.clone(),
            full_output: o.full_output.clone(),
            raw_bytes: o.raw_bytes,
            truncated: o.truncated,
            is_error: o.is_error,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSessionToolState {
    pub loaded: Vec<String>,
    pub force_enabled: Vec<String>,
    pub force_disabled: Vec<String>,
}

impl From<&SessionToolState> for WireSessionToolState {
    fn from(s: &SessionToolState) -> Self {
        Self {
            loaded: s.loaded.clone(),
            force_enabled: s.force_enabled.clone(),
            force_disabled: s.force_disabled.clone(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireSkillState {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_args: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, serde_json::Value>,
}

impl From<&SkillState> for WireSkillState {
    fn from(s: &SkillState) -> Self {
        Self {
            name: s.name.clone(),
            args: s.args.clone(),
            raw_args: s.raw_args.clone(),
            inputs: s.inputs.clone(),
        }
    }
}

impl From<WireSkillState> for SkillState {
    fn from(w: WireSkillState) -> Self {
        Self {
            name: w.name,
            args: w.args,
            raw_args: w.raw_args,
            inputs: w.inputs,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireTurnConfig {
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub num_ctx: u32,
    #[serde(default = "default_true")]
    pub enable_tools: bool,
    #[serde(default)]
    pub skill: WireSkillState,
}

const fn default_true() -> bool {
    true
}

impl From<&TurnConfig> for WireTurnConfig {
    fn from(t: &TurnConfig) -> Self {
        Self {
            system_prompt: t.system_prompt.clone(),
            num_ctx: t.num_ctx,
            enable_tools: t.enable_tools,
            skill: WireSkillState::from(&t.skill),
        }
    }
}

impl From<WireTurnConfig> for TurnConfig {
    fn from(w: WireTurnConfig) -> Self {
        Self {
            system_prompt: w.system_prompt,
            num_ctx: w.num_ctx,
            enable_tools: w.enable_tools,
            skill: w.skill.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireTruncatedToolAction {
    ProceedTruncated,
    ProceedFull,
    CondenseTruncated,
    CondenseFull,
    Discard,
}

impl From<WireTruncatedToolAction> for TruncatedToolAction {
    fn from(w: WireTruncatedToolAction) -> Self {
        match w {
            WireTruncatedToolAction::ProceedTruncated => Self::ProceedTruncated,
            WireTruncatedToolAction::ProceedFull => Self::ProceedFull,
            WireTruncatedToolAction::CondenseTruncated => Self::CondenseTruncated,
            WireTruncatedToolAction::CondenseFull => Self::CondenseFull,
            WireTruncatedToolAction::Discard => Self::Discard,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WirePlanSource {
    File { path: String },
    Clipboard,
}

impl From<WirePlanSource> for PlanSource {
    fn from(w: WirePlanSource) -> Self {
        match w {
            WirePlanSource::File { path } => Self::File(path.into()),
            WirePlanSource::Clipboard => Self::Clipboard,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum WireSessionToolsAction {
    List,
    Update {
        add: Vec<String>,
        remove: Vec<String>,
    },
    Reset,
}

impl From<WireSessionToolsAction> for SessionToolsAction {
    fn from(w: WireSessionToolsAction) -> Self {
        match w {
            WireSessionToolsAction::List => Self::List,
            WireSessionToolsAction::Update { add, remove } => Self::Update { add, remove },
            WireSessionToolsAction::Reset => Self::Reset,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireKnowledgeToolBinding {
    pub tool: String,
    #[serde(default)]
    pub collections: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum WireSessionKnowledgeAction {
    Status,
    SetMaster {
        enabled: bool,
    },
    UpdateTools {
        #[serde(default)]
        enable: Vec<WireKnowledgeToolBinding>,
        #[serde(default)]
        disable: Vec<String>,
    },
    Reload,
    Reset,
}

impl From<WireSessionKnowledgeAction> for SessionKnowledgeAction {
    fn from(w: WireSessionKnowledgeAction) -> Self {
        match w {
            WireSessionKnowledgeAction::Status => Self::Status,
            WireSessionKnowledgeAction::SetMaster { enabled } => Self::SetMaster(enabled),
            WireSessionKnowledgeAction::UpdateTools { enable, disable } => Self::UpdateTools {
                enable: enable
                    .into_iter()
                    .map(|b| (b.tool, b.collections))
                    .collect(),
                disable,
            },
            WireSessionKnowledgeAction::Reload => Self::Reload,
            WireSessionKnowledgeAction::Reset => Self::Reset,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WirePlanUpdateKind {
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

impl From<&PlanUpdateKind> for WirePlanUpdateKind {
    fn from(k: &PlanUpdateKind) -> Self {
        match k {
            PlanUpdateKind::Imported {
                source,
                replaced,
                imported_count,
            } => Self::Imported {
                source: source.clone(),
                replaced: *replaced,
                imported_count: *imported_count,
            },
            PlanUpdateKind::Added { ids } => Self::Added { ids: ids.clone() },
            PlanUpdateKind::Updated { id } => Self::Updated { id: *id },
            PlanUpdateKind::Removed { id, title } => Self::Removed {
                id: *id,
                title: title.clone(),
            },
            PlanUpdateKind::Cleared { removed } => Self::Cleared {
                removed: removed.clone(),
            },
            PlanUpdateKind::Listed => Self::Listed,
            PlanUpdateKind::Seeded => Self::Seeded,
            PlanUpdateKind::Loaded => Self::Loaded,
        }
    }
}

/// Lightweight projection of a task in the active session plan for UI/CLI display.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WirePlanTaskItem {
    pub id: i64,
    pub title: String,
    pub notes: String,
}

impl From<&PlanTaskItem> for WirePlanTaskItem {
    fn from(t: &PlanTaskItem) -> Self {
        Self {
            id: t.id,
            title: t.title.clone(),
            notes: t.notes.clone(),
        }
    }
}

/// Serializes a `Result<String, String>` for the wire.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireResult {
    pub ok: bool,
    pub value: String,
}

impl From<Result<String, String>> for WireResult {
    fn from(r: Result<String, String>) -> Self {
        match r {
            Ok(v) => Self { ok: true, value: v },
            Err(e) => Self {
                ok: false,
                value: e,
            },
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WireCommand — client → server
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireCommand {
    PasteClipboard,
    ImportFile {
        path: String,
    },
    ImportPlan {
        source: WirePlanSource,
        replace: bool,
    },
    ClearImages,
    SendPrompt {
        prompt: String,
        turn: WireTurnConfig,
    },
    CancelStream,
    ResolveTool {
        approved: bool,
        always_approve: bool,
        feedback: String,
        turn: WireTurnConfig,
    },
    ResolveTruncatedTool {
        action: WireTruncatedToolAction,
        guide_prompt: String,
        turn: WireTurnConfig,
    },
    LoadSession {
        id: String,
    },
    ForkSession {
        index: usize,
    },
    RenameSession {
        title: String,
    },
    TogglePinSession {
        id: Option<String>,
    },
    DeleteSession {
        id: String,
    },
    RefreshSessions,
    ResetChat,
    CompactChat {
        skill: Option<String>,
        instructions: Option<String>,
    },
    SwitchModel {
        model: String,
        #[serde(default)]
        num_ctx: u32,
        #[serde(default)]
        max_tool_output_size: usize,
    },
    SwitchWorkspace {
        path: String,
    },
    SetTurnConfig {
        config: WireTurnConfig,
    },
    SetMemory {
        scope: MemoryScope,
        memory: WireMemory,
    },
    SetAutoApproveAll {
        value: bool,
    },
    RunShellCommand {
        command: String,
        include_in_context: bool,
    },
    RunManualTool {
        raw_input: String,
        include_in_context: bool,
    },
    ManageSessionTools {
        action: WireSessionToolsAction,
    },
    ManageKnowledge {
        action: WireSessionKnowledgeAction,
    },
    PinPage {
        url: Option<String>,
        tab_id: Option<String>,
        mode: Option<String>,
        selector: Option<String>,
    },
    UnpinPage {
        id: Option<String>,
    },
    ListPinnedPages,
    ListBackgroundTasks,
    CancelBackgroundTask {
        #[serde(default)]
        id: Option<String>,
    },
    TogglePreserveOnCompact {
        index: usize,
    },
}

impl WireCommand {
    /// Convert a wire command into the engine's internal command type.
    pub fn to_engine_command(self) -> EngineCommand {
        match self {
            Self::PasteClipboard => EngineCommand::PasteClipboard,
            Self::ImportFile { path } => EngineCommand::ImportFile(path.into()),
            Self::ImportPlan { source, replace } => EngineCommand::ImportPlan {
                source: source.into(),
                replace,
            },
            Self::ClearImages => EngineCommand::ClearImages,
            Self::SendPrompt { prompt, turn } => EngineCommand::SendPrompt {
                prompt,
                turn: turn.into(),
            },
            Self::CancelStream => EngineCommand::CancelStream,
            Self::ResolveTool {
                approved,
                always_approve,
                feedback,
                turn,
            } => EngineCommand::ResolveTool {
                approved,
                always_approve,
                feedback,
                turn: turn.into(),
            },
            Self::ResolveTruncatedTool {
                action,
                guide_prompt,
                turn,
            } => EngineCommand::ResolveTruncatedTool {
                action: action.into(),
                guide_prompt,
                turn: turn.into(),
            },
            Self::LoadSession { id } => EngineCommand::LoadSession(id),
            Self::ForkSession { index } => EngineCommand::ForkSession(index),
            Self::RenameSession { title } => EngineCommand::RenameSession(title),
            Self::TogglePinSession { id } => EngineCommand::TogglePinSession(id),
            Self::DeleteSession { id } => EngineCommand::DeleteSession(id),
            Self::RefreshSessions => EngineCommand::RefreshSessions,
            Self::ResetChat => EngineCommand::ResetChat,
            Self::CompactChat {
                skill,
                instructions,
            } => EngineCommand::CompactChat {
                skill,
                instructions,
            },
            Self::SwitchModel {
                model,
                num_ctx,
                max_tool_output_size,
            } => EngineCommand::SwitchModel {
                model,
                num_ctx,
                max_tool_output_size,
            },
            Self::SwitchWorkspace { path } => EngineCommand::SwitchWorkspace(path),
            Self::SetTurnConfig { config } => EngineCommand::SetTurnConfig(config.into()),
            Self::SetMemory { scope, memory } => EngineCommand::SetMemory {
                scope,
                memory: memory.into(),
            },
            Self::SetAutoApproveAll { value } => EngineCommand::SetAutoApproveAll(value),
            Self::RunShellCommand {
                command,
                include_in_context,
            } => EngineCommand::RunShellCommand {
                command,
                include_in_context,
            },
            Self::RunManualTool {
                raw_input,
                include_in_context,
            } => EngineCommand::RunManualTool {
                raw_input,
                include_in_context,
            },
            Self::ManageSessionTools { action } => EngineCommand::ManageSessionTools(action.into()),
            Self::ManageKnowledge { action } => EngineCommand::ManageKnowledge(action.into()),
            Self::PinPage {
                url,
                tab_id,
                mode,
                selector,
            } => EngineCommand::PinPage {
                url,
                tab_id,
                mode: mode.and_then(|m| match m.as_str() {
                    "auto" => Some(CaptureMode::Auto),
                    "selection" => Some(CaptureMode::Selection),
                    "article" => Some(CaptureMode::Article),
                    "full" => Some(CaptureMode::Full),
                    other => {
                        tracing::warn!("Unknown PinPage mode '{other}', defaulting to auto");
                        None
                    }
                }),
                selector,
            },
            Self::UnpinPage { id } => EngineCommand::UnpinPage(id),
            Self::ListPinnedPages => EngineCommand::ListPinnedPages,
            Self::ListBackgroundTasks => EngineCommand::ListBackgroundTasks,
            Self::CancelBackgroundTask { id } => EngineCommand::CancelBackgroundTask(id),
            Self::TogglePreserveOnCompact { index } => {
                EngineCommand::TogglePreserveOnCompact(index)
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WireEvent — server → client
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireBackgroundTask {
    pub id: String,
    pub session_id: String,
    pub tool_name: String,
    pub label: String,
    pub status: String,
    pub elapsed_secs: u64,
}

impl From<&BackgroundTaskSnapshot> for WireBackgroundTask {
    fn from(s: &BackgroundTaskSnapshot) -> Self {
        Self {
            id: s.id.clone(),
            session_id: s.session_id.clone(),
            tool_name: s.tool_name.clone(),
            label: s.label.clone(),
            status: s.status.clone(),
            elapsed_secs: s.elapsed_secs,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireEvent {
    AttachmentsUpdated {
        attachments: Vec<WireImageAttachment>,
    },
    ChatUpdated {
        session_id: String,
        session_title: String,
        is_fork: bool,
        is_pinned: bool,
        messages: Vec<ChatMessage>,
        queued_messages: Vec<ChatMessage>,
        num_ctx: u32,
        system_prompt: String,
    },
    QueuedInterjectionsUpdated {
        messages: Vec<ChatMessage>,
    },
    StreamStarted,
    StreamThoughtChunk {
        text: String,
    },
    StreamChunk {
        text: String,
    },
    StreamDone {
        prompt_tokens: u64,
        eval_tokens: u64,
        tool_calls: Vec<ToolCall>,
        thoughts: Vec<ThoughtPart>,
    },
    StreamError {
        message: String,
    },
    Error {
        message: String,
    },
    WorkflowStep {
        name: String,
        label: String,
        skill: String,
        index: usize,
        total: usize,
        iteration: usize,
    },
    WorkflowCompleted {
        name: String,
        iterations: usize,
    },
    WorkflowFailed {
        name: String,
        reason: String,
    },
    ToolStarted {
        summary: String,
        label: Option<String>,
        index: usize,
        total: usize,
    },
    ToolCompleted,
    ToolExecFinished {
        source: WireToolExecSource,
        output: WireToolExecutionOutput,
    },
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
    ToolCondensed {
        result: WireResult,
    },
    ChatCompacted {
        res: WireResult,
        prompt_tokens: u64,
        eval_tokens: u64,
    },
    TokenUsageUpdated {
        tokens: u64,
        is_estimate: bool,
        session_input_tokens: u64,
        session_output_tokens: u64,
    },
    SessionsListed {
        sessions: Vec<WireSessionSummary>,
    },
    SkillsUpdated {
        skills: Vec<WireSkillDefinition>,
    },
    MemoryUpdated {
        global_memory: WireMemory,
        workspace_memory: WireMemory,
    },
    ModelConfigUpdated {
        model: String,
        num_ctx: u32,
        max_tool_output_size: usize,
    },
    WorkspaceSwitched {
        config: WireConfig,
        model: String,
        num_ctx: u32,
        max_tool_output_size: usize,
    },
    SessionToolsUpdated {
        state: WireSessionToolState,
    },
    PinnedPagesUpdated {
        pages: Vec<PinnedPage>,
    },
    MessagePreserveUpdated {
        msg_idx: usize,
        preserve_on_compact: bool,
    },
    PlanUpdated {
        kind: WirePlanUpdateKind,
        tasks: Vec<WirePlanTaskItem>,
    },
    BackgroundTasksUpdated {
        tasks: Vec<WireBackgroundTask>,
    },
}

impl From<EngineEvent> for WireEvent {
    fn from(e: EngineEvent) -> Self {
        match e {
            EngineEvent::AttachmentsUpdated(attachments) => Self::AttachmentsUpdated {
                attachments: attachments.iter().map(WireImageAttachment::from).collect(),
            },
            EngineEvent::ChatUpdated {
                session_id,
                session_title,
                is_fork,
                is_pinned,
                messages,
                queued_messages,
                num_ctx,
                system_prompt,
            } => Self::ChatUpdated {
                session_id,
                session_title,
                is_fork,
                is_pinned,
                messages,
                queued_messages,
                num_ctx,
                system_prompt,
            },
            EngineEvent::QueuedInterjectionsUpdated(messages) => {
                Self::QueuedInterjectionsUpdated { messages }
            }
            EngineEvent::StreamStarted => Self::StreamStarted,
            EngineEvent::StreamThoughtChunk(text) => Self::StreamThoughtChunk { text },
            EngineEvent::StreamChunk(text) => Self::StreamChunk { text },
            EngineEvent::StreamDone {
                prompt_tokens,
                eval_tokens,
                tool_calls,
                thoughts,
            } => Self::StreamDone {
                prompt_tokens,
                eval_tokens,
                tool_calls,
                thoughts,
            },
            EngineEvent::StreamError(message) => Self::StreamError { message },
            EngineEvent::Error(message) => Self::Error { message },
            EngineEvent::WorkflowStep {
                name,
                label,
                skill,
                index,
                total,
                iteration,
            } => Self::WorkflowStep {
                name,
                label,
                skill,
                index,
                total,
                iteration,
            },
            EngineEvent::WorkflowCompleted { name, iterations } => {
                Self::WorkflowCompleted { name, iterations }
            }
            EngineEvent::WorkflowFailed { name, reason } => Self::WorkflowFailed { name, reason },
            EngineEvent::ToolStarted {
                summary,
                label,
                index,
                total,
            } => Self::ToolStarted {
                summary,
                label,
                index,
                total,
            },
            EngineEvent::ToolCompleted => Self::ToolCompleted,
            EngineEvent::ToolExecFinished(source, output) => Self::ToolExecFinished {
                source: WireToolExecSource::from(&source),
                output: WireToolExecutionOutput::from(&output),
            },
            EngineEvent::HookCompleted {
                tool_name,
                summary,
                output,
                truncated,
                after_turn,
            } => Self::HookCompleted {
                tool_name,
                summary,
                output,
                truncated,
                after_turn,
            },
            EngineEvent::HooksFinished { after_turn } => Self::HooksFinished { after_turn },
            EngineEvent::ToolApprovalRequested {
                formatted_preview,
                index,
                total,
            } => Self::ToolApprovalRequested {
                formatted_preview,
                index,
                total,
            },
            EngineEvent::TruncatedToolResolutionRequested {
                tool_name,
                summary,
                preview,
                raw_bytes,
                max_size,
                full_cap_bytes,
                index,
                total,
            } => Self::TruncatedToolResolutionRequested {
                tool_name,
                summary,
                preview,
                raw_bytes,
                max_size,
                full_cap_bytes,
                index,
                total,
            },
            EngineEvent::ToolCondensed(result) => Self::ToolCondensed {
                result: WireResult::from(result),
            },
            EngineEvent::ChatCompacted {
                res,
                prompt_tokens,
                eval_tokens,
            } => Self::ChatCompacted {
                res: WireResult::from(res),
                prompt_tokens,
                eval_tokens,
            },
            EngineEvent::TokenUsageUpdated {
                tokens,
                is_estimate,
                session_input_tokens,
                session_output_tokens,
            } => Self::TokenUsageUpdated {
                tokens,
                is_estimate,
                session_input_tokens,
                session_output_tokens,
            },
            EngineEvent::SessionsListed(sessions) => Self::SessionsListed {
                sessions: sessions.iter().map(WireSessionSummary::from).collect(),
            },
            EngineEvent::SkillsUpdated(skills) => Self::SkillsUpdated {
                skills: skills.iter().map(WireSkillDefinition::from).collect(),
            },
            EngineEvent::MemoryUpdated {
                global_memory,
                workspace_memory,
            } => Self::MemoryUpdated {
                global_memory: WireMemory::from(&global_memory),
                workspace_memory: WireMemory::from(&workspace_memory),
            },
            EngineEvent::ModelConfigUpdated {
                model,
                num_ctx,
                max_tool_output_size,
            } => Self::ModelConfigUpdated {
                model,
                num_ctx,
                max_tool_output_size,
            },
            EngineEvent::WorkspaceSwitched {
                config,
                model,
                num_ctx,
                max_tool_output_size,
            } => Self::WorkspaceSwitched {
                config: WireConfig::from(config.as_ref()),
                model,
                num_ctx,
                max_tool_output_size,
            },
            EngineEvent::SessionToolsUpdated(state) => Self::SessionToolsUpdated {
                state: WireSessionToolState::from(&state),
            },
            EngineEvent::PinnedPagesUpdated(pages) => Self::PinnedPagesUpdated { pages },
            EngineEvent::MessagePreserveUpdated {
                msg_idx,
                preserve_on_compact,
            } => Self::MessagePreserveUpdated {
                msg_idx,
                preserve_on_compact,
            },
            EngineEvent::PlanUpdated { kind, tasks } => Self::PlanUpdated {
                kind: WirePlanUpdateKind::from(&kind),
                tasks: tasks.iter().map(WirePlanTaskItem::from).collect(),
            },
            EngineEvent::BackgroundTasksUpdated(tasks) => Self::BackgroundTasksUpdated {
                tasks: tasks.iter().map(WireBackgroundTask::from).collect(),
            },
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn wire_command_send_prompt_roundtrip() {
        let cmd = WireCommand::SendPrompt {
            prompt: "hello".into(),
            turn: WireTurnConfig {
                system_prompt: "sys".into(),
                num_ctx: 8192,
                enable_tools: true,
                skill: WireSkillState {
                    name: Some("coder".into()),
                    args: None,
                    raw_args: None,
                    inputs: BTreeMap::new(),
                },
            },
        };
        let json = serde_json::to_string(&cmd).unwrap();
        assert!(json.contains("\"type\":\"send_prompt\""));
        let back: WireCommand = serde_json::from_str(&json).unwrap();
        let engine_cmd = back.to_engine_command();
        match engine_cmd {
            EngineCommand::SendPrompt { prompt, turn } => {
                assert_eq!(prompt, "hello");
                assert_eq!(turn.num_ctx, 8192);
                assert_eq!(turn.skill.name.as_deref(), Some("coder"));
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn wire_command_unit_variants() {
        for cmd in [
            WireCommand::PasteClipboard,
            WireCommand::CancelStream,
            WireCommand::RefreshSessions,
            WireCommand::ResetChat,
            WireCommand::ListPinnedPages,
            WireCommand::ListBackgroundTasks,
        ] {
            let json = serde_json::to_string(&cmd).unwrap();
            let back: WireCommand = serde_json::from_str(&json).unwrap();
            let _ = back.to_engine_command();
        }
    }

    #[test]
    fn wire_event_stream_chunk() {
        let event = EngineEvent::StreamChunk("hello".into());
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"stream_chunk\""));
        assert!(json.contains("\"text\":\"hello\""));
    }

    #[test]
    fn wire_event_tool_exec_finished() {
        let event = EngineEvent::ToolExecFinished(
            ToolExecSource::Model {
                tool_name: "search".into(),
                summary: "Searching files".into(),
                arguments: serde_json::json!({"pattern": "foo"}),
            },
            ToolExecutionOutput {
                truncated_output: "found 3 results".into(),
                full_output: "found 3 results\n...".into(),
                raw_bytes: 100,
                truncated: false,
                is_error: false,
                surfaced_briefs: None,
            },
        );
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"tool_exec_finished\""));
        assert!(json.contains("\"kind\":\"model\""));
    }

    #[test]
    fn wire_event_sessions_listed() {
        let event = EngineEvent::SessionsListed(vec![SessionSummary {
            id: "s1".into(),
            title: "Test Session".into(),
            messages: 42,
            pinned: true,
        }]);
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"sessions_listed\""));
        assert!(json.contains("\"id\":\"s1\""));
        assert!(json.contains("\"pinned\":true"));
    }

    #[test]
    fn wire_event_memory_updated() {
        let event = EngineEvent::MemoryUpdated {
            global_memory: Memory {
                enabled: true,
                items: vec!["fact one".into()],
            },
            workspace_memory: Memory {
                enabled: false,
                items: vec![],
            },
        };
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"memory_updated\""));
        assert!(json.contains("fact one"));
    }

    #[test]
    fn wire_event_plan_updated() {
        let event = EngineEvent::PlanUpdated {
            kind: PlanUpdateKind::Added { ids: vec![1, 2] },
            tasks: vec![PlanTaskItem {
                id: 1,
                title: "Task A".into(),
                notes: String::new(),
            }],
        };
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"plan_updated\""));
        assert!(json.contains("\"kind\":\"added\""));
    }

    #[test]
    fn wire_event_tool_condensed_result() {
        let event = EngineEvent::ToolCondensed(Ok("condensed output".into()));
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"ok\":true"));
        assert!(json.contains("condensed output"));

        let event_err = EngineEvent::ToolCondensed(Err("failed".into()));
        let wire_err = WireEvent::from(event_err);
        let json_err = serde_json::to_string(&wire_err).unwrap();
        assert!(json_err.contains("\"ok\":false"));
    }

    #[test]
    fn wire_command_pin_page_with_mode() {
        let cmd = WireCommand::PinPage {
            url: Some("https://example.com".into()),
            tab_id: None,
            mode: Some("article".into()),
            selector: None,
        };
        let json = serde_json::to_string(&cmd).unwrap();
        assert!(json.contains("\"mode\":\"article\""));
        let back: WireCommand = serde_json::from_str(&json).unwrap();
        let engine_cmd = back.to_engine_command();
        match engine_cmd {
            EngineCommand::PinPage { mode, .. } => {
                assert_eq!(mode, Some(CaptureMode::Article));
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn wire_skill_definition_serializes() {
        let skill = SkillDefinition {
            name: "coder".into(),
            description: "Rust coding".into(),
            command: "code".into(),
            extends: vec![],
            is_abstract: false,
            model: None,
            tools: vec!["search".into()],
            excluded_tools: vec![],
            tools_restricted: false,
            auto_approve: vec![],
            excluded_auto_approve: vec![],
            knowledge: vec![],
            hooks: vec![],
            args: vec![],
            steps: vec![],
            max_iterations: None,
            prompt: "You are a coder".into(),
            dir_path: Some(std::path::PathBuf::from("/tmp/skills/coder")),
            inherited_dirs: vec![std::path::PathBuf::from("/tmp/skills")],
            resolution_errors: vec![],
        };
        let wire = WireSkillDefinition::from(&skill);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"name\":\"coder\""));
        assert!(json.contains("/tmp/skills/coder"));
    }

    #[test]
    fn wire_event_workspace_switched() {
        let config = Config::default();
        let event = EngineEvent::WorkspaceSwitched {
            config: Box::new(config),
            model: "test-model".into(),
            num_ctx: 4096,
            max_tool_output_size: 1024,
        };
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"workspace_switched\""));
        assert!(json.contains("test-model"));
        // Verify no API keys leak into the wire payload.
        assert!(
            !json.contains("api_key"),
            "API key leaked in WorkspaceSwitched event!"
        );
    }

    // ── Comprehensive WireCommand coverage ──────────────────────────────

    #[test]
    fn wire_command_all_variants_roundtrip() {
        let commands: Vec<WireCommand> = vec![
            WireCommand::ImportFile {
                path: "/tmp/plan.md".into(),
            },
            WireCommand::ImportPlan {
                source: WirePlanSource::File {
                    path: "/tmp/p.md".into(),
                },
                replace: true,
            },
            WireCommand::ResolveTool {
                approved: true,
                always_approve: false,
                feedback: "looks good".into(),
                turn: WireTurnConfig {
                    system_prompt: String::new(),
                    num_ctx: 4096,
                    enable_tools: true,
                    skill: WireSkillState::default(),
                },
            },
            WireCommand::ResolveTruncatedTool {
                action: WireTruncatedToolAction::ProceedFull,
                guide_prompt: String::new(),
                turn: WireTurnConfig {
                    system_prompt: String::new(),
                    num_ctx: 4096,
                    enable_tools: true,
                    skill: WireSkillState::default(),
                },
            },
            WireCommand::LoadSession {
                id: "abc-123".into(),
            },
            WireCommand::ForkSession { index: 2 },
            WireCommand::RenameSession {
                title: "My Session".into(),
            },
            WireCommand::TogglePinSession {
                id: Some("s1".into()),
            },
            WireCommand::DeleteSession { id: "s2".into() },
            WireCommand::CompactChat {
                skill: Some("coder".into()),
                instructions: None,
            },
            WireCommand::SwitchModel {
                model: "claude-sonnet".into(),
                num_ctx: 16384,
                max_tool_output_size: 2048,
            },
            WireCommand::SwitchWorkspace {
                path: "/home/user/project".into(),
            },
            WireCommand::SetTurnConfig {
                config: WireTurnConfig {
                    system_prompt: "be brief".into(),
                    num_ctx: 2048,
                    enable_tools: false,
                    skill: WireSkillState::default(),
                },
            },
            WireCommand::SetMemory {
                scope: MemoryScope::Workspace,
                memory: WireMemory {
                    enabled: true,
                    items: vec!["fact".into()],
                },
            },
            WireCommand::SetAutoApproveAll { value: true },
            WireCommand::RunShellCommand {
                command: "ls -la".into(),
                include_in_context: true,
            },
            WireCommand::RunManualTool {
                raw_input: "repo_map action=tree".into(),
                include_in_context: false,
            },
            WireCommand::ManageSessionTools {
                action: WireSessionToolsAction::Update {
                    add: vec!["git".into()],
                    remove: vec![],
                },
            },
            WireCommand::ManageKnowledge {
                action: WireSessionKnowledgeAction::UpdateTools {
                    enable: vec![WireKnowledgeToolBinding {
                        tool: "cargo".into(),
                        collections: vec!["rust-ecosystem".into()],
                    }],
                    disable: vec!["browser".into()],
                },
            },
            WireCommand::UnpinPage {
                id: Some("page-1".into()),
            },
            WireCommand::TogglePreserveOnCompact { index: 5 },
        ];

        for cmd in commands {
            let json = serde_json::to_string(&cmd).unwrap();
            let back: WireCommand = serde_json::from_str(&json).unwrap();
            let engine_cmd = back.to_engine_command();
            // Just verify it converts without panicking.
            drop(engine_cmd);
        }
    }

    #[test]
    fn wire_command_import_plan_clipboard() {
        let cmd = WireCommand::ImportPlan {
            source: WirePlanSource::Clipboard,
            replace: false,
        };
        let json = serde_json::to_string(&cmd).unwrap();
        assert!(json.contains("\"kind\":\"clipboard\""));
        let back: WireCommand = serde_json::from_str(&json).unwrap();
        match back.to_engine_command() {
            EngineCommand::ImportPlan { source, replace } => {
                assert!(!replace);
                match source {
                    PlanSource::Clipboard => {}
                    _ => panic!("expected Clipboard"),
                }
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn wire_command_manage_tools_reset() {
        let cmd = WireCommand::ManageSessionTools {
            action: WireSessionToolsAction::Reset,
        };
        let json = serde_json::to_string(&cmd).unwrap();
        assert!(json.contains("\"action\":\"reset\""));
        let back: WireCommand = serde_json::from_str(&json).unwrap();
        match back.to_engine_command() {
            EngineCommand::ManageSessionTools(action) => {
                assert!(matches!(action, SessionToolsAction::Reset));
            }
            _ => panic!("wrong variant"),
        }
    }

    // ── Comprehensive WireEvent coverage ────────────────────────────────

    #[test]
    fn wire_event_all_variants_serialize() {
        let events: Vec<EngineEvent> = vec![
            EngineEvent::AttachmentsUpdated(vec![ImageAttachment {
                path: "/tmp/img.png".into(),
                name: "img.png".into(),
                dimensions: (100, 200),
                size_kb: 50,
            }]),
            EngineEvent::ChatUpdated {
                session_id: "s1".into(),
                session_title: "Test".into(),
                is_fork: false,
                is_pinned: true,
                messages: vec![ChatMessage::new("user", "hi")],
                queued_messages: vec![],
                num_ctx: 8192,
                system_prompt: String::new(),
            },
            EngineEvent::QueuedInterjectionsUpdated(vec![ChatMessage::new("user", "queued")]),
            EngineEvent::StreamStarted,
            EngineEvent::StreamThoughtChunk("thinking...".into()),
            EngineEvent::StreamDone {
                prompt_tokens: 100,
                eval_tokens: 200,
                tool_calls: vec![],
                thoughts: vec![ThoughtPart {
                    text: Some("hmm".into()),
                    thought_signature: None,
                }],
            },
            EngineEvent::StreamError("timeout".into()),
            EngineEvent::Error("something broke".into()),
            EngineEvent::WorkflowStep {
                name: "build".into(),
                label: "Building".into(),
                skill: "coder".into(),
                index: 0,
                total: 3,
                iteration: 1,
            },
            EngineEvent::WorkflowCompleted {
                name: "build".into(),
                iterations: 2,
            },
            EngineEvent::WorkflowFailed {
                name: "build".into(),
                reason: "gate failed".into(),
            },
            EngineEvent::ToolStarted {
                summary: "Searching".into(),
                label: Some("search".into()),
                index: 0,
                total: 1,
            },
            EngineEvent::ToolCompleted,
            EngineEvent::HookCompleted {
                tool_name: "repo_map".into(),
                summary: "Mapping repo".into(),
                output: "done".into(),
                truncated: false,
                after_turn: false,
            },
            EngineEvent::HooksFinished { after_turn: true },
            EngineEvent::ToolApprovalRequested {
                formatted_preview: "git commit -m 'test'".into(),
                index: 0,
                total: 1,
            },
            EngineEvent::TruncatedToolResolutionRequested {
                tool_name: "search".into(),
                summary: "Large output".into(),
                preview: "first 100 chars...".into(),
                raw_bytes: 50000,
                max_size: 10000,
                full_cap_bytes: 100000,
                index: 0,
                total: 1,
            },
            EngineEvent::ChatCompacted {
                res: Ok("summary".into()),
                prompt_tokens: 5000,
                eval_tokens: 500,
            },
            EngineEvent::TokenUsageUpdated {
                tokens: 1234,
                is_estimate: false,
                session_input_tokens: 5000,
                session_output_tokens: 2000,
            },
            EngineEvent::ModelConfigUpdated {
                model: "claude".into(),
                num_ctx: 8192,
                max_tool_output_size: 1024,
            },
            EngineEvent::SessionToolsUpdated(SessionToolState {
                loaded: vec!["git".into()],
                force_enabled: vec![],
                force_disabled: vec!["browser".into()],
            }),
            EngineEvent::PinnedPagesUpdated(vec![PinnedPage {
                id: "p1".into(),
                url: "https://example.com".into(),
                title: "Example".into(),
                captured_kind: "article".into(),
                content: "content here".into(),
                pinned_at: "2025-01-01".into(),
            }]),
            EngineEvent::MessagePreserveUpdated {
                msg_idx: 3,
                preserve_on_compact: true,
            },
        ];

        for event in events {
            let wire = WireEvent::from(event);
            let json = serde_json::to_string(&wire).unwrap();
            assert!(json.contains("\"type\":"), "missing type tag: {json}");
        }
    }

    #[test]
    fn wire_event_chat_updated_full() {
        let event = EngineEvent::ChatUpdated {
            session_id: "sess-1".into(),
            session_title: "Debug Session".into(),
            is_fork: true,
            is_pinned: false,
            messages: vec![
                ChatMessage::new("user", "fix the bug"),
                ChatMessage {
                    role: "assistant".into(),
                    content: "I'll fix it".into(),
                    tool_calls: Some(vec![ToolCall {
                        function: crate::tools::ToolFunction {
                            name: "search".into(),
                            arguments: serde_json::json!({"pattern": "bug"}),
                        },
                        thought_signature: None,
                    }]),
                    ..Default::default()
                },
            ],
            queued_messages: vec![],
            num_ctx: 16384,
            system_prompt: "You are helpful.".into(),
        };
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"session_id\":\"sess-1\""));
        assert!(json.contains("\"is_fork\":true"));
        assert!(json.contains("fix the bug"));
        assert!(json.contains("search"));
    }

    #[test]
    fn wire_event_workflow_events() {
        let step = EngineEvent::WorkflowStep {
            name: "pipeline".into(),
            label: "Step 1".into(),
            skill: "coder".into(),
            index: 0,
            total: 5,
            iteration: 0,
        };
        let wire = WireEvent::from(step);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"workflow_step\""));
        assert!(json.contains("\"total\":5"));

        let completed = EngineEvent::WorkflowCompleted {
            name: "pipeline".into(),
            iterations: 3,
        };
        let wire2 = WireEvent::from(completed);
        let json2 = serde_json::to_string(&wire2).unwrap();
        assert!(json2.contains("\"type\":\"workflow_completed\""));

        let failed = EngineEvent::WorkflowFailed {
            name: "pipeline".into(),
            reason: "max iterations".into(),
        };
        let wire3 = WireEvent::from(failed);
        let json3 = serde_json::to_string(&wire3).unwrap();
        assert!(json3.contains("\"type\":\"workflow_failed\""));
        assert!(json3.contains("max iterations"));
    }

    #[test]
    fn wire_event_token_usage() {
        let event = EngineEvent::TokenUsageUpdated {
            tokens: 4200,
            is_estimate: true,
            session_input_tokens: 10000,
            session_output_tokens: 3000,
        };
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"tokens\":4200"));
        assert!(json.contains("\"is_estimate\":true"));
        assert!(json.contains("\"session_input_tokens\":10000"));
    }

    #[test]
    fn wire_event_session_tools() {
        let event = EngineEvent::SessionToolsUpdated(SessionToolState {
            loaded: vec!["git".into(), "cargo".into()],
            force_enabled: vec!["browser".into()],
            force_disabled: vec![],
        });
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"session_tools_updated\""));
        assert!(json.contains("\"loaded\":[\"git\",\"cargo\"]"));
        assert!(json.contains("\"force_enabled\":[\"browser\"]"));
    }

    #[test]
    fn wire_event_pinned_pages() {
        let event = EngineEvent::PinnedPagesUpdated(vec![PinnedPage {
            id: "p1".into(),
            url: "https://docs.rs/tokio".into(),
            title: "Tokio Docs".into(),
            captured_kind: "article".into(),
            content: "Tokio is an async runtime...".into(),
            pinned_at: "2025-06-15T10:30:00Z".into(),
        }]);
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"pinned_pages_updated\""));
        assert!(json.contains("Tokio Docs"));
    }

    #[test]
    fn wire_event_message_preserve() {
        let event = EngineEvent::MessagePreserveUpdated {
            msg_idx: 7,
            preserve_on_compact: true,
        };
        let wire = WireEvent::from(event);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"message_preserve_updated\""));
        assert!(json.contains("\"msg_idx\":7"));
        assert!(json.contains("\"preserve_on_compact\":true"));
    }

    #[test]
    fn wire_event_plan_update_kinds() {
        // Test each PlanUpdateKind variant
        let kinds: Vec<PlanUpdateKind> = vec![
            PlanUpdateKind::Imported {
                source: "file.md".into(),
                replaced: true,
                imported_count: 5,
            },
            PlanUpdateKind::Added { ids: vec![10, 11] },
            PlanUpdateKind::Updated { id: 3 },
            PlanUpdateKind::Removed {
                id: 7,
                title: "Old task".into(),
            },
            PlanUpdateKind::Cleared {
                removed: vec![(1, "A".into()), (2, "B".into())],
            },
            PlanUpdateKind::Listed,
            PlanUpdateKind::Seeded,
            PlanUpdateKind::Loaded,
        ];

        for kind in kinds {
            let wire = WirePlanUpdateKind::from(&kind);
            let json = serde_json::to_string(&wire).unwrap();
            assert!(json.contains("\"kind\":"), "missing kind tag: {json}");
        }
    }

    #[test]
    fn wire_tool_exec_source_all_variants() {
        let sources: Vec<ToolExecSource> = vec![
            ToolExecSource::Model {
                tool_name: "search".into(),
                summary: "Searching".into(),
                arguments: serde_json::json!({"q": "test"}),
            },
            ToolExecSource::ManualShell {
                command: "echo hello".into(),
                include_in_context: true,
            },
            ToolExecSource::ManualTool {
                tool_name: "repo_map".into(),
                summary: "Mapping".into(),
                arguments: serde_json::json!({"action": "tree"}),
                include_in_context: false,
            },
        ];

        for src in sources {
            let wire = WireToolExecSource::from(&src);
            let json = serde_json::to_string(&wire).unwrap();
            assert!(json.contains("\"kind\":"), "missing kind tag: {json}");
        }
    }

    #[test]
    fn wire_memory_roundtrip() {
        let mem = Memory {
            enabled: true,
            items: vec!["User prefers Rust".into(), "Uses CachyOS".into()],
        };
        let wire = WireMemory::from(&mem);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"enabled\":true"));
        assert!(json.contains("User prefers Rust"));

        let back: Memory = serde_json::from_str::<WireMemory>(&json).unwrap().into();
        assert_eq!(back, mem);
    }

    #[test]
    fn wire_turn_config_roundtrip() {
        let turn = TurnConfig {
            system_prompt: "Be concise.".into(),
            num_ctx: 4096,
            enable_tools: false,
            skill: SkillState {
                name: Some("coder".into()),
                args: Some("fix the bug".into()),
                raw_args: None,
                inputs: BTreeMap::from([("key".into(), serde_json::json!("val"))]),
            },
        };
        let wire = WireTurnConfig::from(&turn);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"num_ctx\":4096"));
        assert!(json.contains("\"enable_tools\":false"));
        assert!(json.contains("\"name\":\"coder\""));

        let back: TurnConfig = serde_json::from_str::<WireTurnConfig>(&json)
            .unwrap()
            .into();
        assert_eq!(back.num_ctx, 4096);
        assert!(!back.enable_tools);
        assert_eq!(back.skill.name.as_deref(), Some("coder"));
    }

    #[test]
    fn wire_command_switch_model_and_turn_defaults() {
        let cmd: WireCommand =
            serde_json::from_str(r#"{"type":"switch_model","model":"gemini-2.5-flash"}"#).unwrap();
        match cmd {
            WireCommand::SwitchModel {
                model,
                num_ctx,
                max_tool_output_size,
            } => {
                assert_eq!(model, "gemini-2.5-flash");
                assert_eq!(num_ctx, 0);
                assert_eq!(max_tool_output_size, 0);
            }
            _ => panic!("expected SwitchModel"),
        }

        let turn: WireTurnConfig = serde_json::from_str("{}").unwrap();
        assert!(turn.system_prompt.is_empty());
        assert_eq!(turn.num_ctx, 0);
        assert!(turn.enable_tools);
    }

    #[test]
    fn wire_event_background_tasks_updated_roundtrip() {
        let ev = EngineEvent::BackgroundTasksUpdated(vec![BackgroundTaskSnapshot {
            id: "bg-1".into(),
            session_id: "sess-1".into(),
            tool_name: "image_gen:txt2img".into(),
            label: "txt2img [a neon fox]".into(),
            status: "sampling... 5s elapsed".into(),
            elapsed_secs: 5,
        }]);
        let wire = WireEvent::from(ev);
        let json = serde_json::to_string(&wire).unwrap();
        assert!(json.contains("\"type\":\"background_tasks_updated\""));
        assert!(json.contains("\"id\":\"bg-1\""));
        assert!(json.contains("\"sampling... 5s elapsed\""));

        let back: WireEvent = serde_json::from_str(&json).unwrap();
        match back {
            WireEvent::BackgroundTasksUpdated { tasks } => {
                assert_eq!(tasks.len(), 1);
                assert_eq!(tasks[0].id, "bg-1");
                assert_eq!(tasks[0].tool_name, "image_gen:txt2img");
                assert_eq!(tasks[0].label, "txt2img [a neon fox]");
                assert_eq!(tasks[0].status, "sampling... 5s elapsed");
                assert_eq!(tasks[0].elapsed_secs, 5);
            }
            other => panic!("expected BackgroundTasksUpdated, got {other:?}"),
        }
    }

    #[test]
    fn wire_command_cancel_background_task_roundtrip() {
        let single: WireCommand =
            serde_json::from_str(r#"{"type":"cancel_background_task","id":"bg-1"}"#).unwrap();
        assert!(matches!(
            single.to_engine_command(),
            EngineCommand::CancelBackgroundTask(Some(ref id)) if id == "bg-1"
        ));

        let all: WireCommand =
            serde_json::from_str(r#"{"type":"cancel_background_task"}"#).unwrap();
        assert!(matches!(
            all.to_engine_command(),
            EngineCommand::CancelBackgroundTask(None)
        ));
    }
}
