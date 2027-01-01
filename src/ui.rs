mod command_spec;
mod commands;
mod completion;
mod events;
mod images;
mod input;
mod logs;
pub mod markdown;
mod modals;
mod open;
mod render;
pub mod theme;
mod video_preview;

use crate::{
    attachments::ImageAttachment,
    config::{Config, Memory},
    engine::{BackgroundTaskSnapshot, EngineCommand, EngineEvent, SkillState, TurnConfig},
    ipc::InjectMessage,
    session::{ChatMessage, PinnedPage, SessionSummary},
    tools::SessionToolState,
    voice::{VoiceEvent, VoiceHandle, VoiceSessionOptions, VoiceState},
};
use anyhow::Result;
use crossterm::{
    event::{
        DisableBracketedPaste, DisableFocusChange, DisableMouseCapture, EnableBracketedPaste,
        EnableFocusChange, EnableMouseCapture, Event, EventStream, KeyboardEnhancementFlags,
        PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    execute,
    terminal::{
        EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
        supports_keyboard_enhancement,
    },
};
use futures_util::{FutureExt, StreamExt};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Position, Rect},
    style::{Modifier, Style},
    text::Line,
    widgets::{Block, Borders, Padding},
};
use ratatui_textarea::{CursorMove, TextArea, WrapMode};
use std::{io, time::Duration};
use tokio::{
    sync::mpsc::{UnboundedReceiver, UnboundedSender},
    time::MissedTickBehavior,
};

pub fn restore_terminal<W: io::Write>(out: &mut W, keyboard_enhanced: bool) {
    let _ = disable_raw_mode();
    let _ = execute!(
        out,
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste,
        DisableFocusChange
    );
    if keyboard_enhanced {
        let _ = execute!(out, PopKeyboardEnhancementFlags);
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum ActiveModal {
    None,
    /// The prompt input, shown as a toggleable overlay (Tab to open, Esc to close).
    Prompt,
    AddFile,
    Sessions,
    ToolApproval,
    TruncatedTool,
    ModelSelect,
    Memory,
    /// Floating state panel — one of Config / Tools / Pinned / Images (opened via `/state <panel>`).
    State,
    /// Confirmation prompt shown when Esc is pressed while generation is in flight.
    ConfirmCancel,
    /// Hotkey & slash-command reference (opened via Ctrl+/ or `/help`).
    Help,
    /// In-app Notices & Runtime Logs viewer (opened via `/logs` or `^L`).
    Logs,
}

pub(super) struct PendingTruncatedUi {
    pub tool_name: String,
    pub summary: String,
    pub preview: String,
    pub raw_bytes: usize,
    pub max_size: usize,
    pub full_cap_bytes: usize,
    pub index: usize,
    pub total: usize,
    pub collapsed: bool,
    pub unfolded: bool,
    pub scroll: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SessionView {
    #[default]
    Recent,
    Pinned,
}

impl SessionView {
    pub fn toggle(self) -> Self {
        match self {
            Self::Recent => Self::Pinned,
            Self::Pinned => Self::Recent,
        }
    }
}

/// Which tab the unified `State` Inspector modal (`^B`) is showing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum StatePanel {
    #[default]
    Config,
    Tools,
    Context,
}

impl StatePanel {
    pub fn next(self) -> Self {
        match self {
            Self::Config => Self::Tools,
            Self::Tools => Self::Context,
            Self::Context => Self::Config,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Config => Self::Context,
            Self::Tools => Self::Config,
            Self::Context => Self::Tools,
        }
    }
}

/// Identifies a specific entry in the unified `[3] Context` tab list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ContextItemIdx {
    Page(usize),
    File(usize),
    Image(usize),
    Video(usize),
    Audio(usize),
}

/// Per-message display state. A message is either shown in **full** (all of
/// its content lines) or **collapsed** (header only, with a `+N` badge showing
/// how many lines are hidden). Any trailing working-knowledge brief section on
/// `/tools` or `load_tools` messages also has its own independent fold toggle
/// (folded by default).
#[derive(Clone, Copy)]
pub(super) struct MsgUiState {
    pub collapsed: bool,
    pub knowledge_collapsed: bool,
}

impl Default for MsgUiState {
    fn default() -> Self {
        Self {
            collapsed: false,
            knowledge_collapsed: true,
        }
    }
}

#[derive(Default, Clone)]
pub(super) struct StyledMessage {
    pub body: markdown::RenderedMarkdown,
    pub knowledge: Option<markdown::RenderedMarkdown>,
}

impl StyledMessage {
    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
            && self
                .knowledge
                .as_ref()
                .is_none_or(markdown::RenderedMarkdown::is_empty)
    }
}

pub(super) struct KnowledgeFoldButton {
    pub msg_idx: usize,
    pub visual_y: usize,
}

pub(super) struct CodeCopyButton {
    pub msg_idx: usize,
    pub content_idx: usize,
    pub visual_y: usize,
    pub x_range: std::ops::Range<usize>,
    pub code: String,
}

pub(super) struct ForkButton {
    pub msg_idx: usize,
    pub visual_y: usize,
    pub x_range: std::ops::Range<usize>,
}

pub(super) struct PreserveButton {
    pub msg_idx: usize,
    pub visual_y: usize,
    pub x_range: std::ops::Range<usize>,
}

/// A clickable reference detected in rendered message content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LinkTarget {
    /// An HTTP/HTTPS URL (opens in the browser).
    Url(String),
    /// A local media file path (e.g. a generated video). Stored as a raw path
    /// string and resolved to an absolute path at render time; opened via the
    /// OS default handler (e.g. mpv on Linux, QuickTime on macOS).
    LocalFile(String),
}

pub(super) struct Link {
    pub visual_y: usize,
    pub x_range: std::ops::Range<usize>,
    pub target: LinkTarget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SessionToolHistoryEntry {
    pub command: String,
    pub after_prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ContextMenuAction {
    CopyToClipboard,
    ForkConversation(usize),
    StageToolCall(String),
    CopyImageToClipboard(std::path::PathBuf),
    SaveMediaToOutput {
        path: std::path::PathBuf,
        kind: crate::external_files::MediaFileKind,
    },
}

impl ContextMenuAction {
    pub fn label(&self) -> &'static str {
        match self {
            Self::CopyToClipboard => "Copy to clipboard",
            Self::ForkConversation(_) => "Fork conversation from here",
            Self::StageToolCall(_) => "Stage tool call in prompt",
            Self::CopyImageToClipboard(_) => "Copy image to clipboard",
            Self::SaveMediaToOutput { kind, .. } => match kind {
                crate::external_files::MediaFileKind::Image => "Save image to output",
                crate::external_files::MediaFileKind::Video => "Save video to output",
                crate::external_files::MediaFileKind::Audio => "Save audio to output",
            },
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct ContextMenu {
    pub x: u16,
    pub y: u16,
    pub selected: usize,
    pub actions: Vec<ContextMenuAction>,
    pub target_text: String,
}

impl ContextMenu {
    pub fn rect(&self, screen: Rect) -> Rect {
        let max_label = self
            .actions
            .iter()
            .map(|a| a.label().len())
            .max()
            .unwrap_or(17);
        let width = ((max_label + 7) as u16).min(screen.width.max(1));
        let height = (self.actions.len() as u16 + 2).min(screen.height.max(1));
        let max_x = screen.x + screen.width.saturating_sub(width);
        let max_y = screen.y + screen.height.saturating_sub(height);
        let x = self.x.clamp(screen.x, max_x);
        let y = self.y.clamp(screen.y, max_y);
        Rect::new(x, y, width, height)
    }

    pub fn item_at(&self, screen: Rect, col: u16, row: u16) -> Option<usize> {
        let area = self.rect(screen);
        let inner = Rect::new(
            area.x.saturating_add(1),
            area.y.saturating_add(1),
            area.width.saturating_sub(2),
            area.height.saturating_sub(2),
        );
        if !inner.contains(Position::new(col, row)) {
            return None;
        }
        let idx = usize::from(row - inner.y);
        (idx < self.actions.len()).then_some(idx)
    }
}

#[derive(Debug, Default)]
struct PromptCompletionState {
    snapshot: completion::CompletionSnapshot,
    selected: usize,
    scroll: usize,
    /// Set when the user explicitly dismisses the popover with Esc; cleared on
    /// any subsequent edit, cursor change, or explicit Tab completion.
    dismissed: bool,
    /// Set when the user explicitly moves the popup selection (`Up`/`Down`/
    /// `BackTab`/scroll wheel); cleared whenever completion refreshes so Enter
    /// submits on an empty trailing-space token unless a candidate was chosen.
    user_navigated: bool,
}

pub struct TuiApp {
    pub(super) model: String,
    pub(super) config: Config,
    pub(super) cmd_tx: UnboundedSender<EngineCommand>,

    pub(super) attachments: Vec<ImageAttachment>,
    pub(super) video_attachments: Vec<crate::video_registry::VideoAttachment>,
    pub(super) audio_attachments: Vec<crate::audio_registry::AudioAttachment>,
    pub(super) file_attachments: Vec<crate::file_registry::FileAttachment>,
    pub(super) pinned_pages: Vec<PinnedPage>,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) queued_messages: Vec<ChatMessage>,
    pub(super) styled_messages: Vec<StyledMessage>,
    pub(super) stream_cache: markdown::MarkdownStreamCache,
    pub(super) stream_dirty: bool,
    /// Wall-clock start of the current streaming turn, used to derive the
    /// animated "Thinking…" spinner frame from elapsed time so its speed is
    /// independent of how many events the render loop processes.
    pub(super) spinner_started_at: Option<std::time::Instant>,
    pub(super) last_wrap_width: usize,
    pub(super) streaming_text: String,
    pub(super) streaming_thought: String,
    pub(super) is_streaming: bool,
    pub(super) active_tool_status: Option<String>,
    pub(super) background_tasks: Vec<BackgroundTaskSnapshot>,

    pub(super) model_idx: usize,
    pub(super) memory_area: TextArea<'static>,
    pub(super) memory_enabled_draft: bool,
    pub(super) memory_draft: Memory,
    pub(super) enable_tools: bool,
    pub(super) num_ctx: u32,
    pub(super) max_tool_output_size: usize,
    pub(super) used_tokens: u64,
    pub(super) used_tokens_estimated: bool,
    pub(super) session_input_tokens: u64,
    pub(super) session_output_tokens: u64,
    pub(super) text_area: TextArea<'static>,
    prompt_completion: PromptCompletionState,
    pub(super) prompt_history: Vec<String>,
    pub(super) prompt_history_idx: Option<usize>,
    pub(super) session_tool_history: Vec<SessionToolHistoryEntry>,

    pub(super) chat_scroll: usize,
    pub(super) follow_tail: bool,
    pub(super) tool_scroll: u16,
    pub(super) total_chat_lines: usize,

    pub(super) msg_states: Vec<MsgUiState>,

    pub(super) term_area: Rect,
    pub(super) chat_area: Rect,
    pub(super) msg_visual_ranges: Vec<(usize, usize, usize)>,
    pub(super) code_copy_buttons: Vec<CodeCopyButton>,
    pub(super) copied_code_flash: Option<((usize, usize), std::time::Instant)>,
    pub(super) fork_buttons: Vec<ForkButton>,
    pub(super) fork_flash: Option<(usize, std::time::Instant)>,
    pub(super) preserve_buttons: Vec<PreserveButton>,
    pub(super) preserve_flash: Option<(usize, std::time::Instant)>,
    pub(super) knowledge_fold_buttons: Vec<KnowledgeFoldButton>,
    pub(super) links: Vec<Link>,
    pub(super) inline_images: images::InlineImageCache,
    pub(super) embedded_images: Vec<images::EmbeddedImagePlacement>,
    pub(super) last_mouse_pos: Option<Position>,
    pub(super) hovered_header_msg: Option<usize>,

    pub(super) state_panel: StatePanel,
    pub(super) state_scroll: usize,
    pub(super) help_scroll: usize,
    logs: logs::LogsModalState,
    pub(super) state_context_idx: usize,
    pub(super) state_status_msg: Option<String>,
    pub(super) state_tools_skill: Option<String>,
    pub(super) active_turn_skill: Option<String>,
    pub(super) session_tools: SessionToolState,
    pub(super) term_focused: bool,
    pub(super) cursor_blink_on: bool,

    pub(super) modal: ActiveModal,
    pub(super) context_menu: Option<ContextMenu>,
    pub(super) file_path_input: String,
    pub(super) sessions: Vec<SessionSummary>,
    pub(super) session_view: SessionView,
    pub(super) session_idx: usize,
    pub(super) sessions_modal_just_opened: bool,
    pub(super) session_id: String,
    pub(super) session_is_fork: bool,
    pub(super) session_is_pinned: bool,
    pub(super) pending_tool: Option<(String, usize, usize)>,
    pub(super) pending_truncated: Option<PendingTruncatedUi>,
    pub(super) tool_feedback: String,
    pub(super) truncated_guide_prompt: String,

    ipc_listener: Option<tokio::net::TcpListener>,

    pub(super) voice_handle: Option<VoiceHandle>,
    pub(super) voice_state: VoiceState,
    pub(super) voice_mode: crate::config::VoiceMode,
    pub(super) voice_submit: bool,
    pub(super) voice_language: String,
    pub(super) voice_tx: UnboundedSender<VoiceEvent>,
    voice_rx: Option<UnboundedReceiver<VoiceEvent>>,
}

fn create_editor_area(title: &'static str, initial: &str) -> TextArea<'static> {
    let mut ta = if initial.is_empty() {
        TextArea::default()
    } else {
        TextArea::from(initial.lines().map(String::from).collect::<Vec<_>>())
    };
    ta.set_block(titled_block(title).border_style(Style::default().fg(theme::BORDER_PROMPT)));
    ta.set_cursor_line_style(Style::default());
    ta.set_cursor_style(cursor_style(true));
    ta.set_wrap_mode(WrapMode::WordOrGlyph);
    ta
}

pub(super) fn cursor_style(visible: bool) -> Style {
    if visible {
        Style::default().add_modifier(Modifier::REVERSED)
    } else {
        Style::default()
    }
}

pub(super) fn create_text_area() -> TextArea<'static> {
    create_editor_area(" Prompt ", "")
}

pub(super) fn create_text_area_with(initial: &str) -> TextArea<'static> {
    let mut ta = create_editor_area(" Prompt ", initial);
    if !initial.is_empty() {
        ta.move_cursor(CursorMove::Bottom);
        ta.move_cursor(CursorMove::End);
    }
    ta
}

pub(super) fn create_memory_area(initial: &str) -> TextArea<'static> {
    create_editor_area(
        " Persistent Facts / Environment Context (One per line) ",
        initial,
    )
}

pub(super) fn titled_block<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    Block::default()
        .borders(Borders::ALL)
        .padding(Padding::horizontal(1))
        .title(title)
}

pub(super) fn chat_block<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    titled_block(title).padding(Padding::symmetric(2, 1))
}

impl TuiApp {
    pub fn new(model: String, config: Config, cmd_tx: UnboundedSender<EngineCommand>) -> Self {
        let num_ctx = config.context_for_model(&model);
        let max_tool_output_size = config.max_tool_output_for_model(&model);
        let model_idx = config
            .models
            .iter()
            .position(|m| m.name == model)
            .unwrap_or(0);
        let memory_initial = config.memory.to_editor_text();
        let memory_enabled_draft = config.memory.enabled;
        let memory_draft = config.memory.clone();
        let voice_mode = config.voice.mode;
        let voice_submit = config.voice.submit;
        let voice_language = config.voice.language.clone();
        let (voice_tx, voice_rx) = tokio::sync::mpsc::unbounded_channel();

        let mut inline_images = images::InlineImageCache::default();
        inline_images.set_video_preview(config.ui.video_preview.clone());

        #[cfg(test)]
        let log_store = std::sync::Arc::new(crate::logger::LogStore::new());
        #[cfg(not(test))]
        let log_store = crate::logger::global_store();

        Self {
            model,
            config,
            cmd_tx,
            attachments: Vec::new(),
            video_attachments: Vec::new(),
            audio_attachments: Vec::new(),
            file_attachments: Vec::new(),
            pinned_pages: Vec::new(),
            messages: Vec::new(),
            queued_messages: Vec::new(),
            styled_messages: Vec::new(),
            stream_cache: markdown::MarkdownStreamCache::default(),
            stream_dirty: false,
            spinner_started_at: None,
            last_wrap_width: 0,
            streaming_text: String::new(),
            streaming_thought: String::new(),
            is_streaming: false,
            active_tool_status: None,
            background_tasks: Vec::new(),
            model_idx,
            memory_area: create_memory_area(&memory_initial),
            memory_enabled_draft,
            memory_draft,
            enable_tools: true,
            num_ctx,
            max_tool_output_size,
            used_tokens: 0,
            used_tokens_estimated: true,
            session_input_tokens: 0,
            session_output_tokens: 0,
            text_area: create_text_area(),
            prompt_completion: PromptCompletionState::default(),
            prompt_history: Vec::new(),
            prompt_history_idx: None,
            session_tool_history: Vec::new(),
            chat_scroll: 0,
            follow_tail: true,
            tool_scroll: 0,
            total_chat_lines: 0,
            msg_states: Vec::new(),
            term_area: Rect::default(),
            chat_area: Rect::default(),
            msg_visual_ranges: Vec::new(),
            code_copy_buttons: Vec::new(),
            copied_code_flash: None,
            fork_buttons: Vec::new(),
            fork_flash: None,
            preserve_buttons: Vec::new(),
            preserve_flash: None,
            knowledge_fold_buttons: Vec::new(),
            links: Vec::new(),
            inline_images,
            embedded_images: Vec::new(),
            last_mouse_pos: None,
            hovered_header_msg: None,
            state_panel: StatePanel::default(),
            state_scroll: 0,
            help_scroll: 0,
            logs: logs::LogsModalState::new(log_store),
            state_context_idx: 0,
            state_status_msg: None,
            state_tools_skill: None,
            active_turn_skill: None,
            session_tools: SessionToolState::default(),
            term_focused: true,
            cursor_blink_on: true,
            // The prompt input is shown immediately on first open.
            modal: ActiveModal::Prompt,
            context_menu: None,
            file_path_input: String::new(),
            sessions: Vec::new(),
            session_view: SessionView::default(),
            session_idx: 0,
            sessions_modal_just_opened: false,
            session_id: String::new(),
            session_is_fork: false,
            session_is_pinned: false,
            pending_tool: None,
            pending_truncated: None,
            tool_feedback: String::new(),
            truncated_guide_prompt: String::new(),
            ipc_listener: None,
            voice_handle: None,
            voice_state: VoiceState::Off,
            voice_mode,
            voice_submit,
            voice_language,
            voice_tx,
            voice_rx: Some(voice_rx),
        }
    }

    #[cfg(test)]
    pub(super) fn with_log_store(mut self, store: std::sync::Arc<crate::logger::LogStore>) -> Self {
        self.logs = logs::LogsModalState::new(store);
        self
    }

    /// Starts a voice capture session using the given capture mode and the
    /// active per-session overrides (`voice_submit`, `voice_language`, config skill).
    pub(super) fn start_voice(&mut self, mode: crate::config::VoiceMode) {
        self.stop_voice();
        let mut opts = VoiceSessionOptions::from_config(&self.config);
        opts.mode = mode;
        opts.submit = self.voice_submit;
        let lang = self.voice_language.trim();
        opts.language = if lang.is_empty() || lang.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(lang.to_string())
        };
        self.voice_state = VoiceState::Connecting;
        self.voice_handle = Some(VoiceHandle::spawn(
            self.config.clone(),
            opts,
            self.voice_tx.clone(),
        ));
    }

    /// Stops any active voice capture session and immediately releases the mic.
    pub(super) fn stop_voice(&mut self) {
        if let Some(handle) = self.voice_handle.take() {
            handle.stop();
        }
        self.voice_state = VoiceState::Off;
    }

    /// Global `^G` voice toggle:
    /// - `Off` -> start capture in the configured mode
    /// - `Speaking` -> flush the active utterance immediately to STT
    /// - `Connecting` / `Listening` / `Transcribing` -> stop & release mic
    pub(super) fn toggle_voice_hotkey(&mut self) {
        match self.voice_state {
            VoiceState::Off => self.start_voice(self.voice_mode),
            VoiceState::Speaking => {
                if let Some(ref handle) = self.voice_handle {
                    handle.flush();
                } else {
                    self.voice_state = VoiceState::Off;
                }
            }
            VoiceState::Connecting | VoiceState::Listening | VoiceState::Transcribing => {
                self.stop_voice();
            }
        }
    }

    pub(super) fn handle_voice_event(&mut self, ev: VoiceEvent) {
        match ev {
            VoiceEvent::StateChanged(state) => {
                self.voice_state = state;
                if state == VoiceState::Off {
                    self.voice_handle = None;
                }
            }
            VoiceEvent::Transcript { text, submit } => {
                self.handle_inject_message(InjectMessage { text, submit });
            }
            VoiceEvent::Info(msg) => {
                self.push_local_message("voice", msg);
            }
            VoiceEvent::Error(err) => {
                self.voice_state = VoiceState::Off;
                self.voice_handle = None;
                self.push_error_message(format!("Voice: {err}"));
            }
        }
    }

    /// Formatted badge text and accent color when voice capture is active.
    pub(super) fn voice_status_badge(&self) -> Option<(&'static str, ratatui::style::Color)> {
        match self.voice_state {
            VoiceState::Off => None,
            VoiceState::Connecting => Some(("◌ MIC connecting…", theme::BADGE_BG_TASK)),
            VoiceState::Listening => Some(("● MIC listening (^G)", theme::STATUS_ENABLED)),
            VoiceState::Speaking => Some(("● REC speaking (^G flush)", theme::HEADER_ERROR)),
            VoiceState::Transcribing => Some(("◌ STT transcribing…", theme::BADGE_BG_TASK)),
        }
    }

    /// Attaches a pre-bound loopback IPC listener so bind/single-instance
    /// errors are caught before entering raw terminal mode.
    pub fn with_ipc_listener(mut self, listener: Option<tokio::net::TcpListener>) -> Self {
        self.ipc_listener = listener;
        self
    }

    pub(super) fn workspace_root(&self) -> std::path::PathBuf {
        self.config
            .workspace
            .as_deref()
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| std::path::PathBuf::from("."))
    }

    pub(super) fn total_context_count(&self) -> usize {
        self.pinned_pages.len()
            + self.file_attachments.len()
            + self.attachments.len()
            + self.video_attachments.len()
            + self.audio_attachments.len()
    }

    pub(super) fn context_item_at(&self, mut idx: usize) -> Option<ContextItemIdx> {
        if idx < self.pinned_pages.len() {
            return Some(ContextItemIdx::Page(idx));
        }
        idx -= self.pinned_pages.len();
        if idx < self.file_attachments.len() {
            return Some(ContextItemIdx::File(idx));
        }
        idx -= self.file_attachments.len();
        if idx < self.attachments.len() {
            return Some(ContextItemIdx::Image(idx));
        }
        idx -= self.attachments.len();
        if idx < self.video_attachments.len() {
            return Some(ContextItemIdx::Video(idx));
        }
        idx -= self.video_attachments.len();
        if idx < self.audio_attachments.len() {
            return Some(ContextItemIdx::Audio(idx));
        }
        None
    }

    pub(super) fn switch_state_panel(&mut self, panel: StatePanel) {
        if self.state_panel == StatePanel::Context && panel != StatePanel::Context {
            self.inline_images.clear_modal_preview();
        }
        self.state_panel = panel;
        self.state_scroll = 0;
        self.state_status_msg = None;
        if panel != StatePanel::Tools {
            self.state_tools_skill = None;
        }
        let ctx_total = self.total_context_count();
        if ctx_total == 0 {
            self.state_context_idx = 0;
        } else {
            self.state_context_idx = self.state_context_idx.min(ctx_total - 1);
        }
    }

    pub(super) fn refresh_skills_for_prompt(&mut self) {
        self.config.skills = crate::skills::discover_skills_with_groups(
            &self.config.app.skills_dir,
            &self.config.tool_groups,
        );
    }

    pub(super) fn is_completion_popup_open(&self) -> bool {
        self.config.app.completion_popover
            && !self.prompt_completion.dismissed
            && !self.prompt_completion.snapshot.candidates.is_empty()
    }

    pub(super) fn active_history_ghost(&self) -> Option<String> {
        if self.is_completion_popup_open() {
            return None;
        }
        let cursor = self.text_area.cursor();
        completion::history_ghost_suffix(
            self.text_area.lines(),
            cursor.0,
            cursor.1,
            &self.prompt_history,
        )
    }

    pub(super) fn refresh_prompt_completion(&mut self) {
        let prev_label = self
            .prompt_completion
            .snapshot
            .candidates
            .get(self.prompt_completion.selected)
            .map(|c| c.label.clone());

        let cursor = self.text_area.cursor();
        let (row, col) = (cursor.0, cursor.1);
        let ws = self.workspace_root();
        let ctx = completion::CompletionContext {
            config: &self.config,
            attachments: &self.attachments,
            video_attachments: &self.video_attachments,
            audio_attachments: &self.audio_attachments,
            file_attachments: &self.file_attachments,
            pinned_pages: &self.pinned_pages,
            background_tasks: &self.background_tasks,
            prompt_history: &self.prompt_history,
            workspace_root: &ws,
        };
        let snapshot = completion::compute_completion(self.text_area.lines(), row, col, &ctx);

        let selected = prev_label
            .and_then(|lbl| snapshot.candidates.iter().position(|c| c.label == lbl))
            .unwrap_or(0)
            .min(snapshot.candidates.len().saturating_sub(1));

        self.prompt_completion.snapshot = snapshot;
        self.prompt_completion.selected = selected;
        self.prompt_completion.user_navigated = false;
        if self.prompt_completion.scroll > selected {
            self.prompt_completion.scroll = selected;
        }
        if self.prompt_completion.snapshot.candidates.is_empty() {
            self.prompt_completion.scroll = 0;
        }
    }

    pub(super) fn reset_prompt_completion(&mut self) {
        self.prompt_completion = PromptCompletionState::default();
    }

    /// Replaces the active completion token span with `candidates[idx]` and
    /// immediately refreshes completion so chained stages (e.g. `/state ` →
    /// subcommands or `/cd src/` → subdirs) open seamlessly.
    pub(super) fn accept_completion_candidate(
        &mut self,
        idx: usize,
        allow_trailing_space: bool,
    ) -> bool {
        let Some(cand) = self.prompt_completion.snapshot.candidates.get(idx).cloned() else {
            return false;
        };
        let row = self.prompt_completion.snapshot.replace_row;
        let start_col = self.prompt_completion.snapshot.replace_start_col;
        let end_col = self.prompt_completion.snapshot.replace_end_col;

        let mut lines: Vec<String> = self.text_area.lines().to_vec();
        let Some(target_line) = lines.get_mut(row) else {
            return false;
        };

        let start_byte = completion::char_to_byte_idx(target_line, start_col);
        let end_byte = completion::char_to_byte_idx(target_line, end_col);
        let before = &target_line[..start_byte];
        let after = &target_line[end_byte..];
        let add_space =
            allow_trailing_space && cand.append_space && !after.starts_with(char::is_whitespace);
        let space = if add_space { " " } else { "" };
        let new_col = start_col + cand.insert_text.chars().count() + usize::from(add_space);
        *target_line = format!("{before}{}{space}{after}", cand.insert_text);

        let mut ta = TextArea::from(lines);
        ta.set_block(
            titled_block(" Prompt ").border_style(Style::default().fg(theme::BORDER_PROMPT)),
        );
        ta.set_cursor_line_style(Style::default());
        ta.set_cursor_style(cursor_style(true));
        ta.set_wrap_mode(WrapMode::WordOrGlyph);
        ta.move_cursor(CursorMove::Jump(
            u16::try_from(row).unwrap_or(u16::MAX),
            u16::try_from(new_col).unwrap_or(u16::MAX),
        ));

        self.text_area = ta;
        self.prompt_history_idx = None;
        self.prompt_completion.dismissed = false;
        self.refresh_prompt_completion();
        true
    }

    pub(super) fn chat_area_block<'a>(&self, title: impl Into<Line<'a>>) -> Block<'a> {
        // The conversation window is borderless — only the title bar and inner
        // padding remain so messages read edge-to-edge.
        Block::default()
            .padding(Padding::new(
                self.config.ui.chat_padding_left,
                self.config.ui.chat_padding_right,
                1,
                1,
            ))
            .title(title)
    }

    pub(super) fn chat_inner_area(&self) -> Rect {
        self.chat_area_block("").inner(self.chat_area)
    }

    pub(super) fn chat_view_height(&self) -> usize {
        usize::from(self.chat_inner_area().height)
    }

    pub(super) fn max_chat_scroll(&self) -> usize {
        self.total_chat_lines
            .saturating_sub(self.chat_view_height())
    }

    pub(super) fn scroll_to_bottom(&mut self) {
        self.follow_tail = true;
        self.chat_scroll = usize::MAX;
    }

    /// Follow the tail of the conversation, but ONLY if the user is currently at
    /// the bottom. If they have scrolled up to read earlier content, leave their
    /// scroll position untouched so incoming updates (streaming chunks, tool
    /// activity, new messages) do not yank them back down to the latest message.
    pub(super) fn auto_scroll_if_at_bottom(&mut self) {
        if self.follow_tail || self.chat_scroll >= self.max_chat_scroll() {
            self.follow_tail = true;
            self.chat_scroll = usize::MAX;
        }
    }

    pub(super) fn fork_from_message(&mut self, msg_idx: usize) {
        if !self
            .messages
            .get(msg_idx)
            .is_some_and(ChatMessage::is_forkable)
        {
            return;
        }
        self.fork_flash = Some((
            msg_idx,
            std::time::Instant::now() + Duration::from_millis(1500),
        ));
        let _ = self.cmd_tx.send(EngineCommand::ForkSession(msg_idx));
    }

    pub(super) fn toggle_preserve_on_compact(&mut self, msg_idx: usize) {
        if self.messages.get(msg_idx).is_none() {
            return;
        }
        self.preserve_flash = Some((
            msg_idx,
            std::time::Instant::now() + Duration::from_millis(1500),
        ));
        let _ = self
            .cmd_tx
            .send(EngineCommand::TogglePreserveOnCompact(msg_idx));
    }

    fn handle_term_event(&mut self, event: Event) -> bool {
        match event {
            Event::Key(key) => {
                self.cursor_blink_on = true;
                return self.handle_key(key);
            }
            Event::Mouse(mouse) => self.handle_mouse(mouse),
            Event::Paste(text) => {
                self.cursor_blink_on = true;
                let single_line = text.replace(['\r', '\n'], "");
                match self.modal {
                    ActiveModal::AddFile => self.file_path_input.push_str(&single_line),
                    ActiveModal::ToolApproval => self.tool_feedback.push_str(&single_line),
                    ActiveModal::TruncatedTool => {
                        self.truncated_guide_prompt.push_str(&single_line);
                    }
                    ActiveModal::Memory => {
                        self.memory_area.insert_str(text.replace('\r', ""));
                    }
                    ActiveModal::Prompt => {
                        let dropped = crate::external_files::extract_dropped_paths(&text);
                        if !dropped.is_empty() {
                            for path in dropped {
                                let _ = self.cmd_tx.send(EngineCommand::ImportFile(path));
                            }
                        } else {
                            self.prompt_history_idx = None;
                            self.text_area.insert_str(text.replace('\r', ""));
                            self.prompt_completion.dismissed = false;
                            self.refresh_prompt_completion();
                        }
                    }
                    ActiveModal::None => {
                        let dropped = crate::external_files::extract_dropped_paths(&text);
                        for path in dropped {
                            let _ = self.cmd_tx.send(EngineCommand::ImportFile(path));
                        }
                    }
                    ActiveModal::Sessions
                    | ActiveModal::ModelSelect
                    | ActiveModal::State
                    | ActiveModal::ConfirmCancel
                    | ActiveModal::Help
                    | ActiveModal::Logs => {}
                }
            }
            Event::FocusGained => {
                self.term_focused = true;
                self.cursor_blink_on = true;
            }
            Event::FocusLost => {
                self.term_focused = false;
                self.cursor_blink_on = false;
                self.last_mouse_pos = None;
                self.hovered_header_msg = None;
            }
            _ => {}
        }
        false
    }

    pub async fn run(mut self, mut ev_rx: UnboundedReceiver<EngineEvent>) -> Result<()> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();

        let keyboard_enhanced = supports_keyboard_enhancement().unwrap_or(false);
        if let Err(e) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(e.into());
        }

        // Query terminal graphics capabilities (Kitty/Sixel/iTerm2/Halfblocks)
        // and cell pixel size while on the alternate screen and BEFORE enabling
        // mouse/focus capture or crossterm's EventStream so stdin replies are
        // never raced or leaked onto the primary screen.
        self.inline_images
            .set_picker(images::query_terminal_picker());
        let (img_tx, img_rx) = tokio::sync::mpsc::unbounded_channel();
        self.inline_images.set_sender(img_tx);
        let mut img_rx = Some(img_rx);

        if let Err(e) = execute!(
            stdout,
            EnableMouseCapture,
            EnableBracketedPaste,
            EnableFocusChange
        ) {
            restore_terminal(&mut stdout, false);
            return Err(e.into());
        }
        if keyboard_enhanced
            && let Err(e) = execute!(
                stdout,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )
        {
            restore_terminal(&mut stdout, false);
            return Err(e.into());
        }

        let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;
        let mut term_events = EventStream::new();

        // 16ms (~60 FPS) render ticker to coalesce high-frequency StreamChunk and mouse events
        let mut render_tick = tokio::time::interval(Duration::from_millis(16));
        render_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        // 800ms cursor blink ticker so the cursor blinks reliably across all terminal emulators
        let mut blink_tick = tokio::time::interval(Duration::from_millis(800));
        blink_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        let mut dirty = true;

        // Start serving the loopback IPC listener if one was pre-bound (or bind
        // lazily if `TuiApp::run` was invoked directly with `ipc.enabled = true`).
        let mut ipc_rx: Option<tokio::sync::mpsc::UnboundedReceiver<InjectMessage>> = None;
        if let Some(listener) = self.ipc_listener.take() {
            let addr = listener.local_addr().ok();
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            tokio::spawn(crate::ipc::serve(listener, tx));
            ipc_rx = Some(rx);
            if let Some(addr) = addr {
                tracing::info!("IPC listener active at {addr}");
            }
        } else if self.config.ipc.enabled {
            match crate::ipc::bind_listener(&self.config.ipc.host, self.config.ipc.port).await {
                Ok((listener, addr)) => {
                    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                    tokio::spawn(crate::ipc::serve(listener, tx));
                    ipc_rx = Some(rx);
                    tracing::info!("IPC listener active at {addr}");
                }
                Err(e) => {
                    tracing::warn!("Failed to start IPC listener: {e}");
                }
            }
        }

        let mut voice_rx = self.voice_rx.take();
        if self.config.voice.enabled {
            self.start_voice(self.voice_mode);
        }

        'main_loop: loop {
            if dirty {
                terminal.draw(|f| self.draw(f))?;
                dirty = false;
            }

            tokio::select! {
                _ = render_tick.tick() => {
                    // Redraw while streaming so the time-based "Thinking…" spinner
                    // and any in-flight text stay current.
                    if self.is_streaming {
                        dirty = true;
                    }
                }
                _ = blink_tick.tick() => {
                    if self.term_focused {
                        self.cursor_blink_on = !self.cursor_blink_on;
                        dirty = true;
                    }
                    if self
                        .copied_code_flash
                        .is_some_and(|(_, exp)| std::time::Instant::now() >= exp)
                    {
                        self.copied_code_flash = None;
                        dirty = true;
                    }
                    if self
                        .fork_flash
                        .is_some_and(|(_, exp)| std::time::Instant::now() >= exp)
                    {
                        self.fork_flash = None;
                        dirty = true;
                    }
                    if self
                        .preserve_flash
                        .is_some_and(|(_, exp)| std::time::Instant::now() >= exp)
                    {
                        self.preserve_flash = None;
                        dirty = true;
                    }
                }
                maybe_term = term_events.next() => {
                    match maybe_term {
                        Some(Ok(event)) => {
                            if self.handle_term_event(event) {
                                break 'main_loop;
                            }
                            dirty = true;
                            while let Some( Some(Ok(next_ev)) ) = term_events.next().now_or_never() {
                                if self.handle_term_event(next_ev) {
                                    break 'main_loop;
                                }
                            }
                            if self.cursor_blink_on {
                                blink_tick.reset();
                            }
                        }
                        Some(Err(_)) => {}
                        None => break 'main_loop,
                    }
                }
                maybe_ev = ev_rx.recv() => {
                    match maybe_ev {
                        Some(ev) => {
                            self.handle_engine_event(ev);
                            dirty = true;
                            while let Ok(next_ev) = ev_rx.try_recv() {
                                self.handle_engine_event(next_ev);
                            }
                            // Wait for the next 16ms frame tick before redrawing if streaming
                            if self.is_streaming {
                                render_tick.tick().await;
                            }
                        }
                        None => break 'main_loop,
                    }
                }
                maybe_img = async {
                    match img_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending::<Option<images::ImageLoadResult>>().await,
                    }
                } => {
                    match maybe_img {
                        Some(res) => {
                            if self.inline_images.apply_loaded(res) {
                                dirty = true;
                            }
                            if let Some(rx) = img_rx.as_mut() {
                                while let Ok(next_res) = rx.try_recv() {
                                    if self.inline_images.apply_loaded(next_res) {
                                        dirty = true;
                                    }
                                }
                            }
                        }
                        None => {
                            img_rx = None;
                        }
                    }
                }
                maybe_inject = async {
                    match ipc_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending::<Option<InjectMessage>>().await,
                    }
                } => {
                    match maybe_inject {
                        Some(msg) => {
                            self.handle_inject_message(msg);
                            dirty = true;
                        }
                        None => {
                            // Channel closed (serve task exited) — disable this arm.
                            ipc_rx = None;
                        }
                    }
                }
                maybe_voice = async {
                    match voice_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending::<Option<VoiceEvent>>().await,
                    }
                } => {
                    match maybe_voice {
                        Some(ev) => {
                            self.handle_voice_event(ev);
                            dirty = true;
                            if let Some(rx) = voice_rx.as_mut() {
                                while let Ok(next_ev) = rx.try_recv() {
                                    self.handle_voice_event(next_ev);
                                }
                            }
                        }
                        None => {
                            voice_rx = None;
                        }
                    }
                }
            }
        }

        self.stop_voice();
        restore_terminal(terminal.backend_mut(), keyboard_enhanced);
        Ok(())
    }

    pub(super) fn current_turn_config(&self) -> TurnConfig {
        TurnConfig {
            system_prompt: String::new(),
            num_ctx: self.num_ctx,
            enable_tools: self.enable_tools,
            skill: SkillState::default(),
        }
    }
}
