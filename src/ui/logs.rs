//! First-class `/logs` modal (`^L`) backed by [`crate::logger::LogStore`].
//!
//! Provides two views over the unified `tracing` pipeline:
//! - `[1] Notices` (default): explicit `logger::notice(...)` events (quiet manual tools,
//!   background jobs, program-to-user messages) plus `archon`-scoped `WARN`/`ERROR` logs.
//! - `[2] Runtime`: full chronological `tracing` stream for the current process, with
//!   live level filtering (`f`), substring search (`/`), live verbosity reload (`v`),
//!   clipboard export (`y`), and one-key opening of `archon.log` (`o`).

use super::{
    ActiveModal, TuiApp, chat_block,
    modals::{centered_rect, hint_line},
    open::open_with_system,
    render::sanitize_line,
    theme,
};
use crate::{
    attachments::copy_text_to_clipboard,
    logger::{
        LogEntry, LogLevel, LogStore, MAX_NOTICE_LOGS, MAX_RUNTIME_LOGS, compact_target,
        current_log_filter_short, cycle_log_level, log_file_path,
    },
};
use crossterm::event::KeyCode;
use ratatui::{
    Frame,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph},
};
use std::sync::Arc;
use textwrap::core::display_width;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum LogsTab {
    #[default]
    Notices,
    Runtime,
}

impl LogsTab {
    pub(super) fn toggle(self) -> Self {
        match self {
            Self::Notices => Self::Runtime,
            Self::Runtime => Self::Notices,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum LogsLevelFilter {
    #[default]
    All,
    Info,
    Warn,
    Error,
}

impl LogsLevelFilter {
    pub(super) fn cycle(self) -> Self {
        match self {
            Self::All => Self::Info,
            Self::Info => Self::Warn,
            Self::Warn => Self::Error,
            Self::Error => Self::All,
        }
    }

    pub(super) fn matches(self, level: LogLevel) -> bool {
        match self {
            Self::All => true,
            Self::Info => level >= LogLevel::Info,
            Self::Warn => level >= LogLevel::Warn,
            Self::Error => level >= LogLevel::Error,
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Info => "Info+",
            Self::Warn => "Warn+",
            Self::Error => "Error",
        }
    }
}

pub(super) struct LogsModalState {
    pub store: Arc<LogStore>,
    pub tab: LogsTab,
    pub level_filter: LogsLevelFilter,
    pub search_active: bool,
    pub search_query: String,
    pub scroll: usize,
    pub follow_tail: bool,
    pub last_seen_seq: u64,
    cached_seq: u64,
    cached_notices: Vec<LogEntry>,
    cached_runtime: Vec<LogEntry>,
    unread_cache: (u64, usize, usize),
    pub status_msg: Option<String>,
}

impl LogsModalState {
    pub(super) fn new(store: Arc<LogStore>) -> Self {
        Self {
            store,
            tab: LogsTab::Notices,
            level_filter: LogsLevelFilter::All,
            search_active: false,
            search_query: String::new(),
            scroll: 0,
            follow_tail: true,
            last_seen_seq: 0,
            cached_seq: 0,
            cached_notices: Vec::new(),
            cached_runtime: Vec::new(),
            unread_cache: (0, 0, 0),
            status_msg: None,
        }
    }

    /// Snapshot entries from [`LogStore`] only when the monotonic sequence number changed.
    pub(super) fn sync(&mut self) {
        let cur = self.store.seq();
        if cur == self.cached_seq {
            return;
        }
        let (seq, notices, runtime) = self.store.snapshot();
        self.cached_seq = seq;
        self.cached_notices = notices;
        self.cached_runtime = runtime;
    }

    /// Mark all currently logged entries as read so the title-bar badge clears.
    pub(super) fn mark_read(&mut self) {
        let cur = self.store.seq();
        self.last_seen_seq = cur;
        self.unread_cache = (cur, 0, 0);
    }

    /// Return unread `(errors, warns)` in `Notices` since `/logs` was last viewed.
    /// Lock-free on idle frames when `store.seq()` has not advanced.
    pub(super) fn unread_warn_error(&mut self) -> (usize, usize) {
        let cur = self.store.seq();
        if cur == self.unread_cache.0 {
            return (self.unread_cache.1, self.unread_cache.2);
        }
        let (errors, warns) = self.store.unread_warn_error_counts(self.last_seen_seq);
        self.unread_cache = (cur, errors, warns);
        (errors, warns)
    }

    /// Clear both in-memory buffers (does not touch `archon.log` on disk).
    pub(super) fn clear(&mut self) {
        self.store.clear();
        self.sync();
        self.mark_read();
        self.scroll = 0;
        self.follow_tail = true;
        self.status_msg = Some("Cleared in-memory logs (archon.log untouched)".into());
    }

    pub(super) fn active_entries(&self) -> &[LogEntry] {
        match self.tab {
            LogsTab::Notices => &self.cached_notices,
            LogsTab::Runtime => &self.cached_runtime,
        }
    }

    pub(super) fn filtered_entries(&self) -> Vec<&LogEntry> {
        let needle = self.search_query.trim().to_ascii_lowercase();
        self.active_entries()
            .iter()
            .filter(|entry| self.level_filter.matches(entry.level))
            .filter(|entry| {
                if needle.is_empty() {
                    return true;
                }
                entry.target.to_ascii_lowercase().contains(&needle)
                    || entry.message.to_ascii_lowercase().contains(&needle)
            })
            .collect()
    }

    pub(super) fn format_filtered_plain(&self) -> (usize, String) {
        let entries = self.filtered_entries();
        let count = entries.len();
        let text = entries
            .into_iter()
            .map(|e| {
                format!(
                    "{} {} [{}] {}",
                    e.timestamp,
                    e.level.label().trim(),
                    compact_target(&e.target),
                    e.message
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        (count, text)
    }
}

impl TuiApp {
    /// Open the `/logs` modal on `tab` with an optional level filter override.
    pub(super) fn open_logs_modal(&mut self, tab: LogsTab, filter: Option<LogsLevelFilter>) {
        self.logs.tab = tab;
        if let Some(level) = filter {
            self.logs.level_filter = level;
        }
        self.logs.search_active = false;
        self.logs.follow_tail = true;
        self.logs.status_msg = None;
        self.logs.sync();
        self.logs.mark_read();
        self.modal = ActiveModal::Logs;
    }

    /// Toggle `/logs` via global hotkey (`^L`), opening on `[1] Notices` by default.
    pub(super) fn toggle_logs_modal(&mut self) {
        if self.modal == ActiveModal::Logs {
            self.modal = ActiveModal::None;
            self.logs.search_active = false;
            self.logs.status_msg = None;
        } else {
            self.open_logs_modal(LogsTab::Notices, Some(LogsLevelFilter::All));
        }
    }

    /// Unread `WARN`/`ERROR` badge rendered on the main conversation border.
    pub(super) fn unread_logs_badge(&mut self) -> Option<(String, Color)> {
        if self.modal == ActiveModal::Logs {
            self.logs.mark_read();
            return None;
        }
        let (errors, warns) = self.logs.unread_warn_error();
        match (errors, warns) {
            (0, 0) => None,
            (e, 0) => Some((format!("{e} err"), theme::HEADER_ERROR)),
            (0, w) => Some((format!("{w} warn"), theme::BADGE_BG_TASK)),
            (e, w) => Some((format!("{e} err · {w} warn"), theme::HEADER_ERROR)),
        }
    }

    fn build_logs_tab_bar(&self) -> Line<'static> {
        let notices_n = self.logs.cached_notices.len();
        let runtime_n = self.logs.cached_runtime.len();

        let tabs = [
            (LogsTab::Notices, format!("[1] Notices ({notices_n})")),
            (LogsTab::Runtime, format!("[2] Runtime ({runtime_n})")),
        ];

        let mut spans = vec![Span::raw(" ")];
        for (i, (tab, label)) in tabs.into_iter().enumerate() {
            if i > 0 {
                spans.push(Span::styled(
                    "   ",
                    Style::default().fg(theme::TAB_INACTIVE),
                ));
            }
            let style = if self.logs.tab == tab {
                Style::default()
                    .fg(theme::BORDER_MODAL_ACCENT)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
            } else {
                Style::default().fg(theme::TAB_INACTIVE)
            };
            spans.push(Span::styled(label, style));
        }

        spans.push(Span::styled(
            "   │   ",
            Style::default().fg(theme::TAB_INACTIVE),
        ));
        spans.push(Span::styled(
            "Level: ",
            Style::default().fg(theme::MODAL_MUTED),
        ));
        let filter_color = match self.logs.level_filter {
            LogsLevelFilter::All | LogsLevelFilter::Info => theme::MODAL_SECTION_LABEL,
            LogsLevelFilter::Warn => theme::MODAL_HINT,
            LogsLevelFilter::Error => theme::HEADER_ERROR,
        };
        spans.push(Span::styled(
            self.logs.level_filter.label(),
            Style::default()
                .fg(filter_color)
                .add_modifier(Modifier::BOLD),
        ));

        let verbosity = current_log_filter_short();
        spans.push(Span::styled(
            "   Verbosity: ",
            Style::default().fg(theme::MODAL_MUTED),
        ));
        let verb_color = if verbosity == "info" {
            theme::MODAL_SECTION_LABEL
        } else {
            theme::BADGE_BG_TASK
        };
        spans.push(Span::styled(
            verbosity,
            Style::default().fg(verb_color).add_modifier(Modifier::BOLD),
        ));

        if !self.logs.search_active && !self.logs.search_query.trim().is_empty() {
            spans.push(Span::styled(
                format!("   /{}", sanitize_line(self.logs.search_query.trim())),
                Style::default()
                    .fg(theme::STATUS_ENABLED)
                    .add_modifier(Modifier::BOLD),
            ));
        }

        Line::from(spans)
    }

    /// Render the unified tabbed `/logs` modal (`^L`).
    pub(super) fn draw_logs_modal(&mut self, f: &mut Frame) {
        self.logs.sync();
        self.logs.mark_read();

        let area = centered_rect(86, 78, f.area());
        f.render_widget(Clear, area);

        let constraints = if self.logs.search_active {
            vec![
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Fill(1),
                Constraint::Length(1),
            ]
        } else {
            vec![
                Constraint::Length(1),
                Constraint::Fill(1),
                Constraint::Length(1),
            ]
        };
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints(constraints)
            .split(area);

        f.render_widget(Paragraph::new(self.build_logs_tab_bar()), chunks[0]);

        let (body_chunk, footer_chunk) = if self.logs.search_active {
            let search_line = Line::from(vec![
                Span::styled(
                    " /",
                    Style::default()
                        .fg(theme::BORDER_MODAL_ACCENT)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(sanitize_line(&self.logs.search_query)),
                Span::styled("█", Style::default().fg(theme::BORDER_MODAL_ACCENT)),
                Span::styled(
                    "   (Enter confirm · Esc clear)",
                    Style::default().fg(theme::MODAL_MUTED),
                ),
            ]);
            f.render_widget(Paragraph::new(search_line), chunks[1]);
            (chunks[2], chunks[3])
        } else {
            (chunks[1], chunks[2])
        };

        let total_in_tab = self.logs.active_entries().len();
        let cap_in_tab = match self.logs.tab {
            LogsTab::Notices => MAX_NOTICE_LOGS,
            LogsTab::Runtime => MAX_RUNTIME_LOGS,
        };
        let filtered = self.logs.filtered_entries();
        let shown_count = filtered.len();
        let tab_name = match self.logs.tab {
            LogsTab::Notices => "Notices",
            LogsTab::Runtime => "Runtime Log",
        };
        let title = if shown_count == total_in_tab {
            format!(" {tab_name} ({total_in_tab}/{cap_in_tab}) ")
        } else {
            format!(" {tab_name} ({shown_count} shown · {total_in_tab}/{cap_in_tab}) ")
        };

        let accent = Style::default().fg(theme::BORDER_MODAL_ACCENT);
        let block = chat_block(title).border_style(accent);
        let inner = block.inner(body_chunk);
        let inner_h = usize::from(inner.height).max(1);
        let inner_w = usize::from(inner.width).max(1);

        let mut lines: Vec<Line<'static>> = Vec::new();
        if filtered.is_empty() {
            let log_path = log_file_path(&self.config.app.history_dir);
            lines.push(Line::from(""));
            if total_in_tab == 0 {
                let empty_msg = match self.logs.tab {
                    LogsTab::Notices => "  No notices or warnings recorded yet.",
                    LogsTab::Runtime => "  No runtime log entries recorded yet.",
                };
                lines.push(Line::from(Span::styled(
                    empty_msg,
                    Style::default().fg(theme::MODAL_MUTED),
                )));
                lines.push(Line::from(Span::styled(
                    "  Quiet tools (e.g. :tts speak), background jobs, warnings, and errors appear here.",
                    Style::default().fg(theme::MODAL_MUTED),
                )));
            } else {
                lines.push(Line::from(Span::styled(
                    format!(
                        "  No entries match current filter (level: {}, search: {:?}).",
                        self.logs.level_filter.label(),
                        self.logs.search_query.trim()
                    ),
                    Style::default().fg(theme::MODAL_MUTED),
                )));
                lines.push(Line::from(Span::styled(
                    "  Press [f] to change level filter or [Esc] to clear search.",
                    Style::default().fg(theme::MODAL_MUTED),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(vec![
                Span::styled(
                    "  File log: ",
                    Style::default().fg(theme::MODAL_SECTION_LABEL),
                ),
                Span::raw(sanitize_line(&log_path.display().to_string())),
                Span::styled(
                    "   (press [o] to open)",
                    Style::default().fg(theme::MODAL_MUTED),
                ),
            ]));
        } else {
            for entry in filtered {
                let (level_str, level_color) = match entry.level {
                    LogLevel::Error => (entry.level.label(), theme::HEADER_ERROR),
                    LogLevel::Warn => (entry.level.label(), theme::MODAL_HINT),
                    LogLevel::Info => (entry.level.label(), theme::STATUS_ENABLED),
                    LogLevel::Debug => (entry.level.label(), theme::MODAL_MUTED),
                    LogLevel::Trace => (entry.level.label(), theme::TAB_INACTIVE),
                };
                let src = sanitize_line(compact_target(&entry.target));
                let prefix_plain = format!("{} {level_str} [{src}] ", entry.timestamp);
                let prefix_w = display_width(&prefix_plain);
                let msg_w = inner_w.saturating_sub(prefix_w).max(16);
                let wrap_opts = textwrap::Options::new(msg_w).break_words(true);
                let indent = " ".repeat(prefix_w.min(inner_w.saturating_sub(1)));

                let mut first = true;
                for raw_line in entry.message.lines() {
                    let clean = sanitize_line(raw_line);
                    let wrapped = textwrap::wrap(&clean, &wrap_opts);
                    let iter = if wrapped.is_empty() {
                        vec![std::borrow::Cow::Borrowed("")]
                    } else {
                        wrapped
                    };
                    for part in iter {
                        if first {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    format!("{} ", entry.timestamp),
                                    Style::default().fg(theme::MODAL_MUTED),
                                ),
                                Span::styled(
                                    format!("{level_str} "),
                                    Style::default()
                                        .fg(level_color)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::styled(
                                    format!("[{src}] "),
                                    Style::default()
                                        .fg(theme::TOOL_PATH_LABEL)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::raw(part.into_owned()),
                            ]));
                            first = false;
                        } else {
                            lines.push(Line::from(vec![
                                Span::raw(indent.clone()),
                                Span::raw(part.into_owned()),
                            ]));
                        }
                    }
                }
                if first {
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("{} ", entry.timestamp),
                            Style::default().fg(theme::MODAL_MUTED),
                        ),
                        Span::styled(
                            format!("{level_str} "),
                            Style::default()
                                .fg(level_color)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!("[{src}]"),
                            Style::default()
                                .fg(theme::TOOL_PATH_LABEL)
                                .add_modifier(Modifier::BOLD),
                        ),
                    ]));
                }
            }
        }

        let max_scroll = lines.len().saturating_sub(inner_h);
        if self.logs.follow_tail {
            self.logs.scroll = max_scroll;
        } else if self.logs.scroll >= max_scroll {
            self.logs.scroll = max_scroll;
            self.logs.follow_tail = true;
        }
        let visible: Vec<Line<'static>> = lines
            .into_iter()
            .skip(self.logs.scroll)
            .take(inner_h)
            .collect();
        f.render_widget(Paragraph::new(visible).block(block), body_chunk);

        let footer = self
            .logs
            .status_msg
            .as_deref()
            .map(|msg| {
                Line::from(Span::styled(
                    format!(" {msg}"),
                    Style::default().fg(theme::STATUS_ENABLED),
                ))
            })
            .unwrap_or_else(|| {
                hint_line(
                    " [1/2/Tab] View  [f] Level  [/] Search  [v] Verbosity  [y] Copy  [o] Open file  [c] Clear  [Esc/q] Close",
                )
            });
        f.render_widget(Paragraph::new(vec![footer]), footer_chunk);
    }

    /// Handle keyboard input inside the `/logs` modal.
    pub(super) fn handle_logs_key(&mut self, code: KeyCode, ctrl: bool) {
        if ctrl && code == KeyCode::Char('l') {
            self.modal = ActiveModal::None;
            self.logs.search_active = false;
            self.logs.status_msg = None;
            return;
        }

        if self.logs.search_active {
            match code {
                KeyCode::Esc => {
                    self.logs.search_query.clear();
                    self.logs.search_active = false;
                    self.logs.scroll = 0;
                    self.logs.follow_tail = true;
                }
                KeyCode::Enter => {
                    self.logs.search_active = false;
                }
                KeyCode::Backspace => {
                    self.logs.search_query.pop();
                    self.logs.scroll = 0;
                    self.logs.follow_tail = true;
                }
                KeyCode::Char(ch) if !ctrl => {
                    self.logs.search_query.push(ch);
                    self.logs.scroll = 0;
                    self.logs.follow_tail = true;
                }
                _ => {}
            }
            return;
        }

        match code {
            KeyCode::Esc => {
                if !self.logs.search_query.is_empty() {
                    self.logs.search_query.clear();
                    self.logs.scroll = 0;
                    self.logs.follow_tail = true;
                    self.logs.status_msg = None;
                } else {
                    self.modal = ActiveModal::None;
                    self.logs.status_msg = None;
                }
            }
            KeyCode::Char('q') if !ctrl => {
                self.modal = ActiveModal::None;
                self.logs.status_msg = None;
            }
            KeyCode::Char('1') if !ctrl => {
                self.logs.tab = LogsTab::Notices;
                self.logs.scroll = 0;
                self.logs.follow_tail = true;
                self.logs.status_msg = None;
            }
            KeyCode::Char('2') if !ctrl => {
                self.logs.tab = LogsTab::Runtime;
                self.logs.scroll = 0;
                self.logs.follow_tail = true;
                self.logs.status_msg = None;
            }
            KeyCode::Tab | KeyCode::BackTab => {
                self.logs.tab = self.logs.tab.toggle();
                self.logs.scroll = 0;
                self.logs.follow_tail = true;
                self.logs.status_msg = None;
            }
            KeyCode::Char('/') if !ctrl => {
                self.logs.search_active = true;
                self.logs.status_msg = None;
            }
            KeyCode::Char('f') if !ctrl => {
                self.logs.level_filter = self.logs.level_filter.cycle();
                self.logs.scroll = 0;
                self.logs.follow_tail = true;
                self.logs.status_msg =
                    Some(format!("Level filter: {}", self.logs.level_filter.label()));
            }
            KeyCode::Char('v') if !ctrl => match cycle_log_level() {
                Ok(active) => {
                    self.logs.status_msg = Some(format!("Live verbosity set to: {active}"));
                }
                Err(e) => {
                    self.logs.status_msg = Some(e);
                }
            },
            KeyCode::Char('y') if !ctrl => {
                self.logs.sync();
                let (count, text) = self.logs.format_filtered_plain();
                if count == 0 {
                    self.logs.status_msg = Some("Nothing to copy".into());
                } else {
                    match copy_text_to_clipboard(&text) {
                        Ok(()) => {
                            let noun = if count == 1 { "entry" } else { "entries" };
                            self.logs.status_msg =
                                Some(format!("Copied {count} {noun} to clipboard"));
                        }
                        Err(e) => {
                            self.logs.status_msg = Some(format!("Copy failed: {e}"));
                        }
                    }
                }
            }
            KeyCode::Char('o') if !ctrl => {
                let path = log_file_path(&self.config.app.history_dir);
                match open_with_system(&path) {
                    Ok(()) => {
                        self.logs.status_msg = Some(format!("Opened {}", path.display()));
                    }
                    Err(e) => {
                        self.logs.status_msg = Some(format!("Failed to open log file: {e}"));
                    }
                }
            }
            KeyCode::Char('c') if !ctrl => {
                self.logs.clear();
            }
            KeyCode::Up | KeyCode::Char('k') if !ctrl => {
                self.logs.follow_tail = false;
                self.logs.scroll = self.logs.scroll.saturating_sub(1);
                self.logs.status_msg = None;
            }
            KeyCode::Down | KeyCode::Char('j') if !ctrl => {
                self.logs.follow_tail = false;
                self.logs.scroll = self.logs.scroll.saturating_add(1);
                self.logs.status_msg = None;
            }
            KeyCode::PageUp => {
                self.logs.follow_tail = false;
                self.logs.scroll = self.logs.scroll.saturating_sub(10);
                self.logs.status_msg = None;
            }
            KeyCode::PageDown => {
                self.logs.follow_tail = false;
                self.logs.scroll = self.logs.scroll.saturating_add(10);
                self.logs.status_msg = None;
            }
            KeyCode::Home => {
                self.logs.follow_tail = false;
                self.logs.scroll = 0;
                self.logs.status_msg = None;
            }
            KeyCode::End => {
                self.logs.follow_tail = true;
                self.logs.status_msg = None;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Config, logger::NOTICE_TARGET};
    use tokio::sync::mpsc;

    fn make_app_with_store(store: Arc<LogStore>) -> TuiApp {
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        TuiApp::new("test-model".into(), Config::default(), cmd_tx).with_log_store(store)
    }

    #[test]
    fn unread_badge_tracks_only_unread_warns_and_errors_and_clears_on_open() {
        let store = Arc::new(LogStore::new());
        let mut app = make_app_with_store(store.clone());

        // Info notices alone do not trigger the title-bar badge.
        store.push_event(
            LogLevel::Info,
            NOTICE_TARGET,
            "tts:speak",
            true,
            "Spoke 5 chars",
        );
        assert_eq!(app.unread_logs_badge(), None);

        // A warning lights up the yellow warn badge.
        store.push_event(
            LogLevel::Warn,
            "archon::skills",
            "archon::skills",
            false,
            "bad skill",
        );
        assert_eq!(
            app.unread_logs_badge(),
            Some(("1 warn".into(), theme::BADGE_BG_TASK))
        );

        // Adding an error escalates to red combined badge.
        store.push_event(
            LogLevel::Error,
            "archon::provider",
            "archon::provider",
            false,
            "timeout",
        );
        assert_eq!(
            app.unread_logs_badge(),
            Some(("1 err · 1 warn".into(), theme::HEADER_ERROR))
        );

        // Opening /logs marks everything read and clears the badge.
        app.toggle_logs_modal();
        assert_eq!(app.modal, ActiveModal::Logs);
        assert_eq!(app.logs.tab, LogsTab::Notices);
        assert_eq!(app.unread_logs_badge(), None);

        // Closing and staying idle keeps badge cleared; new error re-lights it.
        app.toggle_logs_modal();
        assert_eq!(app.modal, ActiveModal::None);
        assert_eq!(app.unread_logs_badge(), None);

        store.push_event(
            LogLevel::Error,
            "archon::voice",
            "archon::voice",
            false,
            "mic lost",
        );
        assert_eq!(
            app.unread_logs_badge(),
            Some(("1 err".into(), theme::HEADER_ERROR))
        );
    }

    #[test]
    fn logs_modal_tabs_level_filter_search_and_clear() {
        let store = Arc::new(LogStore::new());
        store.push_event(
            LogLevel::Info,
            NOTICE_TARGET,
            "tts:speak",
            true,
            "Spoke hello",
        );
        store.push_event(
            LogLevel::Info,
            "archon::engine",
            "archon::engine",
            false,
            "turn start",
        );
        store.push_event(
            LogLevel::Warn,
            "archon::skills",
            "archon::skills",
            false,
            "bad frontmatter",
        );
        store.push_event(
            LogLevel::Error,
            "archon::provider",
            "archon::provider",
            false,
            "HTTP 502",
        );

        let mut app = make_app_with_store(store);
        app.open_logs_modal(LogsTab::Notices, None);
        assert_eq!(app.logs.filtered_entries().len(), 3);

        // Switch to Runtime tab via '2'.
        app.handle_logs_key(KeyCode::Char('2'), false);
        assert_eq!(app.logs.tab, LogsTab::Runtime);
        assert_eq!(app.logs.filtered_entries().len(), 4);

        // Cycle level filter: All -> Info+ -> Warn+ -> Error.
        app.handle_logs_key(KeyCode::Char('f'), false);
        assert_eq!(app.logs.level_filter, LogsLevelFilter::Info);
        app.handle_logs_key(KeyCode::Char('f'), false);
        assert_eq!(app.logs.level_filter, LogsLevelFilter::Warn);
        assert_eq!(app.logs.filtered_entries().len(), 2);
        app.handle_logs_key(KeyCode::Char('f'), false);
        assert_eq!(app.logs.level_filter, LogsLevelFilter::Error);
        assert_eq!(app.logs.filtered_entries().len(), 1);
        assert_eq!(app.logs.filtered_entries()[0].message, "HTTP 502");

        // Back to All + live search.
        app.handle_logs_key(KeyCode::Char('f'), false);
        assert_eq!(app.logs.level_filter, LogsLevelFilter::All);
        app.handle_logs_key(KeyCode::Char('/'), false);
        assert!(app.logs.search_active);
        for ch in "skill".chars() {
            app.handle_logs_key(KeyCode::Char(ch), false);
        }
        app.handle_logs_key(KeyCode::Enter, false);
        assert!(!app.logs.search_active);
        assert_eq!(app.logs.filtered_entries().len(), 1);
        assert_eq!(app.logs.filtered_entries()[0].message, "bad frontmatter");

        // First Esc clears the active search filter without closing the modal; second Esc closes it.
        app.handle_logs_key(KeyCode::Esc, false);
        assert!(app.logs.search_query.is_empty());
        assert_eq!(app.modal, ActiveModal::Logs);
        app.handle_logs_key(KeyCode::Esc, false);
        assert_eq!(app.modal, ActiveModal::None);

        // Clear empties both buffers.
        app.open_logs_modal(LogsTab::Notices, None);
        app.handle_logs_key(KeyCode::Char('c'), false);
        assert!(app.logs.filtered_entries().is_empty());
    }

    #[test]
    fn logs_slash_command_routes_subcommands() {
        let store = Arc::new(LogStore::new());
        store.push_event(
            LogLevel::Warn,
            "archon::main",
            "archon::main",
            false,
            "warn-1",
        );
        let mut app = make_app_with_store(store);

        app.handle_logs_slash_command("/logs runtime", "runtime");
        assert_eq!(app.modal, ActiveModal::Logs);
        assert_eq!(app.logs.tab, LogsTab::Runtime);

        app.handle_logs_slash_command("/logs errors", "errors");
        assert_eq!(app.logs.tab, LogsTab::Notices);
        assert_eq!(app.logs.level_filter, LogsLevelFilter::Error);

        app.handle_logs_slash_command("/logs warn", "warn");
        assert_eq!(app.logs.tab, LogsTab::Notices);
        assert_eq!(app.logs.level_filter, LogsLevelFilter::Warn);

        app.handle_logs_slash_command("/logs clear", "clear");
        assert!(app.logs.active_entries().is_empty());
    }
}
