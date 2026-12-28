mod manager;

pub use manager::SessionManager;

use crate::tools::ToolCall;
use serde::{Deserialize, Serialize};

pub fn truncate_str(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}...", &s[..idx]),
        None => s.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThoughtPart {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedPage {
    pub id: String,
    pub url: String,
    pub title: String,
    pub captured_kind: String,
    pub content: String,
    pub pinned_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
    /// Set when the user explicitly declined (or auto-declined) a tool call.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_declined: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub include_in_context: bool,
    /// When `true`, this message is preserved verbatim during auto-compaction
    /// and excluded from the summarization transcript.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preserve_on_compact: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    /// Transient per-image labels populated during turn hydration alongside
    /// `images` (e.g. `"i#1 · paste · 1280x720"`). Never serialized to disk.
    #[serde(skip)]
    pub image_labels: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_names: Option<Vec<String>>,
    /// Session-scoped 1-based `#id` handles of images attached to this message
    /// (parallel to `image_names` when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_ids: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thoughts: Option<Vec<ThoughtPart>>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Self::default()
        }
    }

    pub fn new_tool(
        tool_name: impl Into<String>,
        content: impl Into<String>,
        truncated: bool,
        is_error: bool,
    ) -> Self {
        Self {
            role: "tool".into(),
            content: content.into(),
            truncated,
            is_error,
            tool_name: Some(tool_name.into()),
            ..Self::default()
        }
    }

    pub fn new_hook(
        summary: impl Into<String>,
        content: impl Into<String>,
        truncated: bool,
    ) -> Self {
        Self {
            role: "hook".into(),
            content: content.into(),
            truncated,
            include_in_context: true,
            tool_name: Some(summary.into()),
            ..Self::default()
        }
    }

    /// Whether this message references one or more session images (via
    /// `image_ids` or legacy `image_names`).
    pub fn has_image_refs(&self) -> bool {
        self.image_ids.as_ref().is_some_and(|ids| !ids.is_empty())
            || self.image_names.as_ref().is_some_and(|n| !n.is_empty())
    }

    pub fn with_ui_image_placeholders(&self) -> Self {
        let count = self
            .images
            .as_ref()
            .map_or(0, Vec::len)
            .max(self.image_names.as_ref().map_or(0, Vec::len))
            .max(self.image_ids.as_ref().map_or(0, Vec::len));
        Self {
            images: (count > 0).then(|| vec![String::new(); count]),
            image_labels: None,
            ..self.clone()
        }
    }

    pub fn is_forkable(&self) -> bool {
        self.role == "assistant"
            && (!self.content.trim().is_empty()
                || (self.tool_calls.as_ref().is_none_or(Vec::is_empty)
                    && self.thoughts.as_ref().is_some_and(|t| !t.is_empty())))
    }

    /// Whether this message is eligible for the `preserve_on_compact` badge.
    /// Excludes error messages and non-context local/hook messages that would
    /// be dropped by `sanitize_messages_for_turn` anyway.
    pub fn is_preservable(&self) -> bool {
        match self.role.as_str() {
            "error" => false,
            "local" | "hook" => self.include_in_context && !self.content.trim().is_empty(),
            _ => true,
        }
    }
}

pub const FORK_TITLE_PREFIX: &str = "󰘬 ";
pub const SNAPSHOT_TITLE_PREFIX: &str = "⧉ ";

pub fn strip_fork_prefix(title: &str) -> &str {
    title.strip_prefix(FORK_TITLE_PREFIX).unwrap_or(title)
}

pub fn strip_snapshot_prefix(title: &str) -> &str {
    title.strip_prefix(SNAPSHOT_TITLE_PREFIX).unwrap_or(title)
}

pub fn default_title_for_messages(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
        .and_then(|m| m.content.lines().next())
        .map_or_else(|| "Untitled Session".into(), |line| truncate_str(line, 50))
}

/// Computes the display/stored session title from an optional custom title,
/// message history, and fork flag.
pub fn effective_title(
    custom_title: Option<&str>,
    messages: &[ChatMessage],
    is_fork: bool,
) -> String {
    let base_title = custom_title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_str(s, 50))
        .unwrap_or_else(|| default_title_for_messages(messages));
    if is_fork {
        format!("{FORK_TITLE_PREFIX}{base_title}")
    } else {
        base_title
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionData {
    pub id: String,
    pub title: String,
    pub model: String,
    pub updated_at: String,
    pub system_prompt: String,
    pub num_ctx: u32,
    #[serde(default)]
    pub pinned: bool,
    pub messages: Vec<ChatMessage>,
}

impl SessionData {
    pub fn is_fork(&self) -> bool {
        self.title.starts_with(FORK_TITLE_PREFIX)
    }

    pub fn custom_title(&self) -> Option<String> {
        let raw_title = strip_fork_prefix(strip_snapshot_prefix(&self.title));
        let default_title = default_title_for_messages(&self.messages);
        (raw_title != default_title && raw_title != "Untitled Session")
            .then(|| raw_title.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub messages: usize,
    pub pinned: bool,
}

#[derive(Debug, Clone)]
pub struct SessionDetails {
    pub id: String,
    pub title: String,
    pub model: String,
    pub updated_at: String,
    pub messages: usize,
    pub pinned: bool,
}

#[derive(Debug, Clone)]
pub struct SessionMatchSnippet {
    pub message_index: usize,
    pub role: String,
    pub excerpt: String,
}

#[derive(Debug, Clone)]
pub struct SessionSearchHit {
    pub session: SessionDetails,
    pub title_matched: bool,
    pub snippets: Vec<SessionMatchSnippet>,
}

#[derive(Debug, Clone, Default)]
pub struct SessionStats {
    pub total_sessions: usize,
    pub pinned_sessions: usize,
    pub total_messages: usize,
    pub models: Vec<(String, usize)>,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn effective_title_uses_custom_then_first_user_msg_and_fork_prefix() {
        let msgs = vec![
            ChatMessage::new("local", "banner"),
            ChatMessage::new("user", "Investigate parser panic\non second line"),
        ];
        assert_eq!(
            effective_title(None, &msgs, false),
            "Investigate parser panic"
        );
        assert_eq!(
            effective_title(Some("Custom Title"), &msgs, false),
            "Custom Title"
        );
        assert_eq!(
            effective_title(Some("  "), &msgs, true),
            format!("{FORK_TITLE_PREFIX}Investigate parser panic")
        );
        assert_eq!(effective_title(None, &[], false), "Untitled Session");
    }

    #[test]
    fn strip_snapshot_prefix_removes_marker() {
        let prefixed = format!("{SNAPSHOT_TITLE_PREFIX}Foo");
        assert_eq!(strip_snapshot_prefix(&prefixed), "Foo");
        assert_eq!(strip_snapshot_prefix("Foo"), "Foo");
    }

    #[test]
    fn custom_title_strips_snapshot_prefix() {
        let data = SessionData {
            id: "snap1".into(),
            title: format!("{SNAPSHOT_TITLE_PREFIX}My Custom Work"),
            model: "m".into(),
            updated_at: "now".into(),
            system_prompt: String::new(),
            num_ctx: 4096,
            pinned: false,
            messages: vec![ChatMessage::new("user", "Investigate parser panic")],
        };
        assert_eq!(data.custom_title(), Some("My Custom Work".to_string()));
    }
}
