use super::{BlockingTool, ToolContext, ToolMeta};
use crate::session::{ChatMessage, SessionManager, truncate_str};
use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::fmt::Write as _;

const DEFAULT_LIMIT: usize = 20;
const MAX_LIMIT: usize = 100;
/// Maximum content bytes rendered for any single message when reading a range
/// of messages (`start_message < end_message`), so one oversized message
/// cannot exhaust the output budget and truncate later messages.
const MULTI_READ_PER_MSG_CAP: usize = 8 * 1024;
/// Byte headroom reserved for the pagination footer when stopping on a message
/// boundary inside `ctx.max_output_size`.
const READ_FOOTER_RESERVE: usize = 200;

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SessionAction {
    /// List saved sessions (ID, title, message count, model, pinned status, updated timestamp).
    List,
    /// Search message contents and titles across saved sessions.
    Search,
    /// Read messages from a specific session by ID (supports 1-based message slicing).
    Read,
    /// Show aggregate statistics (total sessions, messages, models used) for the workspace or globally.
    Stats,
    /// Rename a saved session's title.
    Rename,
    /// Pin or unpin a saved session (toggles if `pinned` is omitted).
    Pin,
}

#[derive(Deserialize, JsonSchema)]
pub struct SessionArgs {
    /// Action to perform.
    pub action: SessionAction,
    /// Session ID (required for `read`, `rename`, `pin`; e.g. `"20261125_141022_123"`).
    #[serde(default)]
    pub id: Option<String>,
    /// Search query (case-insensitive substring, or regex when `regex: true`) for `search`.
    #[serde(default)]
    pub query: Option<String>,
    /// Treat `query` as a regular expression instead of a case-insensitive substring (default: false).
    #[serde(default)]
    pub regex: bool,
    /// Include sessions across all workspaces instead of only the current workspace (default: false).
    #[serde(default)]
    pub all_workspaces: bool,
    /// Only include pinned sessions in `list` or `search` (default: false).
    #[serde(default)]
    pub pinned_only: bool,
    /// 1-based starting message index for `read` (inclusive, default: 1).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub start_message: Option<usize>,
    /// 1-based ending message index for `read` (inclusive).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub end_message: Option<usize>,
    /// Include full `tool`, `local`, and `hook` outputs when reading a session (default: false).
    #[serde(default)]
    pub include_tool_outputs: bool,
    /// New title for `rename`.
    #[serde(default)]
    pub title: Option<String>,
    /// Explicit pinned state for `pin` (if omitted, toggles the current state).
    #[serde(default)]
    pub pinned: Option<bool>,
    /// Maximum number of sessions or matching sessions to return (default: 20, max: 100).
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_usize"
    )]
    pub limit: Option<usize>,
}

fn require_id<'a>(args: &'a SessionArgs, action_name: &str) -> Result<&'a str> {
    args.id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| format!("'id' is required for session:{action_name}"))
}

fn truncate_at_line_or_char(s: &str, max_bytes: usize) -> usize {
    let bound = s.floor_char_boundary(max_bytes);
    let min_line_snap = bound.saturating_mul(4) / 5;
    if let Some(nl) = s[..bound].rfind('\n')
        && nl >= min_line_snap
    {
        return nl;
    }
    bound
}

fn format_message_for_read(
    idx_1based: usize,
    msg: &ChatMessage,
    include_tool_outputs: bool,
    per_msg_cap: Option<usize>,
) -> String {
    let mut out = String::new();
    let role_upper = msg.role.to_ascii_uppercase();
    let header_meta = match msg.tool_name.as_deref() {
        Some(name) if !name.is_empty() => format!(" ({name})"),
        _ => String::new(),
    };
    let _ = writeln!(out, "[#{idx_1based} {role_upper}{header_meta}]");

    let calls_rendered = msg
        .tool_calls
        .as_deref()
        .filter(|calls| !calls.is_empty())
        .map(|calls| {
            let mut buf = String::new();
            for tc in calls {
                let _ = writeln!(
                    buf,
                    "  -> call: {}({})",
                    tc.function.name, tc.function.arguments
                );
            }
            buf
        });
    let calls_len = calls_rendered
        .as_deref()
        .map_or(0, |s| s.trim_end_matches('\n').len());

    let mut content_emitted = 0usize;
    let is_bulky_role = matches!(msg.role.as_str(), "tool" | "local" | "hook");
    if is_bulky_role && !include_tool_outputs {
        let bytes = msg.content.len();
        let preview = msg
            .content
            .lines()
            .find(|l| !l.trim().is_empty())
            .map(|l| truncate_str(l.trim(), 100))
            .unwrap_or_default();
        if preview.is_empty() {
            let _ = writeln!(
                out,
                "[omitted {bytes} bytes — pass include_tool_outputs=true to view]"
            );
        } else {
            let _ = writeln!(
                out,
                "[omitted {bytes} bytes — pass include_tool_outputs=true to view] Preview: {preview}"
            );
        }
    } else if !msg.content.trim().is_empty() {
        let trimmed = msg.content.trim_end();
        // Reserve up to half of `per_msg_cap` for `tool_calls` when present so
        // combined `content + tool_calls` stays within the per-message budget.
        let content_cap = per_msg_cap.map(|cap| cap.saturating_sub(calls_len.min(cap / 2)));
        if let Some(cap) = content_cap
            && trimmed.len() > cap
        {
            let cut = truncate_at_line_or_char(trimmed, cap);
            let dropped = trimmed.len().saturating_sub(cut);
            let slice = trimmed[..cut].trim_end_matches('\n');
            content_emitted = slice.len();
            let _ = writeln!(out, "{slice}");
            let extra = if is_bulky_role {
                " include_tool_outputs=true"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "[…{dropped} bytes omitted from message #{idx_1based} — call session:read with start_message={idx_1based} end_message={idx_1based}{extra} to inspect in full]"
            );
        } else {
            content_emitted = trimmed.len();
            let _ = writeln!(out, "{trimmed}");
        }
    }

    if let Some(calls_buf) = calls_rendered {
        let trimmed_calls = calls_buf.trim_end_matches('\n');
        let calls_cap = per_msg_cap.map(|cap| cap.saturating_sub(content_emitted));
        if let Some(cap) = calls_cap
            && trimmed_calls.len() > cap
        {
            let cut = truncate_at_line_or_char(trimmed_calls, cap);
            let dropped = trimmed_calls.len().saturating_sub(cut);
            let slice = trimmed_calls[..cut].trim_end_matches('\n');
            let _ = writeln!(out, "{slice}");
            let _ = writeln!(
                out,
                "[…{dropped} bytes of tool calls omitted from message #{idx_1based} — call session:read with start_message={idx_1based} end_message={idx_1based} to inspect in full]"
            );
        } else {
            let _ = writeln!(out, "{trimmed_calls}");
        }
    }

    out
}

impl ToolMeta for Tool {
    const NAME: &'static str = "session";
    const DESCRIPTION: &'static str = "Inspect and search past Archon chat sessions stored in archon.db. Supports listing, searching transcripts, reading message slices, viewing workspace stats, and renaming or pinning sessions.";
    const SUBACTIONS: &'static [&'static str] =
        &["list", "search", "read", "stats", "rename", "pin"];
    const PARAM_HINT: &'static str = "<list|search|read|stats|rename|pin> [id=...] [query=...]";
    const SHORT_SUMMARY: &'static str =
        "List, search, read slices, view stats, rename, or pin past Archon chat sessions.";
    type Args = SessionArgs;
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let mgr =
            SessionManager::new(&ctx.config.app.history_dir, ctx.config.workspace.as_deref())?;
        let limit = args.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);

        match args.action {
            SessionAction::List => {
                let sessions = mgr.list_filtered(args.all_workspaces, args.pinned_only, limit);
                if sessions.is_empty() {
                    return Ok("No matching sessions found.".into());
                }

                let scope = if args.all_workspaces {
                    "all workspaces"
                } else {
                    "current workspace"
                };
                let mut out = format!("Sessions ({scope}, showing {}):\n", sessions.len());
                for s in sessions {
                    let pin = if s.pinned { " [pinned]" } else { "" };
                    let ws = if args.all_workspaces && !s.workspace.is_empty() {
                        format!(" | ws: {}", s.workspace)
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        out,
                        "- {} | \"{}\"{} ({} msgs, {}, {}){}",
                        s.id, s.title, pin, s.messages, s.model, s.updated_at, ws
                    );
                }
                Ok(out.trim_end().to_string())
            }

            SessionAction::Search => {
                let query = args
                    .query
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'query' is required for session:search")?;

                let hits = mgr.search(
                    query,
                    args.regex,
                    args.all_workspaces,
                    args.pinned_only,
                    limit,
                )?;
                if hits.is_empty() {
                    return Ok(format!("No sessions matched query '{query}'."));
                }

                let mut out = format!("Found {} matching session(s):\n", hits.len());
                for hit in hits {
                    let pin = if hit.session.pinned { " [pinned]" } else { "" };
                    let _ = writeln!(
                        out,
                        "\n- {} | \"{}\"{} ({} msgs, {}, {})",
                        hit.session.id,
                        hit.session.title,
                        pin,
                        hit.session.messages,
                        hit.session.model,
                        hit.session.updated_at
                    );
                    if hit.title_matched {
                        let _ = writeln!(out, "  [title matched]");
                    }
                    for snip in &hit.snippets {
                        let _ = writeln!(
                            out,
                            "  #{} [{}]: {}",
                            snip.message_index, snip.role, snip.excerpt
                        );
                    }
                }
                Ok(out.trim_end().to_string())
            }

            SessionAction::Read => {
                let id = require_id(&args, "read")?;
                let data = mgr.load(id)?;
                let total = data.messages.len();
                if total == 0 {
                    return Ok(format!(
                        "Session {} — \"{}\" has no messages.",
                        data.id, data.title
                    ));
                }

                let start_1 = args.start_message.unwrap_or(1).max(1);
                let end_1 = args.end_message.unwrap_or(total).min(total);
                if start_1 > total || start_1 > end_1 {
                    bail!(
                        "Invalid message range [{start_1}..={end_1}] for session '{}' (total messages: {total}).",
                        data.id
                    );
                }

                let pin = if data.pinned { " [pinned]" } else { "" };
                let mut out = format!(
                    "Session: {} — \"{}\"{}\nModel: {} | Messages: {}..{} of {} | Updated: {}\n\n",
                    data.id, data.title, pin, data.model, start_1, end_1, total, data.updated_at
                );

                let is_multi = end_1 > start_1;
                let per_msg_cap = is_multi
                    .then(|| MULTI_READ_PER_MSG_CAP.min((ctx.max_output_size / 2).max(512)));
                let total_budget = ctx
                    .max_output_size
                    .saturating_sub(READ_FOOTER_RESERVE)
                    .max(512);

                for (offset, msg) in data.messages[(start_1 - 1)..end_1].iter().enumerate() {
                    let msg_idx = start_1 + offset;
                    let rendered = format_message_for_read(
                        msg_idx,
                        msg,
                        args.include_tool_outputs,
                        per_msg_cap,
                    );
                    if offset > 0 && out.len() + rendered.len() + 1 > total_budget {
                        let extra = if args.include_tool_outputs {
                            " include_tool_outputs=true"
                        } else {
                            ""
                        };
                        let _ = writeln!(
                            out,
                            "[Stopped at message #{} of {} (output budget reached) — call session:read with start_message={} end_message={}{extra} to continue]",
                            msg_idx - 1,
                            end_1,
                            msg_idx,
                            end_1
                        );
                        break;
                    }
                    out.push_str(&rendered);
                    out.push('\n');
                }
                Ok(out.trim_end().to_string())
            }

            SessionAction::Stats => {
                let stats = mgr.stats(args.all_workspaces)?;
                let scope = if args.all_workspaces {
                    "all workspaces"
                } else {
                    "current workspace"
                };
                let mut out = format!(
                    "Session stats ({scope}):\n- Total sessions: {}\n- Pinned sessions: {}\n- Total messages: {}\n",
                    stats.total_sessions, stats.pinned_sessions, stats.total_messages
                );
                if !stats.models.is_empty() {
                    out.push_str("- Models:\n");
                    for (model, count) in stats.models {
                        let _ = writeln!(out, "  - {model}: {count} session(s)");
                    }
                }
                Ok(out.trim_end().to_string())
            }

            SessionAction::Rename => {
                let id = require_id(&args, "rename")?;
                let new_title = args
                    .title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .context("'title' is required for session:rename")?;
                let final_title = mgr.rename(id, new_title)?;
                Ok(format!("Renamed session '{id}' to \"{final_title}\"."))
            }

            SessionAction::Pin => {
                let id = require_id(&args, "pin")?;
                let new_state = match args.pinned {
                    Some(state) => mgr.set_pinned(id, state)?,
                    None => mgr.toggle_pinned(id)?,
                };
                let verb = if new_state { "Pinned" } else { "Unpinned" };
                Ok(format!("{verb} session '{id}'."))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::SessionToolState;

    fn make_ctx(history_dir: &std::path::Path, max_output_size: usize) -> ToolContext {
        let mut config = Config::default();
        config.app.history_dir = history_dir.to_string_lossy().into_owned();
        config.workspace = Some("/tmp/ws-test".into());
        ToolContext {
            root: history_dir.to_path_buf(),
            max_output_size,
            active_skill: None,
            session_id: None,
            session_tools: SessionToolState::default(),
            config,
            attachments: None,
            bg_tasks: None,
        }
    }

    fn seed_session(history_dir: &std::path::Path, id: &str, messages: &[ChatMessage]) {
        let mgr =
            SessionManager::new(&history_dir.to_string_lossy(), Some("/tmp/ws-test")).unwrap();
        mgr.save(
            id,
            Some("Test Session"),
            "qwen3.8:27b",
            "sys",
            32_768,
            messages,
            &[],
            false,
            false,
        )
        .unwrap();
    }

    #[test]
    fn multi_message_read_caps_fat_tool_output_so_later_messages_survive() {
        let tmp = tempfile::tempdir().unwrap();
        let huge_tool = "x".repeat(40_000);
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "First question".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                tool_name: Some("curl".into()),
                content: huge_tool,
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Final follow-up answer must remain visible".into(),
                ..Default::default()
            },
        ];
        seed_session(tmp.path(), "sess_fat", &msgs);

        let args: SessionArgs = serde_json::from_value(serde_json::json!({
            "action": "read",
            "id": "sess_fat",
            "include_tool_outputs": true
        }))
        .unwrap();
        let out = Tool::execute(args, &make_ctx(tmp.path(), 131_072)).unwrap();

        assert!(out.contains("[#1 USER]\nFirst question"), "output: {out}");
        assert!(out.contains("[#2 TOOL (curl)]"), "output: {out}");
        assert!(
            out.contains("bytes omitted from message #2"),
            "expected per-message cap marker: {out}"
        );
        assert!(
            out.contains("start_message=2 end_message=2 include_tool_outputs=true"),
            "expected drill-down hint: {out}"
        );
        assert!(
            out.contains("[#3 ASSISTANT]\nFinal follow-up answer must remain visible"),
            "later message must not be truncated: {out}"
        );
        assert!(
            out.len() < 16_384,
            "output should stay compact: {}",
            out.len()
        );
    }

    #[test]
    fn single_message_read_does_not_apply_per_message_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let big_body = "line_data\n".repeat(1500); // ~15 KB (> 8 KiB MULTI_READ_PER_MSG_CAP)
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                tool_name: Some("curl".into()),
                content: big_body.clone(),
                ..Default::default()
            },
        ];
        seed_session(tmp.path(), "sess_single", &msgs);

        let args: SessionArgs = serde_json::from_value(serde_json::json!({
            "action": "read",
            "id": "sess_single",
            "start_message": 2,
            "end_message": 2,
            "include_tool_outputs": true
        }))
        .unwrap();
        let out = Tool::execute(args, &make_ctx(tmp.path(), 131_072)).unwrap();

        assert!(
            !out.contains("bytes omitted from message #2"),
            "single-message drill-down should not apply multi-read per-message cap"
        );
        assert!(out.contains(big_body.trim_end()));
    }

    #[test]
    fn multi_message_read_paginates_cleanly_at_total_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let msgs: Vec<ChatMessage> = (1..=10)
            .map(|i| ChatMessage {
                role: "assistant".into(),
                content: format!("Message {i}: {}", "a".repeat(600)),
                ..Default::default()
            })
            .collect();
        seed_session(tmp.path(), "sess_budget", &msgs);

        let max_out = 2500;
        let args: SessionArgs = serde_json::from_value(serde_json::json!({
            "action": "read",
            "id": "sess_budget",
            "include_tool_outputs": true
        }))
        .unwrap();
        let out = Tool::execute(args, &make_ctx(tmp.path(), max_out)).unwrap();

        assert!(
            out.len() <= max_out,
            "paginated output ({}) exceeded max_output_size ({max_out})",
            out.len()
        );
        assert!(
            out.contains("(output budget reached)"),
            "expected pagination footer: {out}"
        );
        assert!(
            out.contains("start_message="),
            "expected continuation hint: {out}"
        );
    }

    #[test]
    fn multi_message_read_caps_oversized_tool_calls_and_preserves_pagination() {
        use crate::tools::{ToolCall, ToolFunction};

        let tmp = tempfile::tempdir().unwrap();
        let huge_payload = "fn line() {}\n".repeat(2500); // ~32.5 KB
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Write the module".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Creating the file now.".into(),
                tool_calls: Some(vec![ToolCall {
                    function: ToolFunction {
                        name: "create_file".into(),
                        arguments: serde_json::json!({
                            "file_path": "src/big.rs",
                            "content": huge_payload,
                        }),
                    },
                    thought_signature: None,
                }]),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: format!("Follow-up summary: {}", "b".repeat(1200)),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Done!".into(),
                ..Default::default()
            },
        ];
        seed_session(tmp.path(), "sess_big_calls", &msgs);

        // 1. Multi-message read with default include_tool_outputs=false caps
        //    the huge tool_calls payload so later messages remain visible.
        let args: SessionArgs = serde_json::from_value(serde_json::json!({
            "action": "read",
            "id": "sess_big_calls"
        }))
        .unwrap();
        let out = Tool::execute(args, &make_ctx(tmp.path(), 16_384)).unwrap();

        assert!(
            out.len() <= 16_384,
            "multi-read output ({}) exceeded max_output_size",
            out.len()
        );
        assert!(
            out.contains("bytes of tool calls omitted from message #2"),
            "expected tool_calls cap marker: {out}"
        );
        assert!(
            out.contains("start_message=2 end_message=2"),
            "expected drill-down hint: {out}"
        );
        assert!(
            out.contains("[#4 ASSISTANT]\nDone!"),
            "later messages must survive: {out}"
        );

        // 2. Resuming directly on the oversized tool_calls message (offset == 0)
        //    under a tight budget must still fit within max_output_size and
        //    preserve the pagination footer.
        let max_out = 2500;
        let resumed_args: SessionArgs = serde_json::from_value(serde_json::json!({
            "action": "read",
            "id": "sess_big_calls",
            "start_message": 2,
            "end_message": 4
        }))
        .unwrap();
        let resumed = Tool::execute(resumed_args, &make_ctx(tmp.path(), max_out)).unwrap();
        assert!(
            resumed.len() <= max_out,
            "resumed output ({}) exceeded max_output_size ({max_out})",
            resumed.len()
        );
        assert!(
            resumed.contains("(output budget reached)"),
            "expected pagination footer on resumed read: {resumed}"
        );

        // 3. Single-message drill-down returns the full uncapped tool_calls.
        let single_args: SessionArgs = serde_json::from_value(serde_json::json!({
            "action": "read",
            "id": "sess_big_calls",
            "start_message": 2,
            "end_message": 2
        }))
        .unwrap();
        let single = Tool::execute(single_args, &make_ctx(tmp.path(), 131_072)).unwrap();
        assert!(
            !single.contains("bytes of tool calls omitted"),
            "single-message drill-down should not cap tool_calls"
        );
        assert!(
            single.len() > 30_000,
            "expected full tool_calls payload in single-message read, got {} bytes",
            single.len()
        );
    }
}
