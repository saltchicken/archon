//! The `plan` tool: a session-scoped execution plan.
//!
//! CRUD is delegated to the shared [`super::tasks`] engine; this module adds the
//! session-specific behavior — system-prompt injection, autoloop gating, and
//! plan cloning/cleanup on session fork/delete.

use super::tasks::{self, Action, NewTask, TaskKind, TaskPriority, TaskStatus};
use super::{BlockingTool, ToolContext, ToolMeta};
use crate::config::Config;
use anyhow::Result;
use schemars::JsonSchema;
use serde::Deserialize;

pub struct Tool;

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NewPlanTask {
    /// Short, actionable step description.
    pub title: String,
    /// Optional details, file paths, or acceptance notes.
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanArgs {
    /// Operation to perform: `list` (default), `add`, `update`, `remove`, or `clear`.
    #[serde(default)]
    pub action: Action,
    /// Task ID (for `update` or `remove`).
    #[serde(default)]
    pub id: Option<i64>,
    /// Task title (for single `add` or `update`).
    #[serde(default)]
    pub title: Option<String>,
    /// Batch of tasks to add in a single call (for `add`).
    #[serde(default)]
    pub tasks: Vec<NewPlanTask>,
    /// Optional notes for `add` or `update`.
    #[serde(default)]
    pub notes: Option<String>,
}

/// Parses a Markdown document into plan tasks (the same [`NewPlanTask`] items
/// used by [`PlanArgs::tasks`]).
///
/// Parsing rules:
/// - Fenced code blocks (``` ``` ``` or `~~~`) are tracked; list/heading markers
///   inside them are ignored, and their lines are captured as `notes` for the
///   enclosing task.
/// - **Mode 1 — GFM task lists:** if any top-level item is a checkbox (`- [ ]`,
///   `* [ ]`, `+ [ ]`, or `1. [ ]`), only *unchecked* items become tasks; checked
///   items (`[x]` / `[X]`) are skipped.
/// - **Mode 2 — standard lists:** otherwise, top-level bulleted (`- `, `* `, `+ `)
///   or numbered (`1. `, `1) `) items become tasks.
/// - **Notes capture (Modes 1 & 2):** indented sub-bullets, continuation lines,
///   and fenced code blocks directly under a top-level task become that task's
///   `notes` (dedented/trimmed; empty string when there are none).
/// - **Mode 3 — heading fallback:** if no list items exist, `##` / `###` headings
///   become task titles and the text under each (until the next heading) becomes
///   `notes`.
///
/// Returns an empty `Vec` when no tasks are found so the caller can surface a
/// clear error.
pub fn parse_markdown_plan(markdown: &str) -> Vec<NewPlanTask> {
    let lines: Vec<&str> = markdown.lines().collect();
    let code_mask = compute_code_mask(&lines);

    // Detect which mode applies by scanning top-level, non-code list items.
    let mut has_checkbox_item = false;
    let mut has_list_item = false;
    for (i, line) in lines.iter().enumerate() {
        if code_mask[i] {
            continue;
        }
        if let Some(content) = top_level_list_content(line) {
            has_list_item = true;
            if checkbox_state(content).is_some() {
                has_checkbox_item = true;
            }
        }
    }

    let tasks = if has_checkbox_item {
        parse_list_mode(&lines, &code_mask, true)
    } else if has_list_item {
        parse_list_mode(&lines, &code_mask, false)
    } else {
        parse_heading_mode(&lines, &code_mask)
    };

    // Drop degenerate empty-title tasks so `Action::Add` never bails on them.
    tasks
        .into_iter()
        .filter(|t| !t.title.trim().is_empty())
        .collect()
}

/// Marks each line that is part of a fenced code block (including the fence
/// delimiter lines themselves) as `true`.
fn compute_code_mask(lines: &[&str]) -> Vec<bool> {
    let mut mask = vec![false; lines.len()];
    let mut in_fence = false;
    let mut fence_char: Option<char> = None;

    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let delim = if trimmed.starts_with("```") {
            Some('`')
        } else if trimmed.starts_with("~~~") {
            Some('~')
        } else {
            None
        };

        match (in_fence, delim) {
            (false, Some(c)) => {
                in_fence = true;
                fence_char = Some(c);
                mask[i] = true;
            }
            (true, Some(c)) if Some(c) == fence_char => {
                in_fence = false;
                fence_char = None;
                mask[i] = true;
            }
            _ => mask[i] = in_fence,
        }
    }

    mask
}

/// Returns the content of a *top-level* (unindented) bulleted or numbered list
/// item, or `None` if the line is not such an item.
fn top_level_list_content(line: &str) -> Option<&str> {
    if line.is_empty() || line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let trimmed = line.trim_start();

    // Bulleted markers: `-`, `*`, `+` followed by whitespace (or end of line).
    for marker in ['-', '*', '+'] {
        if let Some(rest) = trimmed.strip_prefix(marker)
            && (rest.is_empty() || rest.starts_with(' '))
        {
            return Some(rest.trim_start());
        }
    }

    // Numbered markers: one or more digits followed by `.` or `)` and whitespace.
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 {
        let after_digits = &trimmed[i..];
        for sep in ['.', ')'] {
            if let Some(rest) = after_digits.strip_prefix(sep)
                && (rest.is_empty() || rest.starts_with(' '))
            {
                return Some(rest.trim_start());
            }
        }
    }

    None
}

/// Detects a leading GFM checkbox in list-item content.
/// Returns `Some(false)` for `[ ]`, `Some(true)` for `[x]`/`[X]`, and `None`
/// when the content does not start with a checkbox.
fn checkbox_state(content: &str) -> Option<bool> {
    let rest = content.trim_start().strip_prefix('[')?;
    let close = rest.find(']')?;
    let inner = rest[..close].trim();
    if inner.is_empty() {
        Some(false)
    } else if inner.eq_ignore_ascii_case("x") {
        Some(true)
    } else {
        None
    }
}

/// Strips a leading checkbox (`[ ]` / `[x]`) from list-item content.
fn content_after_checkbox(content: &str) -> String {
    let t = content.trim_start();
    if let Some(rest) = t.strip_prefix('[')
        && let Some(close) = rest.find(']')
    {
        return rest[close + 1..].trim().to_string();
    }
    t.to_string()
}

/// Joins captured note lines into a single dedented/trimmed string.
fn finalize_notes(notes: &[String]) -> String {
    notes.join("\n").trim().to_string()
}

/// Writes the accumulated `notes` onto the most recently pushed task (if any).
fn flush_last_notes(tasks: &mut [NewPlanTask], has_current: bool, notes: &[String]) {
    if has_current && let Some(last) = tasks.last_mut() {
        last.notes = finalize_notes(notes);
    }
}

/// Parses Modes 1 (GFM task lists) and 2 (standard lists).
fn parse_list_mode(lines: &[&str], code_mask: &[bool], mode1: bool) -> Vec<NewPlanTask> {
    let mut tasks: Vec<NewPlanTask> = Vec::new();
    let mut current_notes: Vec<String> = Vec::new();
    let mut has_current = false;

    for (i, line) in lines.iter().enumerate() {
        if code_mask[i] {
            // Fenced code content belongs to the enclosing task's notes.
            if has_current {
                current_notes.push(line.trim().to_string());
            }
            continue;
        }

        if let Some(content) = top_level_list_content(line) {
            let checkbox = checkbox_state(content);
            if mode1 && matches!(checkbox, Some(true)) {
                // Skip checked items and any children that follow them.
                has_current = false;
                current_notes.clear();
                continue;
            }

            // Finalize the previous task's notes before starting a new one.
            flush_last_notes(&mut tasks, has_current, &current_notes);
            current_notes.clear();

            let title = match checkbox {
                Some(false) => content_after_checkbox(content),
                _ => content.to_string(),
            };
            tasks.push(NewPlanTask {
                title: title.trim().to_string(),
                notes: String::new(),
            });
            has_current = true;
        } else if has_current {
            // Indented sub-bullets / continuation lines become notes.
            current_notes.push(line.trim().to_string());
        }
    }

    flush_last_notes(&mut tasks, has_current, &current_notes);

    tasks
}

/// Parses Mode 3 (heading fallback): `##` / `###` headings as titles, the text
/// under each heading as notes.
fn parse_heading_mode(lines: &[&str], code_mask: &[bool]) -> Vec<NewPlanTask> {
    let mut tasks: Vec<NewPlanTask> = Vec::new();
    let mut current_notes: Vec<String> = Vec::new();
    let mut has_current = false;

    for (i, line) in lines.iter().enumerate() {
        if code_mask[i] {
            if has_current {
                current_notes.push(line.trim().to_string());
            }
            continue;
        }

        if let Some(title) = heading_title(line) {
            flush_last_notes(&mut tasks, has_current, &current_notes);
            current_notes.clear();
            tasks.push(NewPlanTask {
                title: title.trim().to_string(),
                notes: String::new(),
            });
            has_current = true;
        } else if has_current {
            current_notes.push(line.trim().to_string());
        }
    }

    flush_last_notes(&mut tasks, has_current, &current_notes);

    tasks
}

/// Returns the title of a `##` / `###` heading line, or `None`.
fn heading_title(line: &str) -> Option<String> {
    let t = line.trim_start();
    if let Some(rest) = t.strip_prefix("### ") {
        return Some(rest.trim().to_string());
    }
    if let Some(rest) = t.strip_prefix("## ") {
        return Some(rest.trim().to_string());
    }
    None
}

/// Formats the session plan for injection into the system prompt each turn.
/// By default only the FIRST (current) task is rendered to keep context lean;
/// a remaining-count hint tells the model there is more work queued behind it.
/// When `config.app.plan_show_all` is `true`, all tasks are shown instead.
/// Plans are backed by SQLite (see [`super::tasks`]), so they persist across
/// `/compact` and session reloads; this function simply reads the current state
/// and renders it for the model.
pub fn format_active_plan_for_prompt(
    config: &Config,
    session_id: &str,
    ask_user_enabled: bool,
) -> Option<String> {
    if session_id.trim().is_empty() {
        return None;
    }
    let conn = tasks::open_tasks_db(config).ok()?;
    let active = tasks::fetch_tasks(&conn, TaskKind::Plan, session_id, None).ok()?;
    if active.is_empty() {
        return None;
    }

    let total = active.len();
    let show_all = config.app.plan_show_all;

    // Render task lines (all or just the first).
    let visible: &[super::tasks::TaskRow] = if show_all { &active } else { &active[..1] };
    let mut lines = Vec::with_capacity(visible.len());
    for r in visible {
        let base = format!("- #{} {}", r.id, r.title);
        if r.notes.trim().is_empty() {
            lines.push(base);
            continue;
        }
        // Notes may span multiple lines (e.g. imported Markdown sub-bullets).
        // Keep the first line inline with the title and indent continuations so
        // the <plan> block stays well-formed for the model.
        let mut task_block = base;
        for (idx, line) in r.notes.trim().lines().enumerate() {
            if idx == 0 {
                task_block.push_str(&format!(" — {line}"));
            } else {
                task_block.push_str(&format!("\n    {line}"));
            }
        }
        lines.push(task_block);
    }

    let position_hint = if !show_all && total > 1 {
        format!(" (task 1 of {total}; more remain after this one)")
    } else {
        String::new()
    };

    let instruction = if ask_user_enabled {
        format!(
            "Active session plan{position_hint}: work on the current task, then remove it with `action: \"remove\"` and its `id`; if you need user input before continuing, call `ask_user`."
        )
    } else {
        format!(
            "Active session plan{position_hint}: work on the current task, then remove it with `action: \"remove\"` and its `id`."
        )
    };

    Some(format!(
        "<plan>\n{instruction}\n{}\n</plan>",
        lines.join("\n")
    ))
}

/// Returns all active plan tasks for `session_id` in queue order (`id ASC`).
pub fn fetch_session_plan(config: &Config, session_id: &str) -> Vec<tasks::TaskRow> {
    if session_id.trim().is_empty() {
        return Vec::new();
    }
    let Ok(conn) = tasks::open_tasks_db(config) else {
        return Vec::new();
    };
    tasks::fetch_tasks(&conn, TaskKind::Plan, session_id, None).unwrap_or_default()
}

/// Returns `true` if `plan_autoloop` should continue into another turn.
pub fn should_autoloop(config: &Config, session_id: &str) -> bool {
    if session_id.trim().is_empty() {
        return false;
    }
    let Ok(conn) = tasks::open_tasks_db(config) else {
        return false;
    };
    let Ok(rows) = tasks::fetch_tasks(&conn, TaskKind::Plan, session_id, None) else {
        return false;
    };
    !rows.is_empty()
}

/// Clones all active plan tasks from one session into a forked session.
pub fn clone_session_plan(
    config: &Config,
    from_session_id: &str,
    to_session_id: &str,
) -> Result<()> {
    let conn = tasks::open_tasks_db(config)?;
    conn.execute(
        "INSERT OR REPLACE INTO tasks (kind, scope_key, id, title, priority, notes, created_at, updated_at)
         SELECT 'plan', ?2, id, title, priority, notes, created_at, updated_at
         FROM tasks
         WHERE kind = 'plan' AND scope_key = ?1",
        rusqlite::params![from_session_id, to_session_id],
    )?;
    Ok(())
}

/// Removes all plan tasks belonging to a deleted session.
pub fn delete_session_plan(config: &Config, session_id: &str) -> Result<()> {
    let conn = tasks::open_tasks_db(config)?;
    conn.execute(
        "DELETE FROM tasks WHERE kind = 'plan' AND scope_key = ?1",
        rusqlite::params![session_id],
    )?;
    Ok(())
}

fn truncate_header_title(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    match trimmed.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &trimmed[..idx]),
        None => trimmed,
    }
}

fn format_arg_id(val: Option<&serde_json::Value>) -> Option<i64> {
    match val? {
        serde_json::Value::Number(n) => n.as_i64(),
        serde_json::Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

impl ToolMeta for Tool {
    const NAME: &'static str = "plan";
    const DESCRIPTION: &'static str = "Manage a session-scoped execution plan (`list`, `add`, `update`, `remove`, `clear`) to track active multi-step work across turns and compactions. The plan is an ordered queue: the FIRST task is the current one, and when a task finishes remove it with `action: \"remove\"` and its `id` so the next becomes current.";
    const SUBACTIONS: &'static [&'static str] = &["list", "add", "update", "remove", "clear"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "[list|add|update|remove|clear] [title=...] [id=...]";
    const SHORT_SUMMARY: &'static str =
        "Manage a session-scoped execution plan of tasks across turns and compactions.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;

    type Args = PlanArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action")
            && Self::SUBACTIONS
                .iter()
                .any(|&sub| sub.eq_ignore_ascii_case(token))
        {
            return &["action"];
        }
        match map
            .get("action")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
        {
            "add" => &["title", "notes"],
            "update" => &["id", "title", "notes"],
            "remove" => &["id"],
            _ => &[],
        }
    }

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, serde_json::Value>) {
        if let Some(&k) = Self::positional_keys(token, map)
            .iter()
            .find(|&&k| !map.contains_key(k))
        {
            let value = match k {
                "action" => serde_json::Value::String(token.to_ascii_lowercase()),
                "id" => {
                    let trimmed = token.trim();
                    trimmed
                        .strip_prefix('#')
                        .unwrap_or(trimmed)
                        .parse::<i64>()
                        .map_or_else(
                            |_| serde_json::Value::String(token.to_string()),
                            |n| serde_json::Value::Number(n.into()),
                        )
                }
                _ => serde_json::Value::String(token.to_string()),
            };
            map.insert(k.into(), value);
        }
    }

    fn header_label(args: &serde_json::Value) -> Option<String> {
        let action = args
            .get("action")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("list")
            .trim();
        match action {
            "add" => {
                if let Some(tasks) = args.get("tasks").and_then(serde_json::Value::as_array)
                    && !tasks.is_empty()
                {
                    if tasks.len() == 1 {
                        let title = tasks[0]
                            .get("title")
                            .and_then(serde_json::Value::as_str)
                            .map(|t| truncate_header_title(t, 60))
                            .filter(|t| !t.is_empty())?;
                        return Some(format!("\"{title}\""));
                    }
                    return Some(format!("{} tasks", tasks.len()));
                }
                let title = args
                    .get("title")
                    .and_then(serde_json::Value::as_str)
                    .map(|t| truncate_header_title(t, 60))
                    .filter(|t| !t.is_empty())?;
                Some(format!("\"{title}\""))
            }
            "remove" => {
                let id = format_arg_id(args.get("id"))?;
                Some(format!("#{id}"))
            }
            "update" => {
                let id = format_arg_id(args.get("id"))?;
                let title = args
                    .get("title")
                    .and_then(serde_json::Value::as_str)
                    .map(|t| truncate_header_title(t, 50))
                    .filter(|t| !t.is_empty());
                match title {
                    Some(t) => Some(format!("#{id} \"{t}\"")),
                    None => Some(format!("#{id}")),
                }
            }
            _ => None,
        }
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let session_id = ctx
            .session_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("default");
        // The plan is a status-free ordered queue; the shared engine still stores a
        // status column (used by `todo`), so we pin it to the default value.
        let tasks: Vec<NewTask> = args
            .tasks
            .into_iter()
            .map(|t| NewTask {
                title: t.title,
                status: TaskStatus::default(),
                priority: TaskPriority::default(),
                notes: t.notes,
            })
            .collect();

        tasks::execute(
            &ctx.config,
            tasks::ExecParams {
                kind: TaskKind::Plan,
                scope_key: session_id.to_string(),
                action: args.action,
                id: args.id,
                title: args.title,
                tasks,
                status: None,
                priority: None,
                notes: args.notes,
                show_priority: false,
                show_status: false,
                header_label: "Session plan",
                empty_message: "No active tasks in this session plan.",
                noun: "task",
            },
        )
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;

    fn test_ctx(tmp: &tempfile::TempDir, session_id: &str) -> ToolContext {
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 4096,
            active_skill: None,
            session_id: Some(session_id.to_string()),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[test]
    fn add_update_remove_clear_and_session_isolation() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx_a = test_ctx(&tmp, "sess-a");
        let ctx_b = test_ctx(&tmp, "sess-b");

        let added = Tool::execute(
            PlanArgs {
                action: Action::Add,
                id: None,
                title: None,
                tasks: vec![
                    NewPlanTask {
                        title: "Implement plan tool".into(),
                        notes: "src/tools/plan.rs".into(),
                    },
                    NewPlanTask {
                        title: "Register in tools.rs".into(),
                        notes: String::new(),
                    },
                ],
                notes: None,
            },
            &ctx_a,
        )
        .unwrap();
        assert!(added.contains("#1 Implement plan tool"));
        assert!(added.contains("#2 Register in tools.rs"));

        let prompt_a = format_active_plan_for_prompt(&ctx_a.config, "sess-a", true).unwrap();
        assert!(prompt_a.contains("<plan>"));
        assert!(prompt_a.contains("Implement plan tool"));
        assert!(prompt_a.contains("call `ask_user`"));
        assert!(prompt_a.contains("task 1 of 2"));
        let prompt_no_ask = format_active_plan_for_prompt(&ctx_a.config, "sess-a", false).unwrap();
        assert!(!prompt_no_ask.contains("ask_user"));
        assert!(format_active_plan_for_prompt(&ctx_b.config, "sess-b", true).is_none());

        clone_session_plan(&ctx_a.config, "sess-a", "sess-b").unwrap();
        assert!(format_active_plan_for_prompt(&ctx_b.config, "sess-b", true).is_some());

        let removed = Tool::execute(
            PlanArgs {
                action: Action::Remove,
                id: Some(1),
                title: None,
                tasks: vec![],
                notes: None,
            },
            &ctx_a,
        )
        .unwrap();
        assert!(removed.contains("Removed task #1 (\"Implement plan tool\")."));
        assert!(removed.contains("1 total"));

        let cleared = Tool::execute(
            PlanArgs {
                action: Action::Clear,
                id: None,
                title: None,
                tasks: vec![],
                notes: None,
            },
            &ctx_a,
        )
        .unwrap();
        assert!(cleared.contains("Cleared 1 task(s)."));

        let readded = Tool::execute(
            PlanArgs {
                action: Action::Add,
                id: None,
                title: Some("Restart numbering".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx_a,
        )
        .unwrap();
        assert!(readded.contains("Added #1."));
    }

    #[test]
    fn should_autoloop_tracks_active_plan_tasks() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp, "sess-loop");

        assert!(!should_autoloop(&ctx.config, "sess-loop"));

        Tool::execute(
            PlanArgs {
                action: Action::Add,
                id: None,
                title: Some("Finish refactor".into()),
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        assert!(should_autoloop(&ctx.config, "sess-loop"));

        Tool::execute(
            PlanArgs {
                action: Action::Clear,
                id: None,
                title: None,
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        assert!(!should_autoloop(&ctx.config, "sess-loop"));
    }

    #[test]
    fn plan_args_reject_stale_status_field() {
        let clear_with_status = serde_json::from_value::<PlanArgs>(serde_json::json!({
            "action": "clear",
            "status": "in_progress"
        }));
        assert!(clear_with_status.is_err());

        let update_with_status = serde_json::from_value::<PlanArgs>(serde_json::json!({
            "action": "update",
            "id": 1,
            "status": "in_progress"
        }));
        assert!(update_with_status.is_err());

        let nested_with_status = serde_json::from_value::<PlanArgs>(serde_json::json!({
            "action": "add",
            "tasks": [{
                "title": "Step 1",
                "status": "pending"
            }]
        }));
        assert!(nested_with_status.is_err());
    }

    #[test]
    fn legacy_plan_rows_sort_by_id_and_preserve_order_on_clone() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp, "sess-legacy");

        let conn = tasks::open_tasks_db(&ctx.config).unwrap();
        conn.execute(
            "INSERT INTO tasks (kind, scope_key, id, title, status, priority, notes, created_at, updated_at)
             VALUES
               ('plan', 'sess-legacy', 1, 'First step', 'pending', 'low', '', '2026-01-01 00:00:00', '2026-01-01 00:00:00'),
               ('plan', 'sess-legacy', 2, 'Second step', 'in_progress', 'high', '', '2026-01-01 00:00:00', '2026-01-01 00:00:00')",
            [],
        )
        .unwrap();

        let listed = Tool::execute(
            PlanArgs {
                action: Action::List,
                id: None,
                title: None,
                tasks: vec![],
                notes: None,
            },
            &ctx,
        )
        .unwrap();
        assert!(listed.starts_with("Session plan (2 total):\n"));
        let idx_1 = listed.find("#1 First step").unwrap();
        let idx_2 = listed.find("#2 Second step").unwrap();
        assert!(idx_1 < idx_2, "expected #1 before #2 in:\n{listed}");

        let prompt = format_active_plan_for_prompt(&ctx.config, "sess-legacy", false).unwrap();
        assert!(
            prompt.contains("#1 First step"),
            "expected #1 in prompt:\n{prompt}"
        );
        assert!(
            !prompt.contains("#2 Second step"),
            "should only show current task:\n{prompt}"
        );
        assert!(
            prompt.contains("task 1 of 2"),
            "expected remaining count hint:\n{prompt}"
        );

        clone_session_plan(&ctx.config, "sess-legacy", "sess-cloned").unwrap();
        let cloned_prompt =
            format_active_plan_for_prompt(&ctx.config, "sess-cloned", false).unwrap();
        assert!(
            cloned_prompt.contains("#1 First step"),
            "expected #1 after clone:\n{cloned_prompt}"
        );
        assert!(
            !cloned_prompt.contains("#2 Second step"),
            "should only show current task after clone:\n{cloned_prompt}"
        );
    }

    #[test]
    fn format_active_plan_prompt_indents_multiline_notes() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp, "sess-multiline");

        Tool::execute(
            PlanArgs {
                action: Action::Add,
                id: None,
                title: None,
                tasks: vec![NewPlanTask {
                    title: "Audit the provider contract".into(),
                    notes: "- Inspect `a.ts`\n- Review `b/`".into(),
                }],
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        let prompt = format_active_plan_for_prompt(&ctx.config, "sess-multiline", false).unwrap();
        // First note line stays inline with the title; continuation is indented.
        assert!(
            prompt.contains("- #1 Audit the provider contract — - Inspect `a.ts`"),
            "{}",
            prompt
        );
        assert!(prompt.contains("\n    - Review `b/`"), "{}", prompt);
        // The continuation must not start at column 0 (would break the <plan> block).
        assert!(!prompt.lines().any(|l| l == "- Review `b/`"), "{}", prompt);
    }

    #[test]
    fn parse_markdown_plan_gfm_checkboxes_keeps_unchecked_skips_checked() {
        let md = "- [ ] First step\n- [x] Done step\n- [X] Also done\n* [ ] Second step\n";
        let tasks = parse_markdown_plan(md);
        assert_eq!(
            tasks.iter().map(|t| t.title.as_str()).collect::<Vec<_>>(),
            vec!["First step", "Second step"]
        );
    }

    #[test]
    fn parse_markdown_plan_numbered_and_bulleted_with_notes() {
        let md = concat!(
            "1. Refactor the parser\n",
            "   - touch src/tools/plan.rs\n",
            "   - add tests\n",
            "2. Ship it\n",
            "   ```rust\n",
            "   fn main() {}\n",
            "   ```\n"
        );
        let tasks = parse_markdown_plan(md);
        assert_eq!(tasks.len(), 2, "got: {tasks:?}");
        assert_eq!(tasks[0].title, "Refactor the parser");
        assert!(
            tasks[0].notes.contains("touch src/tools/plan.rs"),
            "{}",
            tasks[0].notes
        );
        assert!(tasks[0].notes.contains("add tests"), "{}", tasks[0].notes);
        assert_eq!(tasks[1].title, "Ship it");
        assert!(
            tasks[1].notes.contains("fn main() {}"),
            "{}",
            tasks[1].notes
        );
    }

    #[test]
    fn parse_markdown_plan_ignores_list_markers_inside_code_fences() {
        let md = concat!(
            "- Real task\n",
            "  ```text\n",
            "  - not a task (inside fence)\n",
            "  ```\n"
        );
        let tasks = parse_markdown_plan(md);
        assert_eq!(tasks.len(), 1, "got: {tasks:?}");
        assert_eq!(tasks[0].title, "Real task");
        // The fenced line is captured as a note, not a separate task.
        assert!(
            tasks[0].notes.contains("not a task (inside fence)"),
            "{}",
            tasks[0].notes
        );
    }

    #[test]
    fn parse_markdown_plan_heading_fallback() {
        let md = concat!(
            "# Top title (ignored)\n",
            "## Setup\n",
            "Install dependencies.\n",
            "### Verify\n",
            "Run the test suite.\n"
        );
        let tasks = parse_markdown_plan(md);
        assert_eq!(tasks.len(), 2, "got: {tasks:?}");
        assert_eq!(tasks[0].title, "Setup");
        assert_eq!(tasks[0].notes, "Install dependencies.");
        assert_eq!(tasks[1].title, "Verify");
        assert_eq!(tasks[1].notes, "Run the test suite.");
    }

    #[test]
    fn parse_markdown_plan_returns_empty_for_non_task_markdown() {
        assert!(parse_markdown_plan("").is_empty());
        assert!(parse_markdown_plan("Just a paragraph.\n\nAnother line.").is_empty());
        // A single h1 heading is not a task (only ##/### count).
        assert!(parse_markdown_plan("# Only a title\nSome text.").is_empty());
    }

    #[test]
    fn parse_markdown_plan_all_checked_items_yield_no_tasks() {
        let md = "- [x] one\n- [X] two\n";
        assert!(parse_markdown_plan(md).is_empty());
    }

    #[test]
    fn header_label_formats_each_action() {
        use serde_json::json;

        assert_eq!(
            Tool::header_label(&json!({ "action": "add", "title": "Fix bug" })),
            Some("\"Fix bug\"".to_string())
        );
        assert_eq!(
            Tool::header_label(&json!({
                "action": "add",
                "tasks": [{ "title": "Only one" }]
            })),
            Some("\"Only one\"".to_string())
        );
        assert_eq!(
            Tool::header_label(&json!({
                "action": "add",
                "tasks": [{ "title": "A" }, { "title": "B" }, { "title": "C" }]
            })),
            Some("3 tasks".to_string())
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "remove", "id": 2 })),
            Some("#2".to_string())
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "update", "id": 3, "title": "Renamed" })),
            Some("#3 \"Renamed\"".to_string())
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "update", "id": 3 })),
            Some("#3".to_string())
        );
        assert_eq!(Tool::header_label(&json!({ "action": "list" })), None);
        assert_eq!(Tool::header_label(&json!({ "action": "clear" })), None);
    }

    #[test]
    fn positional_manual_invocations_parse_and_deserialize() {
        let parse = |raw: &str| -> PlanArgs {
            let (call, _) = crate::tools::parse_manual_tool_call(raw)
                .unwrap_or_else(|e| panic!("failed to parse `{raw}`: {e}"));
            assert_eq!(call.function.name, "plan");
            serde_json::from_value(call.function.arguments)
                .unwrap_or_else(|e| panic!("failed to deserialize `{raw}`: {e}"))
        };

        let listed = parse("plan");
        assert_eq!(listed.action, Action::List);

        let cleared = parse("plan CLEAR");
        assert_eq!(cleared.action, Action::Clear);

        let added = parse(r#"plan add "Write tests" "cover edge cases""#);
        assert_eq!(added.action, Action::Add);
        assert_eq!(added.title.as_deref(), Some("Write tests"));
        assert_eq!(added.notes.as_deref(), Some("cover edge cases"));

        let added_named = parse(r#"plan add title="Ship fix""#);
        assert_eq!(added_named.action, Action::Add);
        assert_eq!(added_named.title.as_deref(), Some("Ship fix"));

        let added_colon = parse(r#"plan:add "Colon step""#);
        assert_eq!(added_colon.action, Action::Add);
        assert_eq!(added_colon.title.as_deref(), Some("Colon step"));

        let removed = parse("plan remove 3");
        assert_eq!(removed.action, Action::Remove);
        assert_eq!(removed.id, Some(3));

        // Note: unquoted `#` starts a shell comment in `shlex::split`, so `#4` must be quoted.
        let removed_hash = parse("plan remove '#4'");
        assert_eq!(removed_hash.action, Action::Remove);
        assert_eq!(removed_hash.id, Some(4));

        let updated = parse(r#"plan update 2 "New title" "Extra note""#);
        assert_eq!(updated.action, Action::Update);
        assert_eq!(updated.id, Some(2));
        assert_eq!(updated.title.as_deref(), Some("New title"));
        assert_eq!(updated.notes.as_deref(), Some("Extra note"));

        let updated_hash = parse(r#"plan update '#5' "Hash title""#);
        assert_eq!(updated_hash.action, Action::Update);
        assert_eq!(updated_hash.id, Some(5));
        assert_eq!(updated_hash.title.as_deref(), Some("Hash title"));
    }
}
