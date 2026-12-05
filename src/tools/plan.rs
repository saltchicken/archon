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
    #[serde(
        default,
        deserialize_with = "super::executor::utils::serde_helpers::opt_i64"
    )]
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
    let visible: &[super::tasks::TaskRow] = if show_all {
        &active
    } else {
        &active[..1]
    };
    let mut lines = Vec::with_capacity(visible.len());
    for r in visible {
        let note_suffix = if r.notes.trim().is_empty() {
            String::new()
        } else {
            format!(" — {}", r.notes.trim())
        };
        lines.push(format!("- #{} {}{}", r.id, r.title, note_suffix));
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

impl ToolMeta for Tool {
    const NAME: &'static str = "plan";
    const DESCRIPTION: &'static str = "Manage a session-scoped execution plan (`list`, `add`, `update`, `remove`, `clear`) to track active multi-step work across turns and compactions. The plan is an ordered queue: the FIRST task is the current one, and when a task finishes remove it with `action: \"remove\"` and its `id` so the next becomes current.";
    const SUBACTIONS: &'static [&'static str] = &["list", "add", "update", "remove", "clear"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "[list|add|update|remove|clear] [title=...] [id=...]";
    const SHORT_SUMMARY: &'static str =
        "Manage a session-scoped execution plan of tasks across turns and compactions.";

    type Args = PlanArgs;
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
        assert!(removed.contains("Removed task #1."));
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
        assert!(prompt.contains("#1 First step"), "expected #1 in prompt:\n{prompt}");
        assert!(!prompt.contains("#2 Second step"), "should only show current task:\n{prompt}");
        assert!(prompt.contains("task 1 of 2"), "expected remaining count hint:\n{prompt}");

        clone_session_plan(&ctx.config, "sess-legacy", "sess-cloned").unwrap();
        let cloned_prompt =
            format_active_plan_for_prompt(&ctx.config, "sess-cloned", false).unwrap();
        assert!(cloned_prompt.contains("#1 First step"), "expected #1 after clone:\n{cloned_prompt}");
        assert!(!cloned_prompt.contains("#2 Second step"), "should only show current task after clone:\n{cloned_prompt}");
    }
}
