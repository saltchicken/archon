//! The `plan` tool: a session-scoped execution plan.
//!
//! CRUD is delegated to the shared [`super::tasks`] engine; this module adds the
//! session-specific behavior — system-prompt injection, autoloop gating, and
//! plan cloning/cleanup on session fork/delete.

use super::tasks::{self, Action, NewTask, TaskKind, TaskPriority, TaskStatus};
use super::{BlockingTool, ToolContext};
use crate::config::Config;
use anyhow::Result;
use schemars::JsonSchema;
use serde::Deserialize;

pub struct Tool;

/// Lifecycle status for session plan tasks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    /// Queued / not started.
    #[default]
    Pending,
    /// Actively being worked on.
    InProgress,
}

impl From<PlanStatus> for TaskStatus {
    fn from(status: PlanStatus) -> Self {
        match status {
            PlanStatus::Pending => Self::Pending,
            PlanStatus::InProgress => Self::InProgress,
        }
    }
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct NewPlanTask {
    /// Short, actionable step description.
    pub title: String,
    /// Optional initial status (`pending`, `in_progress`). Defaults to `pending`.
    #[serde(default)]
    pub status: PlanStatus,
    /// Optional details, file paths, or acceptance notes.
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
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
    /// Task status (`pending`, `in_progress`) for `add`, `update`, or filtering `list`.
    #[serde(default)]
    pub status: Option<PlanStatus>,
    /// Optional notes for `add` or `update`.
    #[serde(default)]
    pub notes: Option<String>,
}

/// Formats active session plan tasks for injection into the system prompt each
/// turn. Plans are backed by SQLite (see [`super::tasks`]), so they persist
/// across `/compact` and session reloads; this function simply reads the current
/// state and renders it for the model.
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

    let mut lines = Vec::with_capacity(active.len());
    for r in &active {
        let note_suffix = if r.notes.trim().is_empty() {
            String::new()
        } else {
            format!(" — {}", r.notes.trim())
        };
        lines.push(format!(
            "- #{} {} {}{}",
            r.id,
            r.status.label(),
            r.title,
            note_suffix
        ));
    }

    let instruction = if ask_user_enabled {
        "Active session plan (update with the `plan` tool as you make progress; valid statuses are only `pending` and `in_progress` — there is NO completed/done status, so when a task finishes remove it with `action: \"remove\"` and its `id`; if you need user input before continuing, call `ask_user`):"
    } else {
        "Active session plan (update with the `plan` tool as you make progress; valid statuses are only `pending` and `in_progress` — there is NO completed/done status, so when a task finishes remove it with `action: \"remove\"` and its `id`):"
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
        "INSERT OR REPLACE INTO tasks (kind, scope_key, id, title, status, priority, notes, created_at, updated_at)
         SELECT 'plan', ?2, id, title, status, priority, notes, created_at, updated_at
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

impl BlockingTool for Tool {
    const NAME: &'static str = "plan";
    const DESCRIPTION: &'static str = "Manage a session-scoped execution plan (`list`, `add`, `update`, `remove`, `clear`) to track active multi-step work across turns and compactions. Valid statuses are only `pending` and `in_progress`. There is NO completed/done status: when a task finishes, remove it with `action: \"remove\"` and its `id`.";
    const SUBACTIONS: &'static [&'static str] = &["list", "add", "update", "remove", "clear"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str =
        "[list|add|update|remove|clear] [title=...] [id=...] [status=...]";
    const SHORT_SUMMARY: &'static str =
        "Manage a session-scoped execution plan of tasks across turns and compactions.";

    type Args = PlanArgs;

    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let session_id = ctx
            .session_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("default");
        let tasks: Vec<NewTask> = args
            .tasks
            .into_iter()
            .map(|t| NewTask {
                title: t.title,
                status: t.status.into(),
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
                status: args.status.map(Into::into),
                priority: None,
                notes: args.notes,
                show_priority: false,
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
                        status: PlanStatus::InProgress,
                        notes: "src/tools/plan.rs".into(),
                    },
                    NewPlanTask {
                        title: "Register in tools.rs".into(),
                        status: PlanStatus::Pending,
                        notes: String::new(),
                    },
                ],
                status: None,
                notes: None,
            },
            &ctx_a,
        )
        .unwrap();
        assert!(added.contains("#1 [in_progress] Implement plan tool"));
        assert!(added.contains("#2 [pending] Register in tools.rs"));

        let prompt_a = format_active_plan_for_prompt(&ctx_a.config, "sess-a", true).unwrap();
        assert!(prompt_a.contains("<plan>"));
        assert!(prompt_a.contains("Implement plan tool"));
        assert!(prompt_a.contains("call `ask_user`"));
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
                status: None,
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
                status: None,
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
                status: None,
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
                status: Some(PlanStatus::InProgress),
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
                status: None,
                notes: None,
            },
            &ctx,
        )
        .unwrap();

        assert!(!should_autoloop(&ctx.config, "sess-loop"));
    }

    #[test]
    fn plan_args_reject_blocked_status() {
        let top_level = serde_json::from_value::<PlanArgs>(serde_json::json!({
            "action": "add",
            "title": "Waiting on user",
            "status": "blocked"
        }));
        assert!(top_level.is_err());

        let nested = serde_json::from_value::<PlanArgs>(serde_json::json!({
            "action": "add",
            "tasks": [{
                "title": "Waiting on user",
                "status": "blocked"
            }]
        }));
        assert!(nested.is_err());
    }
}
