//! The `todo` tool: a persistent global todo backlog.
//!
//! CRUD is delegated to the shared [`super::tasks`] engine.

use super::tasks::{self, Action, NewTask, TaskKind, TaskPriority, TaskStatus};
use super::{BlockingTool, ToolContext, ToolMeta};
use anyhow::Result;
use schemars::JsonSchema;
use serde::Deserialize;

pub struct Tool;

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct NewTodoTask {
    /// Short description of the todo task.
    pub title: String,
    /// Optional priority (`low`, `medium`, `high`). Defaults to `medium`.
    #[serde(default)]
    pub priority: TaskPriority,
    /// Optional initial status (`pending`, `in_progress`, `blocked`). Defaults to `pending`.
    #[serde(default)]
    pub status: TaskStatus,
    /// Optional notes or context.
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct TodoArgs {
    /// Operation to perform: `list` (default), `add`, `update`, `remove`, or `clear`.
    #[serde(default)]
    pub action: Action,
    /// Todo ID (for `update` or `remove`).
    #[serde(default)]
    pub id: Option<i64>,
    /// Todo title (for single `add` or `update`).
    #[serde(default)]
    pub title: Option<String>,
    /// Batch of todo tasks to add in a single call (for `add`).
    #[serde(default)]
    pub tasks: Vec<NewTodoTask>,
    /// Todo status (`pending`, `in_progress`, `blocked`) for `add`, `update`, `list`, or `clear`.
    #[serde(default)]
    pub status: Option<TaskStatus>,
    /// Todo priority (`low`, `medium`, `high`) for `add` or `update`.
    #[serde(default)]
    pub priority: Option<TaskPriority>,
    /// Optional notes for `add` or `update`.
    #[serde(default)]
    pub notes: Option<String>,
}

impl ToolMeta for Tool {
    const NAME: &'static str = "todo";
    const DESCRIPTION: &'static str = "Manage a persistent global todo backlog (`list`, `add`, `update`, `remove`, `clear`). Passive tracker — does not trigger autoloop or inject into the system prompt.";
    const SUBACTIONS: &'static [&'static str] = &["list", "add", "update", "remove", "clear"];
    const DEFAULT_ACTION: Option<&'static str> = Some("list");
    const PARAM_HINT: &'static str = "[list|add|update|remove|clear] [id=...] [title=...]";
    const SHORT_SUMMARY: &'static str = "Manage a persistent global todo backlog.";
    const NUDGE_ON_RECOVERY_BY_DEFAULT: bool = false;
    type Args = TodoArgs;

    fn positional_keys(
        token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        tasks::positional_keys(token, map, Self::SUBACTIONS, true)
    }

    fn apply_positional_arg(token: &str, map: &mut serde_json::Map<String, serde_json::Value>) {
        tasks::apply_positional_arg(token, map, Self::SUBACTIONS, true);
    }
}

impl BlockingTool for Tool {
    fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let tasks: Vec<NewTask> = args
            .tasks
            .into_iter()
            .map(|t| NewTask {
                title: t.title,
                status: t.status,
                priority: t.priority,
                notes: t.notes,
            })
            .collect();

        tasks::execute(
            &ctx.config,
            tasks::ExecParams {
                kind: TaskKind::Todo,
                scope_key: String::new(),
                action: args.action,
                id: args.id,
                title: args.title,
                tasks,
                status: args.status,
                priority: args.priority,
                notes: args.notes,
                show_priority: true,
                show_status: true,
                header_label: "Todos",
                empty_message: "No todos found.",
                noun: "todo",
            },
        )
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;

    fn test_ctx(tmp: &tempfile::TempDir) -> ToolContext {
        let mut cfg = Config::default();
        cfg.app.history_dir = tmp.path().to_string_lossy().into_owned();
        cfg.workspace = Some(tmp.path().to_string_lossy().into_owned());
        ToolContext {
            root: tmp.path().to_path_buf(),
            max_output_size: 32_768,
            active_skill: None,
            session_id: None,
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
        }
    }

    #[test]
    fn backlog_add_update_remove_and_clear() {
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&tmp);

        let added = Tool::execute(
            TodoArgs {
                action: Action::Add,
                id: None,
                title: None,
                tasks: vec![
                    NewTodoTask {
                        title: "Refactor markdown parser".into(),
                        priority: TaskPriority::High,
                        status: TaskStatus::Pending,
                        notes: "src/ui/markdown.rs".into(),
                    },
                    NewTodoTask {
                        title: "Add Windows clipboard".into(),
                        priority: TaskPriority::Low,
                        status: TaskStatus::Pending,
                        notes: String::new(),
                    },
                ],
                status: None,
                priority: None,
                notes: None,
            },
            &ctx,
        )
        .unwrap();
        assert!(added.contains("#1 [pending] [HIGH] Refactor markdown parser"));
        assert!(added.contains("#2 [pending] [low] Add Windows clipboard"));

        let updated = Tool::execute(
            TodoArgs {
                action: Action::Update,
                id: Some(1),
                title: None,
                tasks: vec![],
                status: Some(TaskStatus::Blocked),
                priority: None,
                notes: None,
            },
            &ctx,
        )
        .unwrap();
        assert!(updated.contains("#1 [blocked] [HIGH] Refactor markdown parser"));
        assert!(updated.contains("1 blocked"));

        let removed = Tool::execute(
            TodoArgs {
                action: Action::Remove,
                id: Some(1),
                title: None,
                tasks: vec![],
                status: None,
                priority: None,
                notes: None,
            },
            &ctx,
        )
        .unwrap();
        assert!(removed.contains("Removed todo #1 (\"Refactor markdown parser\")."));
        let remaining = removed.split("\n\n").nth(1).unwrap_or("");
        assert!(!remaining.contains("Refactor markdown parser"));

        let cleared = Tool::execute(
            TodoArgs {
                action: Action::Clear,
                id: None,
                title: None,
                tasks: vec![],
                status: None,
                priority: None,
                notes: None,
            },
            &ctx,
        )
        .unwrap();
        assert!(cleared.contains("Cleared 1 todo(s)."));
    }

    #[test]
    fn positional_manual_invocations_parse_and_deserialize() {
        let parse = |raw: &str| -> TodoArgs {
            let (call, _) = crate::tools::parse_manual_tool_call(raw)
                .unwrap_or_else(|e| panic!("failed to parse `{raw}`: {e}"));
            assert_eq!(call.function.name, "todo");
            serde_json::from_value(call.function.arguments)
                .unwrap_or_else(|e| panic!("failed to deserialize `{raw}`: {e}"))
        };

        let default_list = parse("todo");
        assert_eq!(default_list.action, Action::List);
        assert_eq!(default_list.status, None);

        let cleared = parse("todo clear");
        assert_eq!(cleared.action, Action::Clear);
        assert_eq!(cleared.status, None);

        let cleared_upper = parse("todo CLEAR");
        assert_eq!(cleared_upper.action, Action::Clear);

        let cleared_status = parse("todo clear pending");
        assert_eq!(cleared_status.action, Action::Clear);
        assert_eq!(cleared_status.status, Some(TaskStatus::Pending));

        let listed_status = parse("todo list IN_PROGRESS");
        assert_eq!(listed_status.action, Action::List);
        assert_eq!(listed_status.status, Some(TaskStatus::InProgress));

        let added = parse(r#"todo add "Write tests" "cover edge cases""#);
        assert_eq!(added.action, Action::Add);
        assert_eq!(added.title.as_deref(), Some("Write tests"));
        assert_eq!(added.notes.as_deref(), Some("cover edge cases"));

        let added_named = parse(r#"todo add title="Ship fix""#);
        assert_eq!(added_named.action, Action::Add);
        assert_eq!(added_named.title.as_deref(), Some("Ship fix"));

        let added_colon = parse(r#"todo:add "Colon todo""#);
        assert_eq!(added_colon.action, Action::Add);
        assert_eq!(added_colon.title.as_deref(), Some("Colon todo"));

        let removed = parse("todo remove 3");
        assert_eq!(removed.action, Action::Remove);
        assert_eq!(removed.id, Some(3));

        // Note: unquoted `#` starts a shell comment in `shlex::split`, so `#4` must be quoted.
        let removed_hash = parse("todo remove '#4'");
        assert_eq!(removed_hash.action, Action::Remove);
        assert_eq!(removed_hash.id, Some(4));

        let updated = parse(r#"todo update 2 "New title" "Extra note""#);
        assert_eq!(updated.action, Action::Update);
        assert_eq!(updated.id, Some(2));
        assert_eq!(updated.title.as_deref(), Some("New title"));
        assert_eq!(updated.notes.as_deref(), Some("Extra note"));

        let updated_hash = parse(r#"todo update '#5' "Hash title""#);
        assert_eq!(updated_hash.action, Action::Update);
        assert_eq!(updated_hash.id, Some(5));
        assert_eq!(updated_hash.title.as_deref(), Some("Hash title"));

        // Invalid status filter fails deserialization instead of silently clearing all.
        let (bad_call, _) = crate::tools::parse_manual_tool_call("todo clear typo").unwrap();
        assert!(serde_json::from_value::<TodoArgs>(bad_call.function.arguments).is_err());
    }
}
