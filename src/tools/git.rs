use super::{AsyncTool, ToolContext, ToolMeta, display};
use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

pub struct Tool;

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum GitAction {
    /// Show working tree status (`git status --short --branch`)
    Status,
    /// Show changes between commits, commit and working tree, etc.
    Diff,
    /// Show commit logs (`git log --oneline --decorate -n <limit>`)
    Log,
    /// Show a specific commit's metadata and patch (`git show <target>`)
    Show,
    /// Show what revision and author last modified each line of a file (`git blame <path>`)
    Blame,
    /// List local and remote branches with tracking and latest commit info (`git branch -a -vv`)
    Branch,
    /// Stage files (`git add -- <path>`). Pass "." in `path` to stage all changes.
    Add,
    /// Unstage staged files (`git restore --staged -- <path>`). Pass "." in `path` to unstage all changes.
    Unstage,
    /// Commit staged changes (`git commit -m <message>`)
    Commit,
    /// Stash working directory changes including untracked files (`git stash push -u`). Optional `message` and `path`.
    Stash,
    /// Apply and remove a stashed state (`git stash pop [target]`). Optional `target` like `stash@{0}`.
    StashPop,
    /// Switch to a branch (`git switch <target>`), or create it first when `create` is set (`git switch -c <target>`). `target` is required.
    Switch,
    /// Merge the branch named in `target` into the current branch (`git merge <target>`).
    Merge,
    /// Delete a local branch that is fully merged (`git branch --delete <target>`).
    BranchDelete,
}

#[derive(Deserialize, JsonSchema)]
pub struct GitArgs {
    /// The git operation to perform.
    action: GitAction,
    /// Optional git ref, commit SHA, branch, range (e.g. "HEAD~2..HEAD", "main"), "--staged" (for diff), or stash ref (e.g. "stash@{0}" for `stash_pop`).
    #[serde(default)]
    target: String,
    /// Optional relative file or directory path within the workspace to scope the operation. Required for `blame`, `add`, and `unstage` (use "." for all).
    #[serde(default)]
    path: String,
    /// Maximum number of log entries to return for `log` (default: 15, max: 100).
    #[serde(default)]
    limit: Option<usize>,
    /// When `true` and `action` is `switch`, create the branch if it does not exist (`git switch -c <target>`). Defaults to `false` (`git switch <target>`).
    #[serde(default)]
    create: bool,
    /// Commit message (required when `action` is `commit`, optional description when `action` is `stash`).
    #[serde(default)]
    message: String,
    /// Optional working directory (relative to CWD, or absolute/`~/` under allowed roots). Defaults to CWD.
    #[serde(default)]
    dir: Option<String>,
}

fn validate_git_target(raw: &str, allow_staged: bool) -> Result<Option<&str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if allow_staged && matches!(trimmed, "--staged" | "--cached") {
        return Ok(Some(trimmed));
    }
    // Safe read-only output-formatting flags (no side effects, no file I/O).
    if matches!(
        trimmed,
        "--stat" | "--name-only" | "--shortstat" | "--numstat"
    ) {
        return Ok(Some(trimmed));
    }
    if trimmed.starts_with('-') {
        bail!("Security violation: git target cannot start with '-': '{trimmed}'");
    }
    if trimmed.contains(['\0', '\n', '\r']) {
        bail!("Invalid characters in git target");
    }
    Ok(Some(trimmed))
}

fn require_scoped_path(
    raw: &str,
    must_exist: bool,
    work_dir: &std::path::Path,
    ctx: &ToolContext,
) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("'path' is required for this git action (use '.' for all)");
    }
    if must_exist {
        let target = work_dir.join(super::executor::utils::path::validate_relative_path(
            trimmed,
        )?);
        if !target.exists() {
            bail!("Target path does not exist: '{trimmed}'");
        }
        let canon = super::executor::utils::path::ensure_within_root(&target, work_dir, trimmed)?;
        let skip_hidden = work_dir != ctx.root;
        ctx.ensure_not_excluded_under_opts(&canon, work_dir, skip_hidden)?;
        Ok(pathdiff::diff_paths(&canon, work_dir)
            .unwrap_or(canon)
            .to_string_lossy()
            .into_owned())
    } else {
        Ok(ctx
            .validate_scoped_relative_path_under(work_dir, trimmed)?
            .to_string_lossy()
            .into_owned())
    }
}

fn push_optional_path(
    cmd_args: &mut Vec<String>,
    raw_path: &str,
    work_dir: &std::path::Path,
    ctx: &ToolContext,
) -> Result<()> {
    if !raw_path.trim().is_empty() {
        cmd_args.extend([
            "--".into(),
            require_scoped_path(raw_path, false, work_dir, ctx)?,
        ]);
    }
    Ok(())
}

impl ToolMeta for Tool {
    const NAME: &'static str = "git";
    const DESCRIPTION: &'static str = "Executes git operations (status, diff, log, show, blame, branch, add, unstage, commit, stash, stash_pop, switch, merge, branch_delete) within the workspace.";
    const SUBACTIONS: &'static [&'static str] = &[
        "status",
        "diff",
        "log",
        "show",
        "blame",
        "branch",
        "add",
        "unstage",
        "commit",
        "stash",
        "stash_pop",
        "switch",
        "merge",
        "branch_delete",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("status");
    const PARAM_HINT: &'static str = "<status|diff|log|show|blame|branch|add|unstage|commit|stash|stash_pop|switch|merge|branch_delete> [target|path]";
    const SHORT_SUMMARY: &'static str = "Run workspace git operations (status, diff, log, show, blame, branch, add, unstage, commit, stash, switch, merge).";
    type Args = GitArgs;

    fn positional_keys(
        _token: &str,
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> &'static [&'static str] {
        if !map.contains_key("action") {
            &["action"]
        } else {
            match map
                .get("action")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
            {
                "blame" | "add" | "unstage" => &["path"],
                "commit" => &["message", "target", "path"],
                _ => &["target", "path"],
            }
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        let target = args
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let path = args
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();

        if !target.is_empty() {
            Some(target.to_string())
        } else if !path.is_empty() && matches!(action, "blame" | "add" | "unstage") {
            Some(path.to_string())
        } else {
            None
        }
    }

    fn format_result(args: &Value, result: &str, is_error: bool) -> String {
        if is_error || result.trim().is_empty() {
            return result.to_string();
        }
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        if matches!(action, "diff" | "show") {
            let fence = display::fence_for_content(result);
            format!("{fence}diff\n{result}\n{fence}")
        } else {
            result.to_string()
        }
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        let require_write = !matches!(
            args.action,
            GitAction::Status
                | GitAction::Diff
                | GitAction::Log
                | GitAction::Show
                | GitAction::Blame
                | GitAction::Branch
        );
        let work_dir = ctx.resolve_command_dir(args.dir.as_deref(), require_write)?;
        let mut cmd_args: Vec<String> = vec!["--no-pager".into()];

        let empty_msg = match args.action {
            GitAction::Status => {
                cmd_args.extend(["status".into(), "--short".into(), "--branch".into()]);
                push_optional_path(&mut cmd_args, &args.path, &work_dir, ctx)?;
                "Working tree clean."
            }
            GitAction::Diff => {
                cmd_args.extend(["diff".into(), "--no-ext-diff".into()]);
                if let Some(t) = validate_git_target(&args.target, true)? {
                    cmd_args.push(t.into());
                }
                push_optional_path(&mut cmd_args, &args.path, &work_dir, ctx)?;
                "No differences found."
            }
            GitAction::Log => {
                let n = args.limit.unwrap_or(15).clamp(1, 100);
                cmd_args.extend([
                    "log".into(),
                    "--oneline".into(),
                    "--decorate".into(),
                    format!("-n{n}"),
                ]);
                if let Some(t) = validate_git_target(&args.target, false)? {
                    cmd_args.push(t.into());
                }
                push_optional_path(&mut cmd_args, &args.path, &work_dir, ctx)?;
                "No commits found."
            }
            GitAction::Show => {
                let target = validate_git_target(&args.target, false)?.unwrap_or("HEAD");
                cmd_args.extend(["show".into(), "--no-ext-diff".into(), target.into()]);
                push_optional_path(&mut cmd_args, &args.path, &work_dir, ctx)?;
                "No commit output."
            }
            GitAction::Blame => {
                let path = require_scoped_path(&args.path, true, &work_dir, ctx)?;
                cmd_args.push("blame".into());
                if let Some(t) = validate_git_target(&args.target, false)? {
                    cmd_args.push(t.into());
                }
                cmd_args.extend(["--".into(), path]);
                "No blame output."
            }
            GitAction::Branch => {
                cmd_args.extend(["branch".into(), "-a".into(), "-vv".into()]);
                "No branches found."
            }
            GitAction::Add => {
                let path = require_scoped_path(&args.path, false, &work_dir, ctx)?;
                cmd_args.extend(["add".into(), "--".into(), path]);
                "Files staged successfully."
            }
            GitAction::Unstage => {
                let path = require_scoped_path(&args.path, false, &work_dir, ctx)?;
                cmd_args.extend(["restore".into(), "--staged".into(), "--".into(), path]);
                "Files unstaged successfully."
            }
            GitAction::Commit => {
                let msg = args.message.trim();
                if msg.is_empty() {
                    bail!("'message' cannot be empty for git commit");
                }
                cmd_args.extend(["commit".into(), "-m".into(), msg.to_string()]);
                "Commit created."
            }
            GitAction::Stash => {
                cmd_args.extend(["stash".into(), "push".into(), "-u".into()]);
                let msg = args.message.trim();
                if !msg.is_empty() {
                    cmd_args.extend(["-m".into(), msg.to_string()]);
                }
                push_optional_path(&mut cmd_args, &args.path, &work_dir, ctx)?;
                "Changes stashed."
            }
            GitAction::StashPop => {
                cmd_args.extend(["stash".into(), "pop".into()]);
                if let Some(t) = validate_git_target(&args.target, false)? {
                    cmd_args.push(t.into());
                }
                "Stash popped successfully."
            }
            GitAction::Switch => {
                let name = validate_git_target(&args.target, false)?.ok_or_else(|| {
                    anyhow::anyhow!("'target' (branch name) is required for switch")
                })?;
                cmd_args.push("switch".into());
                if args.create {
                    cmd_args.push("-c".into());
                }
                cmd_args.push(name.into());
                if args.create {
                    "Branch created and checked out."
                } else {
                    "Switched branch."
                }
            }
            GitAction::Merge => {
                let src = validate_git_target(&args.target, false)?.ok_or_else(|| {
                    anyhow::anyhow!("'target' (branch to merge) is required for merge")
                })?;
                cmd_args.extend(["merge".into(), src.into()]);
                "Merge complete."
            }
            GitAction::BranchDelete => {
                let name = validate_git_target(&args.target, false)?.ok_or_else(|| {
                    anyhow::anyhow!("'target' (branch to delete) is required for branch_delete")
                })?;
                cmd_args.extend(["branch".into(), "--delete".into(), name.into()]);
                "Branch deleted."
            }
        };

        ctx.run_command_in(&work_dir, "git", &cmd_args, empty_msg)
            .await
    }
}
