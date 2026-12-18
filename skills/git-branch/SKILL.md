+++
auto_approve = [
    "git:status",
    "git:branch",
    "git:switch",
]
command = "branch"
description = "Ensure work is isolated on a feature branch before making changes (creates feature/<slug> from main/master, or keeps an existing non-default branch)."
name = "git-branch"
tools = ["git"]
+++
Inspect the repository with `git` (`action: "status"` and `action: "branch"`).

1. **Check the current branch** from `git status` (`## <branch>...`):
   - If you are **already on a non-default branch** (anything other than `main` or `master`, and not detached `HEAD`), keep it as-is—do **not** create a nested branch. Briefly confirm the active branch name and working-tree state.
   - If you are on **`main` or `master`**:
     - Note whether any uncommitted or untracked changes already exist in `git status`.
     - Derive a **specific, descriptive** kebab-case branch name prefixed with `feature/` by extracting the concrete action and subject from the task description (e.g. task "add OAuth login flow" → `feature/add-oauth-login`; task "fix null pointer in session cleanup" → `feature/fix-session-cleanup-null`). **Never use generic placeholders** like `implement-task`, `new-feature`, `update-code`, or `do-thing` — the name must reflect *what* is being changed.
       - **Never ask the user and never stay on `main`/`master`.** Always create a branch in this step. If the task description is vague, short, or empty (e.g. "Implement A"), still derive a slug from whatever text is available (e.g. "A" → `feature/a`); if there is genuinely no usable text at all, fall back to a timestamped slug such as `feature/change-YYYYMMDD-HHMMSS`. Do not block on clarification — pick the best name you can and proceed.
     - Ensure the name does not collide with any existing local branch from `git branch` (append a distinguishing suffix if needed).
     - Create and check out the branch using `git` (`action: "switch"`, `target: "<branch>"`, `create: true`).
     - Report the new branch name—and if pre-existing uncommitted or untracked changes were carried over from `main`/`master`, explicitly list them so downstream steps know they existed beforehand.
   - If `HEAD` is detached or the workspace is not a git repository, report the current state without forcing a branch switch.

Do not edit files, start implementation, or create commits in this step — once the branch is ready, report the branch status and stop.
