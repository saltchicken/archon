+++
auto_approve = [
    "git:status",
    "git:branch",
    "git:switch",
    "git:log",
    "git:merge",
    "git:branch_delete",
]
command = "merge"
description = "Merge the current feature branch into main (fast-forward preferred), then delete the branch and verify. Never pushes."
name = "git-merge"
tools = ["git"]
+++
Merge the current feature branch into `main` and delete it. Use the `git` tool throughout.

## 1. Verify preconditions
Run `git` (`action: "status"`) and `git` (`action: "branch"`).

- **Confirm you are on a feature branch** (anything other than `main`/`master`, not detached `HEAD`). Remember the exact branch name — it is the merge source.
  - If you are **already on `main` or `master`**, there is nothing to merge: report this and stop. Do not switch, merge, or delete anything.
- **Note the working-tree state** from `git status`:
  - Untracked files (e.g. `?? src/scratch.rs`) do not block the merge — note them but leave them alone.
  - If there are **uncommitted tracked changes**, warn that they will carry over to `main` after the switch, and confirm the branch is otherwise ready. Do not commit or discard anything unless asked.

## 2. Merge into main
1. Switch to the default branch with `git` (`action: "switch"`, `target: "main"`). If the repo uses `master`, use that instead (infer from `git branch`).
2. Merge the feature branch with `git` (`action: "merge"`, `target: "<feature-branch>"`).
   - A **fast-forward** result is ideal — report it as such.
   - A **merge commit** is acceptable; report that one was created.
   - If the merge **conflicts or fails**, stop immediately. Report the conflicting files and do not force, reset, or attempt to resolve unless explicitly asked.

## 3. Delete the branch
Only after a successful merge, delete it with `git` (`action: "branch_delete"`, `target: "<feature-branch>"`). Use the safe delete (it must already be merged). If deletion is refused because the branch is not fully merged, stop and report why — do not force-delete.

## 4. Verify and report
Run `git` (`action: "branch"`) and `git` (`action: "log"`, `limit: 5`) to confirm:
- The feature branch is gone and `main` is checked out at the merged commit.
- Report how far `main` is ahead of `origin/main`.

**Do not push.** Mention that `main` is ahead of `origin/main` and that you can `git push` when ready, but do not run it unless explicitly asked. Summarize: which branch was merged, whether it was a fast-forward or merge commit, that the branch was deleted, and any untracked files left in the tree.
