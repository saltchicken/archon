+++
command = "feature"
description = "Create a feature branch when on main/master, implement a change, review it until clean (no medium+ findings), then commit."
max_iterations = 5
name = "feature"

[[steps]]
args = "Ensure work is on a feature branch (branch setup only — do not implement changes; use any task description solely to derive the branch name). {{task}}"
label = "branch"
model = "qwen3.8:27b-remote"
skill = "git-branch"

[[steps]]
args = "Work through the active session plan (if a prior review reported findings, address every medium+ finding). {{task}}"
gate = "plan"
label = "implement"
skill = "coder"

[[steps]]
args = "Review all working-tree changes (`git status` / `git diff`) against the plan and task requirements. {{task}}"
gate = "verdict"
gate_model = "qwen3.8:27b-remote"
label = "review"
loop_to = "implement"
skill = "review"

[[steps]]
context = "isolated"
label = "commit"
model = "qwen3.8:27b-remote"
skill = "git-commit"
+++
