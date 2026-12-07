+++
name = "ship"
command = "ship"
description = "Implement a change, review it until clean (no medium+ findings), then commit."
max_iterations = 5

[[steps]]
label = "implement"
skill = "coder"
args = "Work through the active session plan (if a prior review reported findings, address every medium+ finding). {{task}}"
gate = "plan"

[[steps]]
label = "review"
skill = "review"
args = "Review all working-tree changes (`git status` / `git diff`) against the plan and task requirements. {{task}}"
gate = "verdict"
loop_to = "implement"

[[steps]]
label = "commit"
skill = "git-commit"
+++
