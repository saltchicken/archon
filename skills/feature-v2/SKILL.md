+++
command = "feature-v2"
description = "Create a feature branch when on main/master, research relevant code, implement a change, review it until clean (no medium+ findings), then commit."
max_iterations = 5
name = "feature-v2"

[[steps]]
args = "Ensure work is on a feature branch (branch setup only — do not implement changes; use any task description solely to derive the branch name). {{task}}"
context = "isolated"
label = "branch"
model = "qwen3.8:27b"
skill = "git-branch"

[[steps]]
args = "Prepare an implementation-oriented codebase map for: {{task}}. Use the conversation above to identify what is already verified; call `subagent` only for remaining codebase details, callers/invariants, or test patterns needed before implementing. In the subagent brief, explicitly request a query of the `coder` knowledge collection for gotchas, architecture decisions, and error→fix patterns relevant to the specific crates/symbols this task will touch, and fold any matching notes into the synthesis so the implement step has them in context. If full verified file/symbol context is already established in the conversation, briefly summarize the implementation map without spawning a redundant subagent."
label = "research"
skill = "research"

[[steps]]
args = "Use the prior research summary to build and work through the active session plan (if a prior review reported findings, address every medium+ finding). {{task}}"
gate = "plan"
label = "implement"
skill = "coder"

[[steps]]
args = "Review all working-tree changes (`git status` / `git diff`) against the plan and task requirements. {{task}}"
gate = "verdict"
gate_model = "qwen3.8:27b"
label = "review"
loop_to = "implement"
skill = "review"

[[steps]]
context = "isolated"
label = "commit"
model = "qwen3.8:27b"
skill = "git-commit"
+++
