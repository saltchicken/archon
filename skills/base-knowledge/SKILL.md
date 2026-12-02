+++
name = "base-knowledge"
description = "Abstract base: retrieves relevant workspace lessons from the coder knowledge collection on activation and defines the knowledge storage protocol."
abstract = true
tools = ["knowledge"]

[[hooks]]
trigger = "on_activate"
tool = "knowledge"
args = { action = "query", query = "{{args}}", collection = "coder", limit = 5 }
+++
## Knowledge Protocol

A pre-turn hook has already queried the `coder` knowledge collection for entries relevant to your current task. **Read those results carefully** — they contain architecture decisions, gotchas, patterns, and build quirks from previous sessions that are directly applicable.

### Storing New Knowledge
Call `knowledge:add` **only** when you discover something genuinely reusable for future sessions:
- **Architecture decisions** — "We use X instead of Y because Z"
- **Gotchas / footguns** — non-obvious invariants or edge cases that break callers
- **Non-obvious patterns** — project-specific error handling, layering, or state conventions
- **Build/test quirks** — required flags, feature gates, or environment constraints

**Do NOT store:**
- Generic programming knowledge the model already knows
- Temporary debugging steps ("I tried X, it didn't work")
- Code that is already in the repo (use `read_file` / `repo_map` instead)

When storing:
- Use `collection = "coder"` and `scope = "workspace"`.
- Write a specific, searchable title (e.g. `"Auth token refresh uses sliding window"`, not `"notes"`).
- Split distinct ideas into separate `knowledge:add` calls — one chunk per idea.

Quality bar: *"If I came back to this codebase in three months with no context, would this note save me more than two minutes?"* If yes, store it.
