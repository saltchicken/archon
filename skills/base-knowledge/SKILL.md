+++
name = "base-knowledge"
description = "Abstract base: defines the knowledge retrieval and storage protocol for the coder knowledge collection."
abstract = true
tools = ["knowledge"]
+++
## Knowledge Protocol

The `coder` knowledge collection holds architecture decisions, gotchas, patterns, and build quirks from prior sessions. **There is no automatic lookup — retrieve it proactively.** Query the `coder` collection yourself at these moments, using the concrete signal you have in hand (crate name, symbol, error code):
- **Before writing code against an external crate** — search for that crate's known gotchas first.
- **When `clippy`/`test`/`build` fails** — search for the error code or message before debugging blind.
- **Before a non-trivial refactor** — search for related architecture decisions and invariants.

Read any matching results carefully — they are directly applicable to the task.

### When to Store
Call `knowledge:add` when you discover something genuinely reusable for future sessions:
- **Gotchas / footguns** — non-obvious invariants, edge cases, or API traps that break callers (highest-value category).
- **Architecture decisions** — "We use X instead of Y because Z."
- **Non-obvious patterns** — project-specific error handling, layering, or state conventions.
- **Build/test quirks** — required flags, feature gates, or environment constraints.

**Capture trigger (do not skip):** the moment you *resolve* a non-obvious error — especially after `clippy`/`test`/`build` fails and you fix it, or after failing the same thing twice — store the distilled lesson **before moving on**. Store the *lesson* (why it failed + the fix), not the debugging journey.

**Do NOT store:**
- Generic Rust knowledge the model already knows.
- The step-by-step debugging process ("I tried X, then Y") — only the final distilled cause + fix.
- Code that is already in the repo (use `read_file` / `repo_map` instead).

### How to Store
- **Scope by reusability** (this decides where the note lives):
  - `scope = "global"` for anything that would hold in *any* Rust project: external crate APIs and their gotchas (e.g. macroquad, ratatui, tokio), general tooling lessons, error→fix patterns. **Default reusable lessons here** so they survive the sandbox.
  - `scope = "workspace"` only for facts tied to *this* codebase: its architecture decisions, internal conventions, project-specific build quirks.
  - Test: *"Would this still be true and useful in a completely different Rust project?"* Yes → global. No → workspace.
- **Put the trigger in the title.** The title is what retrieval matches against, so lead with the concrete signal — crate name, function/symbol, and error code where applicable. E.g. `"macroquad draw_text: font_size must be f32 (E0308)"`, not `"notes"`.
- **Structure gotchas as Symptom → Cause → Fix.** For error/footgun lessons, write the body so it's scannable and complete:
  - **Symptom** — the exact error message or broken behavior.
  - **Context** — crate@version or module, if version-specific.
  - **Cause** — why it happens.
  - **Fix** — what to do instead.
- **One idea per call.** Split distinct lessons into separate `knowledge:add` calls.

Quality bar: *"If I came back with no context, would this note save me more than two minutes?"* If yes, store it.
