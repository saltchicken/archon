+++
command = "dev"
description = "Efficient Rust dev loop: understand → edit → verify (fmt, clippy --all-targets, test). Consistent every time."
name = "cargo-dev"
+++
# Cargo Dev Loop

Consistent, efficient workflow for Rust development in this workspace. Follow the same steps in the same order every time — do not improvise.

## 1. Understand (before editing)
- Use `repo_map` (`action: "map"` / `"definition"`) and `search` to locate the exact symbols and call sites you need.
- `read_file` the specific files/lines you'll change. Never edit blind.

## 2. Change
- Prefer small, targeted `edit_file` hunks over rewriting whole files.
- New dependency? Use `cargo:add` (never hand-pin versions in Cargo.toml). Only add when std or an existing crate can't cleanly cover it.
- Coding against an external crate? Inspect its real signatures first with `repo_map` (`crate_name`) or `read_file` under `~/.cargo/registry/src`. Never guess APIs.

## 3. Verify (canonical order — do not skip, fix all issues)
Run via the `cargo` tool, in this exact order:
1. `fmt` — format first (fast, no compile). Re-run after any later edit.
2. `clippy` with `--all-targets` — type-checks + lints lib/bins/tests/benches in one pass (subsumes `check`). Fix all warnings.
3. `test` — run the full suite; existing + new tests must pass.
4. `build`   - ensure build is successful. Fix all issues.

## Efficiency rules
- One compile pass: rely on `clippy --all-targets` instead of a separate `check`.
- Batch related edits before verifying, rather than verifying after every tiny edit.
- If fixing clippy/test issues requires edits, re-run `fmt` before you finish.
