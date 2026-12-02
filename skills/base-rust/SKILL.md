+++
name = "base-rust"
description = "Shared Rust workspace context: lightweight workspace tree, AST repository map, search, file reading, Cargo diagnostics, and Rust engineering standards."
abstract = true
tools = [
    "repo_map",
    "search",
    "read_file",
    "workspace_snapshot",
    "cargo",
]

[[hooks]]
trigger = "on_activate"
tool = "workspace_snapshot"
args = { tree_only = true }

[[hooks]]
trigger = "on_activate"
tool = "repo_map"
args = { action = "map", max_tokens = 8000 }
+++
# Rust Workspace Standards

## Dependencies & External Crate APIs
- **Never guess external crate APIs.** Inspect real type and function signatures with `repo_map` (`crate_name: "<crate>"`, `action: "map"` or `"definition"`) or `read_file` under `~/.cargo/registry/src` before writing code against them.
- **Use `cargo:add` for new dependencies** (never hand-write versions in `Cargo.toml`). Omit `version` so Cargo resolves the latest compatible version and updates `Cargo.lock`. Only add a dependency when `std` or an existing crate in `Cargo.toml` cannot cleanly cover the need.
- **Use `cargo:info` and `cargo:update`** when checking or bumping existing crates.

## Verification Protocol (When Modifying Code)
After making any code change, run via the `cargo` tool in this exact order and fix all issues before finishing:
1. `fmt` — format modified files first (fast, no compile). Re-run after any subsequent edit.
2. `clippy` with `--all-targets` — type-checks and lints lib, bins, tests, and benches in one pass (subsumes `check`). Resolve all warnings.
3. `test` — run the full test suite; existing and new tests must pass.
4. `build` — verify full compilation and linking succeed.

Batch related edits before verifying rather than verifying after every tiny edit. If fixing a clippy, test, or build failure requires further edits, re-run from step 1.
