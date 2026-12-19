+++
name = "base-lua"
description = "Shared Lua workspace context: lightweight workspace tree, AST repository map, search, file reading, Lua toolchain (luacheck/stylua/busted/luarocks), and Lua engineering standards."
abstract = true
tools = [
    "repo_map",
    "search",
    "read_file",
    "lua",
]

[[hooks]]
trigger = "on_activate"
tool = "repo_map"
args = { action = "tree" }

[[hooks]]
trigger = "on_activate"
tool = "repo_map"
args = { action = "map", max_tokens = 8000 }
+++
# Lua Workspace Standards

## Dependencies & External Modules
- **Use `lua:rocks_add` for new dependencies** (never hand-edit a manifest). Pass the package name (e.g. `lua-cjson`) and an optional version constraint; omit the version to let LuaRocks resolve the latest compatible release.
- **Inspect installed modules before writing code against them.** Use `lua:rocks_list` to see what is installed; if external rock directories (such as `~/.luarocks/share/lua` or `/usr/share/lua`) are configured in `app.read_roots`, use `read_file` / `search` there to confirm real function signatures and return shapes rather than guessing an external module's API.
- **Prefer the standard library** (`table`, `string`, `math`, `os`, `io`, `coroutine`) before reaching for a third-party rock.

## Verification Protocol (When Modifying Code)
After making any code change, run via the `lua` tool in this exact order and fix all issues before finishing:
1. `format` — format modified files first with `stylua` (fast, no execution). Re-run after any subsequent edit.
2. `lint` — run `luacheck`; resolve all warnings (undefined globals, unused variables/arguments, shadowing).
3. `test` — run the `busted` suite; existing and new specs must pass.
4. `run` — execute the entrypoint script to confirm it loads and behaves as expected.

Batch related edits before verifying rather than verifying after every tiny edit. If fixing a lint, test, or run failure requires further edits, re-run from step 1.

## Lua-Specific Pitfalls
- **`nil` vs `false`:** only `nil` and `false` are falsy — `0`, `""`, and `{}` are all truthy. Guard optional fields with explicit `== nil` checks, not truthiness.
- **Table indexing is 1-based.** Off-by-one bugs at the `0` boundary are the most common Lua error; use `#t` for length and `ipairs`/`pairs` deliberately (order is not guaranteed for `pairs`).
- **Metatables drive OOP and `__index` chains.** When a lookup "works but returns the wrong thing," check the metatable chain before assuming a logic bug.
- **Closures capture upvalues by reference**, not by value — a loop that closes over a local will share one variable unless you pass it as a parameter.
- **`pcall`/`xpcall`** are the error-handling idiom; there is no `try/catch`. Prefer them around I/O and dynamic `require`.

## Conventions
- Keep modules returning a table of functions (or a class) and require them by dotted path (`local json = require("cjson")`).
- Name test files `*_spec.lua` so `busted` discovers them; keep specs independent and deterministic.
- Follow the project's `.stylua.toml` / `.luacheckrc` if present — do not fight the configured style.
