# Archon TUI — a Noctalia plugin

An alternative front-end for **Archon** (the AI coding assistant) that lives in
the **Noctalia** shell instead of a terminal. It gives you a chat panel, live
streaming output, session resume, and model selection — rendered with
Noctalia's native `ui.*` controls rather than ratatui.

This is a **bridge**: the plugin does not reimplement Archon's engine. It drives
the existing `archon` binary (headless mode) and renders whatever comes back.

## What it is / is not

| | |
|---|---|
| ✅ | A self-contained Noctalia plugin (`plugin.toml` + `*.luau`). No Rust changes. |
| ✅ | Streaming chat, Markdown rendering, prompt input, session resume, model selection, status bar. |
| ⚠️ | Interactive tool approval, live session *list*, memory/plan editors are **limited** over the current bridge (see [Parity scope](#parity-scope)). |
| 🔌 | A clean **transport seam** so a richer protocol (HTTP/SSE) can be dropped in later without touching the UI. |

## Architecture

```
┌─────────────┐   shared state    ┌──────────────────────────┐
│  panel.luau │◄─────────────────►│        service.luau       │
│  widget.luau│   (noctalia.state)│  ┌──────────────────────┐ │
│  shortcut.  │   commands via    │  │  Transport (seam)     │ │
│    luau     │   cmd_queue       │  │  HeadlessTransport ───┼─┼──► archon -p … --session … -m …
└─────────────┘   (JSON array)    │  │  (future: HttpSse…)   │ │
                                  │  └──────────────────────┘ │
                                  └──────────────────────────┘
```

- **`service.luau`** — the single owner of the Archon process and the only writer
  of run-lifecycle shared state. It exposes a `Transport` interface
  (`name()` / `start(opts, onLine)` / `stop()`) and selects an implementation by
  config. Today only `HeadlessTransport` exists; a future `HttpSseTransport`
  implements the same methods and is selected by changing one setting.
- **`panel.luau`** — the chat surface. Reads shared state on each tick, re-renders
  only when it changes, and sends commands (send / stop / new) by appending to a
  sequenced command queue in shared state.
- **`widget.luau`** — bar status (idle / streaming / settling / error + model);
  click opens the panel. Hosts the user-facing settings and pushes them into
  shared state so the service can read them regardless of entry scoping.
- **`shortcut.luau`** — control-center tile that toggles the panel.

Entries talk to each other **only** through `noctalia.state` (shared in-memory
state scoped to this plugin). The service is the sole process owner, so there is
never more than one `archon` run in flight.

## How it talks to Archon (the bridge)

For each prompt the service spawns a headless run and streams its stdout:

```
archon -p "<prompt>" [--session <id>] [-m <model>] [-y]
```

Key facts this relies on (verified against `src/cli.rs`):

- Over a **pipe** (subprocess), Archon emits **raw Markdown source**, not
  pre-rendered ANSI (`markdown_enabled = stdout.is_terminal() && !no_markdown`).
  That is exactly what we want: the plugin feeds that source to Noctalia's
  `ui.markdown`, which does the rendering.
- ANSI colors are on unless `NO_COLOR` is set, so the service **strips ANSI
  escape sequences** in Luau before storing text (robust regardless of env).
- `--session [id]` resumes a session (bare = most recent); `-m` selects a model;
  `-y` auto-approves tools.

### Completion detection

`noctalia.runStream` has **no** completion/exit/stderr callback (confirmed
against the Noctalia API guide). The service therefore uses a **two-threshold
silence heuristic**:

| Threshold | Value | Effect |
|-----------|-------|--------|
| `QUIET_MS` | 5 000 ms | Display flips from "streaming" to "settling" (spinner stops) |
| `RELEASE_MS` | 8 000 ms | The in-flight guard releases; the next run is allowed |

Any resumed output **re-asserts both** (self-correcting), so a long tool call
that pauses stdout for >5 s does not prematurely release the guard. If no output
was produced at all by the time the guard releases, the service sets a helpful
error message ("No response received — archon may have failed to start…").

A richer transport (HTTP/SSE) would replace this heuristic with a real
completion signal via the `Transport` seam.

### Command queue

The panel and service communicate commands through a **sequenced queue** in
shared state (`archon.cmd_queue`, a JSON array of `{seq, action, ...}`):

1. The panel appends a command with an incremented `seq`.
2. The service drains all entries with `seq > cmd_done` in order on each tick.
3. The service writes back the highest processed `seq` to `archon.cmd_done`.

This prevents the single-slot overwrite loss that would occur if two commands
arrived within one 100 ms tick.

### Config flow (robust to entry scoping)

Settings are declared under `[[widget.setting]]` in `plugin.toml`. To make them
available to the service entry regardless of Noctalia's per-entry scoping:

1. The **widget** pushes each setting value into shared state
   (`archon.set.bin`, `archon.set.model`, etc.) on every tick (compare-and-write).
2. The **service** reads config via a fallback chain:
   shared state → `noctalia.getConfig(key)` → default.

This means setting changes take effect on the next run without a plugin reload,
and work even if Noctalia scopes settings per-entry.

## Parity scope (honest limits)

Achievable over the current headless bridge:

- ✅ Streaming assistant output (line-by-line via `noctalia.runStream`)
- ✅ Markdown rendering (headings, code blocks, lists, tables) via `ui.markdown`
- ✅ Prompt input + submit
- ✅ Session resume (`--session`) and model selection (`-m`)
- ✅ Status bar (idle / streaming / settling / error, active model)
- ✅ Concurrency safety (in-flight guard prevents double-spawn)
- ✅ Error surfacing (zero-output completion → helpful message)

Limited or not available over this bridge:

- ⚠️ **Interactive tool approval** — headless either auto-approves (`-y`) or
  blocks on a TTY; the plugin cannot answer an interactive prompt. Use
  `auto_approve` for unattended runs.
- ⚠️ **Live session list / rename / delete** — would need to read Archon's
  SQLite store or a new CLI command; not exposed over headless stdout.
- ⚠️ **Memory editor / plan view / mid-session controls** — not surfaced by the
  headless run's output stream.
- ⚠️ **Stop** is best-effort: the documented API has no "kill child" handle, so
  the plugin stops *rendering* further output (and discards late lines via a
  generation counter) but may not terminate the process. The process will finish
  on its own or be killed by the OS when Noctalia exits.
- ⚠️ **Process error details** — stderr is not captured by `runStream`; the
  service can only detect "no output produced" as a failure signal.

These gaps are precisely what a richer transport (HTTP/SSE) would close — see
below.

## Swapping in a richer protocol (the seam)

`service.luau` defines:

```lua
-- Transport interface (duck-typed):
--   name()                          -> string
--   start(opts, onLine)             -- begin a run; opts = {prompt, session_id, model, auto_approve}
--   stop()                          -- best-effort cancel
local transport = make_transport()  -- picks impl by config.transport
```

To add an HTTP/SSE backend later: implement `HttpSseTransport` with the same
three methods (using `noctalia.httpStream`), register it in `make_transport`,
and set `transport = "http"`. **No UI changes required** — the panel/widget only
ever read shared state. A richer backend can also report completion/exit so the
silence heuristic is no longer needed, and provide a real kill handle for Stop.

## Settings

| key | type | default | meaning |
|-----|------|---------|---------|
| `archon_bin` | string | `archon` | path to the archon binary |
| `model` | string | `""` | default model preset passed via `-m` |
| `auto_approve` | bool | `false` | pass `-y` (auto-approve tools) |
| `transport` | string | `headless` | `headless` \| `http` (future) |

## Loading & testing

1. Place this directory where Noctalia discovers plugins (or point the plugin
   loader at it).
2. Ensure `archon` is on your `PATH` (or set `archon_bin`).
3. Enable the plugin; the bar widget appears. Click it (or the control-center
   tile) to open the chat panel.
4. Validate with `noctalia plugins lint` and the Noctalia Python validator before
   publishing (see the Noctalia Plugin Development Guide).

## UI prop compatibility

The development guide lists the `ui.*` control *names* and confirms handler
patterns (`onChange` via `ui.toggle`, inline functions via `ui.button`) but
does not document content-prop names for `ui.input` / `ui.markdown`. This
plugin maximizes compatibility by:

- Passing **both** `value` and `text` to `ui.input` (Luau tables ignore
  unknown keys; the runtime reads whichever it recognizes).
- Passing **both** `text` and `content` to `ui.markdown`.
- Using **inline function handlers** (confirmed by the guide's button example)
  rather than string-name → global resolution.
- Keeping a **Send button** as a submit path independent of input props.

If your build uses different prop names entirely, adjust the call sites in
`panel.luau` (each is isolated and commented).

## Files

```
noctalia/
  plugin.toml          manifest (entries + settings)
  service.luau         transport seam + shared-state bridge (process owner)
  panel.luau           chat UI
  widget.luau          bar status widget + config push
  shortcut.luau        control-center toggle tile
  translations/en.json i18n strings
```
