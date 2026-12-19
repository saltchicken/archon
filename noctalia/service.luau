--!nonstrict
-- Archon TUI — bridge service (process owner + shared-state writer).
--
-- This entry is the SINGLE owner of the Archon process and the ONLY writer of
-- the run-lifecycle shared state that panel.luau / widget.luau / shortcut.luau
-- render from. It exposes a small `Transport` seam so a richer protocol
-- (HTTP/SSE) can be swapped in later without touching any UI entry.
--
-- Design notes / assumptions (see README.md for the full picture):
--   * `noctalia.runStream(argv, onLine)` is assumed NON-BLOCKING: onLine fires
--     as stdout lines arrive while this entry keeps ticking. It has NO
--     completion/exit/stderr callback (confirmed against the guide), so we
--     detect "done" heuristically and cannot surface process errors or kill
--     the child — both are closed by a richer transport via the seam below.
--   * Completion uses TWO thresholds so the safety guard is never released on a
--     brief silence (which is common during long tool runs):
--       - QUIET_MS:   the display flips to "settling" (spinner stops).
--       - RELEASE_MS: the in-flight guard releases, allowing the next run.
--     Any resumed output re-asserts both (self-correcting).
--   * Concurrency is prevented by construction: `start_run` refuses while a run
--     is in flight, and a "run generation" counter discards output from any
--     superseded (stopped) process.
--   * Shared-state values that are complex (message list, command queue) are
--     stored as JSON strings via the confirmed `noctalia.json` API.

local TICK_MS = 100        -- service tick rate (command drain + state flush)
local QUIET_MS = 5000      -- silence before the display stops showing "streaming"
local RELEASE_MS = 8000    -- silence before the in-flight guard releases (next run allowed)

-- Namespaced shared-state keys (scoped to this plugin by the "archon." prefix).
local K = {
	status = "archon.status",         -- "idle" | "streaming" | "settling" | "error"
	messages = "archon.messages",     -- JSON array of { role, content }
	model = "archon.model",           -- active model preset (string)
	session_id = "archon.session_id", -- session to resume on next send (string)
	error = "archon.error",           -- last error message ("" if none)
	cmd_queue = "archon.cmd_queue",   -- JSON array of { seq, action, ... } (panel writes)
	cmd_done = "archon.cmd_done",     -- last processed command seq (number; service writes)
}

-- Settings pushed by the widget into shared state (robust to entry scoping).
local SET = {
	bin = "archon.set.bin",
	model = "archon.set.model",
	auto_approve = "archon.set.auto_approve",
	transport = "archon.set.transport",
}

-- ---------------------------------------------------------------------------
-- Config: robust to entry scoping. Prefer the value the widget pushed into
-- shared state, fall back to getConfig (same-entry), then a default. Read live
-- per-run so setting changes take effect without a reload.
-- ---------------------------------------------------------------------------
local function cfg(key, set_key, default)
	local v = noctalia.state.get(set_key)
	if v ~= nil then return v end
	v = noctalia.getConfig(key)
	if v ~= nil then return v end
	return default
end

local function cfg_str(key, set_key, default)
	local v = cfg(key, set_key, default)
	if v == nil then return default end
	return tostring(v)
end

local function cfg_bool(key, set_key, default)
	local v = cfg(key, set_key, default)
	if v == nil then return default end
	return v == true or v == "true"
end

-- ---------------------------------------------------------------------------
-- Small helpers
-- ---------------------------------------------------------------------------

--- Strip ANSI escape sequences (CSI, OSC, and single-char Fe codes). Defensive:
--- in pipe mode Archon emits no ANSI on stdout, but this keeps us safe if that
--- ever changes.
local function strip_ansi(s)
	s = s:gsub("\x1b\\[[0-9;?]*[A-Za-z]", "") -- CSI: ESC [ <params> <letter>
	s = s:gsub("\x1b\\][^\x07]*\x07", "")     -- OSC: ESC ] ... BEL
	s = s:gsub("\x1b[@-Z\\-_]", "")           -- Fe / single-char escapes
	return s
end

local function sget(key) return noctalia.state.get(key) end
local function sset(key, value) noctalia.state.set(key, value) end

--- Decode a JSON-string shared-state value into a table; returns `fallback` on
--- any failure (missing key, non-string, bad JSON, wrong type).
local function decode_table(raw, fallback)
	if type(raw) ~= "string" then return fallback end
	local ok, v = pcall(noctalia.json.decode, raw)
	if ok and type(v) == "table" then return v end
	return fallback
end

-- ---------------------------------------------------------------------------
-- Local (authoritative) bridge state.
-- ---------------------------------------------------------------------------
local messages = {}
local active_run = false         -- SAFETY GUARD: a run is in flight (prevents concurrency)
local display_streaming = false  -- UX: show the spinner
local last_output_at = 0
local produced_output = false
local error_msg = ""             -- non-empty => status "error"
local gen = 0                    -- run generation; discards output from superseded runs
local dirty = false
local inited = false
local last_status = nil          -- publish de-duplication
local last_error = nil

local function init_state()
	if inited then return end
	inited = true
	messages = {}
	sset(K.status, "idle")
	sset(K.messages, noctalia.json.encode({}))
	sset(K.model, cfg_str("model", SET.model, ""))
	sset(K.session_id, "")
	sset(K.error, "")
	sset(K.cmd_done, 0)
end

local function flush_messages()
	if not dirty then return end
	dirty = false
	sset(K.messages, noctalia.json.encode(messages))
end

local function append_assistant_line(line)
	local last = messages[#messages]
	if last == nil or last.role ~= "assistant" then
		table.insert(messages, { role = "assistant", content = "" })
		last = messages[#messages]
	end
	local suffix = line:sub(-1) == "\n" and "" or "\n"
	last.content = last.content .. line .. suffix
end

local function current_status()
	if error_msg ~= "" then return "error" end
	if not active_run then return "idle" end
	return display_streaming and "streaming" or "settling"
end

local function publish_status()
	local st = current_status()
	if st ~= last_status then
		last_status = st
		sset(K.status, st)
	end
	if error_msg ~= last_error then
		last_error = error_msg
		sset(K.error, error_msg)
	end
end

-- ---------------------------------------------------------------------------
-- Transport seam
--
-- Interface (duck-typed):
--   name()                          -> string
--   start(opts, onLine)             -- begin a run; opts = {prompt, session_id, model, auto_approve}
--   stop()                          -- best-effort cancel
--
-- Add a new backend by implementing the same three methods and returning it
-- from make_transport(); no UI entry needs to change. A richer backend can also
-- report completion/exit so the heuristic below is no longer needed.
-- ---------------------------------------------------------------------------

local function make_headless_transport()
	local t = {}
	t.name = "headless"

	function t.start(opts, onLine)
		local argv = { cfg_str("archon_bin", SET.bin, "archon") }
		table.insert(argv, "-p")
		table.insert(argv, opts.prompt or "")
		if opts.session_id and opts.session_id ~= "" then
			table.insert(argv, "--session")
			table.insert(argv, opts.session_id)
		end
		if opts.model and opts.model ~= "" then
			table.insert(argv, "-m")
			table.insert(argv, opts.model)
		end
		if opts.auto_approve then
			table.insert(argv, "-y")
		end
		noctalia.log("archon: " .. table.concat(argv, " "))
		-- Assumed non-blocking; onLine is invoked per stdout line.
		noctalia.runStream(argv, function(line)
			onLine(line)
		end)
	end

	function t.stop()
		-- Best-effort only (no kill handle in the documented API). The caller
		-- bumps `gen` so any late output from this run is discarded.
		noctalia.log("archon: stop requested (best-effort; child may keep running)")
	end

	return t
end

local function make_transport()
	local transport = cfg_str("transport", SET.transport, "headless")
	if transport == "http" then
		-- Future: return make_http_sse_transport() using noctalia.httpStream.
		noctalia.log("transport 'http' not implemented yet; falling back to headless")
	end
	return make_headless_transport()
end

local transport = make_transport()

-- ---------------------------------------------------------------------------
-- Run lifecycle
-- ---------------------------------------------------------------------------
local function start_run(prompt)
	if active_run then
		-- A run is still in flight (or settling). Refuse to spawn a second one.
		error_msg = "A turn is still in progress — wait for it to finish or press Stop."
		publish_status()
		return
	end
	error_msg = ""
	table.insert(messages, { role = "user", content = prompt })
	dirty = true
	active_run = true
	display_streaming = true
	produced_output = false
	last_output_at = noctalia.nowMs()

	gen = gen + 1
	local my_gen = gen

	transport.start(
		{
			prompt = prompt,
			session_id = sget(K.session_id) or "",
			model = (sget(K.model) or "") ~= "" and (sget(K.model)) or cfg_str("model", SET.model, ""),
			auto_approve = cfg_bool("auto_approve", SET.auto_approve, false),
		},
		function(line)
			if gen ~= my_gen then return end -- superseded by Stop/New; discard
			local clean = strip_ansi(line)
			if clean ~= "" then
				append_assistant_line(clean)
				produced_output = true
				error_msg = ""           -- output arrived; clear any pending error
				display_streaming = true
				active_run = true        -- re-assert (self-correct if we'd released)
			end
			last_output_at = noctalia.nowMs()
			dirty = true
			publish_status()
		end
	)
	publish_status()
end

local function stop_run()
	if not active_run then return end
	active_run = false
	display_streaming = false
	gen = gen + 1 -- invalidate the in-flight run's output closure
	publish_status()
	transport.stop()
end

local function new_chat()
	stop_run()
	messages = {}
	dirty = true
	error_msg = ""
	sset(K.messages, noctalia.json.encode({}))
	sset(K.session_id, "")
	publish_status()
end

-- ---------------------------------------------------------------------------
-- Command dispatch (panel -> service via a sequenced queue in shared state).
-- The panel is the sole writer of `cmd_queue`; the service is the sole reader
-- and the sole writer of `cmd_done`. This avoids the single-slot overwrite loss.
-- ---------------------------------------------------------------------------
local function dispatch(cmd)
	if type(cmd) ~= "table" then return end
	local action = cmd.action
	if action == "send" then
		local prompt = tostring(cmd.prompt or "")
		if prompt ~= "" then
			start_run(prompt)
		end
	elseif action == "stop" then
		stop_run()
	elseif action == "new" then
		new_chat()
	elseif action == "resume" then
		sset(K.session_id, tostring(cmd.session_id or ""))
	end
end

local function drain_cmd_queue()
	local q = decode_table(sget(K.cmd_queue), {})
	if #q == 0 then return end
	local done = tonumber(sget(K.cmd_done)) or 0
	local max_seq = done
	local processed = false
	for _, cmd in ipairs(q) do
		local s = tonumber(cmd.seq) or 0
		if s > done then
			dispatch(cmd)
			if s > max_seq then max_seq = s end
			processed = true
		end
	end
	if processed then
		sset(K.cmd_done, max_seq)
		-- Trim: clear the queue since all entries are now processed. This bounds
		-- memory growth over long sessions (the panel starts fresh next time).
		sset(K.cmd_queue, noctalia.json.encode({}))
	end
end

-- ---------------------------------------------------------------------------
-- Completion heuristic (two thresholds; self-correcting on resumed output).
-- ---------------------------------------------------------------------------
local function tick_completion()
	if not active_run then return end
	local silence = noctalia.nowMs() - last_output_at
	if display_streaming and silence >= QUIET_MS then
		display_streaming = false -- show "settling"
	end
	if silence >= RELEASE_MS then
		active_run = false        -- release the guard: next run allowed
		display_streaming = false
		if not produced_output then
			error_msg = "No response received — archon may have failed to start, or the model/session is invalid. Check that `archon` is on PATH and the model name is correct."
		else
			error_msg = "" -- completed with output; clear any stale error (e.g. a rejected send)
		end
	end
	publish_status()
end

-- ---------------------------------------------------------------------------
-- Entry-point callbacks (must be GLOBAL so the runtime can find them)
-- ---------------------------------------------------------------------------

function update()
	noctalia.setUpdateInterval(TICK_MS)
	init_state()
	drain_cmd_queue()
	tick_completion()
	flush_messages()
end

function onEnable()
	init_state()
	noctalia.log("archon/tui bridge enabled (transport=" .. transport.name .. ")")
end

function onConfigChanged()
	-- Keep the active model in sync with the (possibly changed) default.
	sset(K.model, cfg_str("model", SET.model, ""))
end

function onExit(_signal, reason)
	active_run = false
	display_streaming = false
	gen = gen + 1
	publish_status()
	transport.stop()
	noctalia.log("archon/tui bridge exiting (" .. tostring(reason) .. ")")
end

-- External control (mirrors Archon's own `archon send` IPC):
--   noctalia msg plugin archon/tui:bridge <target> send "your prompt"
--   noctalia msg plugin archon/tui:bridge <target> stop
--   noctalia msg plugin archon/tui:bridge <target> new
function onIpc(event, payload)
	if event == "send" then
		local text = tostring(payload or "")
		if text ~= "" then
			start_run(text)
		end
	elseif event == "stop" then
		stop_run()
	elseif event == "new" then
		new_chat()
	end
end
