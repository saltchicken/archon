--!nonstrict
-- Archon TUI — chat panel (main UI surface).
--
-- Renders entirely from shared state written by service.luau. It never owns the
-- Archon process; it only reads state and sends sequenced commands back via a
-- small queue in shared state.
--
-- Rendering strategy: re-render every tick while streaming/settling (live text
-- + spinner) and on any signature change otherwise, to avoid needless rebuilds
-- when idle.
--
-- ROBUSTNESS (ui.input props — verified as far as possible against the guide):
--   * `onChange` handler name: CONFIRMED by the guide's ui.toggle example.
--   * Inline function handlers: CONFIRMED by the guide's ui.button example.
--   * Content prop: UNDOCUMENTED. We pass both `value` and `text` (Luau tables
--     ignore unknown keys; the runtime reads whichever it recognizes).
--   * `ui.markdown({ text })`, `ui.scroll(props, children)`: conventional props,
--     consistent with ui.label's `text` pattern.
--   * The Send button provides a submit path independent of input props.

local PANEL_TICK_MS = 100

local K = {
	status = "archon.status",
	messages = "archon.messages",
	model = "archon.model",
	session_id = "archon.session_id",
	error = "archon.error",
	cmd_queue = "archon.cmd_queue",
	cmd_done = "archon.cmd_done",
}

local function sget(key) return noctalia.state.get(key) end
local function sset(key, value) noctalia.state.set(key, value) end

-- Defensive translation: fall back to the key itself if a string is missing.
local function tr(key)
	local v = noctalia.tr(key)
	if v == nil or v == "" then return key end
	return v
end

-- The service stores the message list as a JSON string; decode defensively.
local function dec_messages()
	local raw = sget(K.messages)
	if type(raw) ~= "string" then return {} end
	local ok, v = pcall(noctalia.json.decode, raw)
	if not ok or type(v) ~= "table" then return {} end
	return v
end

-- Decode the command queue (JSON array of {seq, action, ...}).
local function dec_queue()
	local raw = sget(K.cmd_queue)
	if type(raw) ~= "string" then return {} end
	local ok, v = pcall(noctalia.json.decode, raw)
	if not ok or type(v) ~= "table" then return {} end
	return v
end

-- Local UI state.
local draft = ""
local last_sig = nil
local input_ever_fired = false   -- runtime self-check for ui.input props
local input_warned = false       -- only warn once
local open_time = 0              -- ms timestamp of onOpen
-- Monotonic command sequence, seeded from the service's last-processed seq so
-- commands are never dropped as "already done" across a panel reload.
local seq = tonumber(sget(K.cmd_done)) or 0

--- Append a command to the shared queue. The service drains all entries with
--- seq > cmd_done in order, so rapid successive commands are never lost.
local function enqueue(cmd)
	seq = seq + 1
	cmd.seq = seq
	local q = dec_queue()
	table.insert(q, cmd)
	sset(K.cmd_queue, noctalia.json.encode(q))
end

local function trimmed(s)
	return (tostring(s or ""):gsub("^%s+", ""):gsub("%s+$", ""))
end

local function send_prompt(text)
	text = trimmed(text)
	if text == "" then return end
	enqueue({ action = "send", prompt = text })
	draft = ""
	last_sig = nil -- force a re-render so the input clears
end

-- ---------------------------------------------------------------------------
-- Tree builders
-- ---------------------------------------------------------------------------
local function message_block(msg)
	local role = tostring(msg.role or "assistant")
	local content = tostring(msg.content or "")
	local header_color = "secondary"
	local label_text = tr("panel.archon")
	if role == "user" then
		header_color = "primary"
		label_text = tr("panel.you")
	elseif role == "system" then
		label_text = tr("panel.system")
	end
	return ui.column({ gap = 4 }, {
		ui.label({ text = label_text, fontSize = 12, fontWeight = "bold", color = header_color }),
		-- Pass both `text` and `content` (consistent with ui.label's `text` pattern;
		-- Luau ignores unknown keys so the runtime reads whichever it recognizes).
		ui.markdown({ text = content, content = content }),
	})
end

local function status_indicator()
	local status = tostring(sget(K.status) or "idle")
	if status == "streaming" then
		-- Time-based frame (not tick-counted) so it animates even if other work
		-- consumes ticks — mirrors the Archon TUI spinner approach.
		local frames = { "◐", "◓", "◑", "◒" }
		local idx = (math.floor(noctalia.nowMs() / 120) % #frames) + 1
		return ui.row({ gap = 6, align = "center" }, {
			ui.label({ text = frames[idx], fontSize = 14 }),
			ui.label({ text = tr("panel.status.streaming"), color = "primary" }),
		})
	elseif status == "settling" then
		-- Guard not yet released; output may still arrive.
		return ui.row({ gap = 6, align = "center" }, {
			ui.label({ text = "…", fontSize = 14 }),
			ui.label({ text = tr("panel.status.settling"), color = "secondary" }),
		})
	elseif status == "error" then
		return ui.label({
			text = tr("panel.status.error") .. ": " .. tostring(sget(K.error) or ""),
			color = "#EF5350",
		})
	end
	return ui.label({ text = tr("panel.status.idle"), color = "secondary" })
end

local function render()
	local msgs = dec_messages()
	local model = tostring(sget(K.model) or "")
	local status = tostring(sget(K.status) or "idle")

	local conv_children = {}
	if #msgs == 0 then
		table.insert(conv_children, ui.label({ text = tr("panel.empty"), color = "secondary" }))
	else
		for _, m in ipairs(msgs) do
			table.insert(conv_children, message_block(m))
		end
	end

	panel.render(ui.column({ gap = 12 }, {
		-- Header
		ui.row({ gap = 8, align = "center" }, {
			ui.glyph({ name = "robot", size = 16, color = "primary" }),
			ui.label({ text = tr("panel.title"), fontSize = 16, fontWeight = "bold", growFlex = 1 }),
			ui.button({ glyph = "close", variant = "ghost", onClick = function() panel.close() end }),
		}),

		-- Status bar
		ui.row({ gap = 8, align = "center" }, {
			status_indicator(),
			ui.spacer(),
			ui.label({ text = (model ~= "" and ("model: " .. model) or ""), color = "secondary", fontSize = 12 }),
		}),

		-- Conversation
		ui.scroll({ growFlex = 1 }, {
			ui.column({ gap = 12 }, conv_children),
		}),

		-- Prompt input + send
		-- ROBUSTNESS: The Noctalia guide confirms ui.input exists and shows
		-- `onChange` as a valid handler prop (via the ui.toggle example), but does
		-- not document the content prop name. We pass BOTH `value` and `text`
		-- (Luau tables ignore unknown keys, so the runtime reads whichever it
		-- knows). Handlers use inline functions (confirmed by the ui.button
		-- example) to avoid global-resolution dependencies.
		ui.row({ gap = 8, align = "center" }, {
			ui.input({
				value = draft,
				text = draft,
				placeholder = tr("panel.placeholder"),
				onChange = function(v)
					draft = tostring(v or "")
					input_ever_fired = true
				end,
				onSubmit = function(t)
					send_prompt(tostring(t or ""))
				end,
				growFlex = 1,
			}),
			ui.button({ glyph = "send", onClick = function() send_prompt(draft) end }),
		}),

		-- Actions: stop / new chat / model
		ui.row({ gap = 8, align = "center" }, {
			ui.button({
				glyph = "stop",
				variant = "ghost",
				tooltip = tr("panel.stop_tooltip"),
				onClick = function() enqueue({ action = "stop" }) end,
			}),
			ui.button({ glyph = "eraser", variant = "ghost", onClick = function() enqueue({ action = "new" }) end }),
			ui.label({ text = tr("panel.model"), color = "secondary", fontSize = 12 }),
			ui.input({
				value = model,
				text = model,
				placeholder = "model",
				onChange = function(v)
					sset(K.model, tostring(v or ""))
				end,
				growFlex = 1,
			}),
		}),
	}))
end

-- ---------------------------------------------------------------------------
-- Change detection
-- ---------------------------------------------------------------------------
local function signature()
	local msgs = dec_messages()
	local lastlen = 0
	if #msgs > 0 then
		lastlen = #tostring(msgs[#msgs].content or "")
	end
	return table.concat({
		tostring(sget(K.status)),
		tostring(sget(K.model)),
		tostring(#msgs),
		tostring(lastlen),
		tostring(sget(K.error)),
		draft,
	}, "|")
end

-- ---------------------------------------------------------------------------
-- Entry-point callbacks (must be GLOBAL so the runtime can find them)
-- ---------------------------------------------------------------------------

-- Throttle for onFrameTick: while streaming we want smooth updates (~80 ms);
-- when idle we only re-render on signature change (no time gate needed).
local FRAME_TICK_MIN_MS = 80
local last_frame_render = 0

--- Core tick logic shared by onFrameTick and update (fallback).
local function tickPanel()
	-- Runtime self-check: if the input field never received a change event
	-- within 3 s of opening, the ui.input prop names likely differ from our
	-- assumption. Log a diagnostic to help the user debug.
	if not input_ever_fired and not input_warned and open_time > 0 then
		if noctalia.nowMs() - open_time >= 3000 then
			input_warned = true
			noctalia.log("archon/tui WARNING: ui.input onChange never fired — prop names may differ. Try 'text' instead of 'value', or 'onInput' instead of 'onChange'. The Send button still works as a fallback.")
		end
	end

	local sig = signature()
	local status = tostring(sget(K.status) or "idle")
	local active = (status == "streaming" or status == "settling")
	if active or sig ~= last_sig then
		render()
		last_sig = sig
	end
end

--- Primary periodic callback for panel entries (Noctalia guide: panels use
--- onFrameTick after setNeedsFrameTick(true); update() is widget/service only).
function onFrameTick(_deltaMs)
	local now = noctalia.nowMs()
	local status = tostring(sget(K.status) or "idle")
	if status == "streaming" or status == "settling" then
		-- Active: throttle to ~80 ms for smooth spinner + live text.
		if now - last_frame_render >= FRAME_TICK_MIN_MS then
			last_frame_render = now
			tickPanel()
		end
	else
		-- Idle/error: cheap signature check every frame is fine (no render unless changed).
		tickPanel()
	end
end

--- Fallback: if the runtime does call update() for panels, this works too.
function update()
	noctalia.setUpdateInterval(PANEL_TICK_MS)
	tickPanel()
end

function onOpen(_context)
	-- Enable per-frame ticks (the documented mechanism for panel entries).
	if panel.setNeedsFrameTick then
		panel.setNeedsFrameTick(true)
	end
	last_frame_render = 0
	open_time = noctalia.nowMs()
	input_ever_fired = false
	input_warned = false
	-- One-time diagnostic: helps debug if ui.input props differ from expectation.
	noctalia.log("archon/tui panel opened (ui.input: passing value+text, onChange inline fn)")
	render()
end

function onClose()
	-- Stop frame ticks to avoid unnecessary CPU usage when the panel is hidden.
	if panel.setNeedsFrameTick then
		panel.setNeedsFrameTick(false)
	end
end

-- Fallback global callbacks (the UI tree uses inline functions; these exist in
-- case the runtime prefers string-name → global resolution, or for external use).
function onDraftChange(value)
	draft = tostring(value or "")
	input_ever_fired = true
end

function onSubmitPrompt(text)
	send_prompt(tostring(text or ""))
end

function onModelChange(value)
	sset(K.model, tostring(value or ""))
end
