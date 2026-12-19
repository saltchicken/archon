--!nonstrict
-- Archon TUI — bar status widget.
--
-- Compact at-a-glance status (idle / streaming / settling / error + active model).
-- Clicking it opens the chat panel. Uses the imperative `barWidget` API
-- (setText / setGlyph / setTooltip), which is the pattern shown in the guide.
--
-- Config bridge: this entry owns the plugin's settings declarations
-- ([[widget.setting]] in plugin.toml). To make them available to the service
-- entry regardless of Noctalia's per-entry scoping, we push each value into
-- shared state on every tick (compare-and-write to avoid redundant writes).

local WIDGET_TICK_MS = 200

local K = {
	status = "archon.status",
	model = "archon.model",
}

-- Shared-state keys the service reads for config (see service.luau SET table).
local SET = {
	bin = "archon.set.bin",
	model = "archon.set.model",
	auto_approve = "archon.set.auto_approve",
	transport = "archon.set.transport",
}

local function sget(key) return noctalia.state.get(key) end
local function sset(key, value) noctalia.state.set(key, value) end

local function tr(key)
	local v = noctalia.tr(key)
	if v == nil or v == "" then return key end
	return v
end

--- Push this entry's settings into shared state so the service can read them
--- regardless of entry scoping. Compare-and-write to avoid redundant writes.
local function push_config()
	local pairs = {
		{ "archon_bin", SET.bin },
		{ "model", SET.model },
		{ "auto_approve", SET.auto_approve },
		{ "transport", SET.transport },
	}
	for _, p in ipairs(pairs) do
		local v = noctalia.getConfig(p[1])
		if v ~= nil then
			local cur = sget(p[2])
			if cur ~= v then
				sset(p[2], v)
			end
		end
	end
end

local function apply()
	local status = tostring(sget(K.status) or "idle")
	local model = tostring(sget(K.model) or "")

	local glyph, text
	if status == "streaming" then
		glyph = "loader"
		text = (model ~= "" and model) or "…"
	elseif status == "settling" then
		glyph = "clock"
		text = (model ~= "" and model) or "…"
	elseif status == "error" then
		glyph = "alert-circle"
		text = "!"
	else
		glyph = "robot"
		text = (model ~= "" and model) or tr("widget.idle")
	end

	barWidget.setGlyph(glyph)
	barWidget.setText(text)
	barWidget.setTooltip(tr("widget." .. status))
end

-- ---------------------------------------------------------------------------
-- Entry-point callbacks (must be GLOBAL so the runtime can find them)
-- ---------------------------------------------------------------------------

function update()
	noctalia.setUpdateInterval(WIDGET_TICK_MS)
	push_config()
	apply()
end

function onClick()
	noctalia.togglePanel("chat")
end

function onConfigChanged()
	-- Immediately push updated settings so the service sees them next tick.
	push_config()
end
