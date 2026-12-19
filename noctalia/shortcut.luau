--!nonstrict
-- Archon TUI — control-center quick tile.
--
-- A quick-toggle tile that opens/closes the chat panel and reflects whether a
-- turn is in flight (active while streaming). Uses the confirmed
-- `shortcut.setLabel / setIcon / setActive` API from the guide.

local SHORTCUT_TICK_MS = 250

local K = { status = "archon.status" }

local function sget(key) return noctalia.state.get(key) end

local function tr(key)
	local v = noctalia.tr(key)
	if v == nil or v == "" then return key end
	return v
end

local function render()
	local status = tostring(sget(K.status) or "idle")
	shortcut.setIcon("robot")
	shortcut.setLabel(tr("panel.title"))
	shortcut.setActive(status == "streaming" or status == "settling")
end

-- Initial render at load time (matches the guide's shortcut pattern: top-level
-- render() + re-render on interaction; update() is widget/service only).
render()

-- ---------------------------------------------------------------------------
-- Entry-point callbacks (must be GLOBAL so the runtime can find them)
-- ---------------------------------------------------------------------------
function update()
	noctalia.setUpdateInterval(SHORTCUT_TICK_MS)
	render()
end

function onClick()
	render() -- refresh active state before toggling
	noctalia.togglePanel("chat")
end
