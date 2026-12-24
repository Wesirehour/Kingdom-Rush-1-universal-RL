-- Live graphical AI watch mode: runs the REAL graphical Kingdom Rush window
-- while streaming observations to Python (scripts/watch_ai.py) and executing AI actions live!
io.stdout:setvbuf("no")
io.stderr:setvbuf("no")

require("main_orig")

local core = require("kr_headless_core")
local orig_load = love.load
local orig_update = love.update

local target_lvl = tonumber(os.getenv("KR_WATCH_LEVEL")) or 1
local target_mode = tonumber(os.getenv("KR_WATCH_MODE")) or 1
local target_diff = tonumber(os.getenv("KR_WATCH_DIFF")) or 3
local speed_mult = tonumber(os.getenv("KR_WATCH_SPEED")) or 1
local frame_skip = tonumber(os.getenv("KR_WATCH_SKIP")) or 15

local hooked_store = nil
local last_decision_tick = -999
local RESP_PREFIX = "KR_VOBS:"

local function attach_core_to_live_game(g)
    core.store = g.store
    core.simulation = g.simulation
    core.signal = require("hump.signal")
    core.V = require("hump.vector-light")
    core.U = require("utils")
    core.E = require("entity_db")
    core.P = require("path_db")
    core.W = require("wave_db")
    core.GR = require("grid_db")
    core.GS = require("game_settings")
    core.UP = require("upgrades")
    core.LU = require("level_utils")
    core.tower_menus = require("data.tower_menus_data")
    core.bit = require("bit")
    core.auto_reflex = true
    core.max_lives = g.store.lives or 20
    core.powers = {
        [1] = { unlocked = false, ready_ts = 0, cooldown = 60, blocked_until = 0 },
        [2] = { unlocked = false, ready_ts = 0, cooldown = 10, blocked_until = 0 },
    }
    core.next_wave_ready = false
    core._build_waypoints_and_slots()
    hooked_store = g.store
    last_decision_tick = -999
end

local function sync_live_gui_state(g)
    local gui = g.game_gui
    if not gui then return end
    if gui.power_1 then
        core.powers[1].unlocked = (gui.power_1.mode ~= "locked")
        local p1_ready = not gui.power_1:is_disabled()
        core.powers[1].ready_ts = p1_ready and 0 or (g.store.tick_ts + 5)
    end
    if gui.power_2 then
        core.powers[2].unlocked = (gui.power_2.mode ~= "locked")
        local p2_ready = not gui.power_2:is_disabled()
        core.powers[2].ready_ts = p2_ready and 0 or (g.store.tick_ts + 5)
    end
    if gui.next_wave_button then
        core.next_wave_ready = not gui.next_wave_button:is_disabled()
    end
end

love.load = function(arg)
    orig_load(arg)
    io.stdout:write("KR_VISUAL_READY\n")
    io.stdout:flush()
end

love.update = function(dt)
    for _ = 1, speed_mult do
        orig_update(dt)
    end

    local dir = main and main.handler
    if dir and dir.active_item and dir.active_item.store and dir.active_item.simulation then
        local g = dir.active_item
        if g.store ~= hooked_store and g.store.tick and g.store.tick >= 2 then
            attach_core_to_live_game(g)
        end
        if hooked_store == g.store and not g.store.paused and not g.store.game_outcome then
            core._auto_reflex_clicks()
            if (g.store.tick - last_decision_tick) >= frame_skip then
                last_decision_tick = g.store.tick
                sync_live_gui_state(g)
                local include_static = (g.store.tick <= frame_skip + 5)
                local obs = core.get_observation(include_static)
                io.stdout:write(RESP_PREFIX .. core.encode_obs_flat(obs) .. "\n")
                io.stdout:flush()

                local line = io.stdin:read("*l")
                if line then
                    local op, slot, wp = string.match(line, "^A%s+(%d+)%s+(%d+)%s+(%d+)")
                    op, slot, wp = tonumber(op) or 0, tonumber(slot) or 0, tonumber(wp) or 0
                    if op == core.OP_CAST_RAIN and g.game_gui and g.game_gui.power_1 then
                        local w = core.waypoints[wp + 1]
                        if w and not g.game_gui.power_1:is_disabled() then
                            g.game_gui.power_1:fire(w.x, w.y)
                        end
                    elseif op == core.OP_CAST_REINFORCE and g.game_gui and g.game_gui.power_2 then
                        local w = core.waypoints[wp + 1]
                        if w and not g.game_gui.power_2:is_disabled() then
                            g.game_gui.power_2:fire(w.x, w.y)
                        end
                    else
                        core.execute_action(op, slot, wp)
                    end
                end
            end
        end
    end
end
