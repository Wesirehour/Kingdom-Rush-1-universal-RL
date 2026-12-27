-- Pure headless Kingdom Rush 1 simulation core + map-agnostic RL observation/action engine
local M = {}

M.MAX_SLOTS = 20
M.MAX_WAYPOINTS = 40
M.NUM_OPS = 16

-- Operation enum (0-indexed in Python, 1-indexed internally where noted)
M.OP_NOOP            = 0
M.OP_CALL_WAVE       = 1
M.OP_BUILD_ARCHER    = 2
M.OP_BUILD_BARRACK   = 3
M.OP_BUILD_MAGE      = 4
M.OP_BUILD_ENGINEER  = 5
M.OP_UPGRADE_A       = 6
M.OP_UPGRADE_B       = 7
M.OP_UPGRADE_POWER_1 = 8
M.OP_UPGRADE_POWER_2 = 9
M.OP_UPGRADE_POWER_3 = 10
M.OP_SELL            = 11
M.OP_SET_RALLY       = 12
M.OP_CAST_RAIN       = 13
M.OP_CAST_REINFORCE  = 14
M.OP_MOVE_HERO       = 15

local TOWER_FAMILY_IDX = {
    holder = 1,
    archer = 2,
    barrack = 3,
    mage = 4,
    engineer = 5,
    ranger = 6,
    musketeer = 7,
    paladin = 8,
    barbarian = 9,
    arcane_wizard = 10,
    sorcerer = 11,
    bfg = 12,
    tesla = 13,
    -- Special towers map to 14
    sunray = 14,
    elf = 14,
    holder_elf = 14,
    sasquash = 14,
    holder_sasquash = 14,
}

local function install_stubs()
    love.graphics = setmetatable({
        getDimensions = function() return 1024, 768 end,
        getWidth = function() return 1024 end,
        getHeight = function() return 768 end,
        newQuad = function(x, y, w, h, sw, sh) return { x = x, y = y, w = w, h = h } end,
        isActive = function() return false end,
        isCreated = function() return false end,
    }, {
        __index = function() return function() return 0, 0 end end
    })
    love.window = setmetatable({
        getPixelScale = function() return 1 end,
        isCreated = function() return false end,
        isOpen = function() return false end,
    }, {
        __index = function() return function() return 1024, 768 end end
    })
    love.audio = setmetatable({}, {
        __index = function() return function() end end
    })
    package.loaded["love.graphics"] = love.graphics
    package.loaded["love.window"] = love.window
    package.loaded["love.audio"] = love.audio
end

function M.bootstrap_engine()
    if M._bootstrapped then return end
    install_stubs()

    require("main_globals")
    KR_OS = "Windows"

    local additional_paths = {
        "?.lua",
        string.format("%s-%s/?.lua", KR_GAME, KR_TARGET),
        string.format("%s/?.lua", KR_GAME),
        string.format("all-%s/?.lua", KR_TARGET),
        "all/?.lua",
        "lib/?.lua",
        "lib/?/init.lua",
        string.format("_assets/%s-%s/?.lua", KR_GAME, KR_TARGET),
        string.format("_assets/all-%s/?.lua", KR_TARGET),
    }
    package.path = package.path .. ";" .. table.concat(additional_paths, ";")
    love.filesystem.setRequirePath("?.lua;?/init.lua;" .. table.concat(additional_paths, ";"))

    KR_PATH_ROOT = ""
    KR_PATH_ALL = "all"
    KR_PATH_ALL_TARGET = "all-" .. KR_TARGET
    KR_PATH_GAME = KR_GAME
    KR_PATH_GAME_TARGET = KR_GAME .. "-" .. KR_TARGET
    KR_PATH_ASSETS_ROOT = "_assets/"
    KR_PATH_ASSETS_ALL_TARGET = "_assets/all-" .. KR_TARGET
    KR_PATH_ASSETS_GAME_TARGET = "_assets/" .. KR_GAME .. "-" .. KR_TARGET

    log = require("klua.log")
    require("klua.table")
    require("klua.dump")
    require("version")
    require("constants")
    DEBUG = nil
    log.level = log.ERROR_LEVEL
    TICK_LENGTH = 1 / FPS

    local noop = function() end
    package.loaded["sound_db"] = setmetatable({
        queue = noop, stop = noop, stop_all = noop, stop_group = noop,
        pause = noop, resume = noop, load_group = noop, unload_group = noop,
        init = noop, update = noop, set_main_gain_fx = noop, set_main_gain_music = noop,
    }, { __index = function() return noop end })

    local dummy_img = { size = { 32, 32 }, trim = { 0, 0, 32, 32 }, ref_scale = 1, a_size = { 32, 32 } }
    package.loaded["klove.image_db"] = setmetatable({
        db_images = {}, db_atlas = {},
        s = function() return dummy_img end,
        i = function() return nil end,
        load_atlas = noop, unload_atlas = noop,
    }, { __index = function() return noop end })

    package.loaded["klove.font_db"] = setmetatable({
        init = noop, load = noop, f = function() return nil end, set_font_subst = noop,
    }, { __index = function() return noop end })

    package.loaded["achievements"] = setmetatable({
        init = noop, update = noop, flag_check = noop, inc_check = noop, got = noop,
    }, { __index = function() return noop end })

    love.errhand = function(msg)
        io.stderr:write("HEADLESS ERROR: " .. tostring(msg) .. "\n" .. debug.traceback("", 2) .. "\n")
        io.stderr:flush()
        os.exit(1)
    end

    local i18n = require("i18n")
    i18n.load_locale("en")
    _ = _ or function(s) return s end

    M.signal = require("hump.signal")
    M.V = require("hump.vector-light")
    M.U = require("utils")
    M.E = require("entity_db")
    M.P = require("path_db")
    M.W = require("wave_db")
    M.GR = require("grid_db")
    M.GS = require("game_settings")
    M.UP = require("upgrades")
    M.LU = require("level_utils")
    M.simulation = require("klove.simulation")
    M.systems = require("systems")
    M.storage = require("storage")
    M.tower_menus = require("data.tower_menus_data")
    M.slot_template = require("data.slot_template")
    M.json = require("json")
    M.bit = require("bit")

    M.active_slot = table.deepclone(M.slot_template)
    M.storage.load_slot = function() return M.active_slot end
    M.storage.save_slot = noop
    M.storage.load_global = function() return {} end
    M.storage.save_global = noop
    M.storage.load_settings = function() return {} end

    M.headless_systems = {
        "level",
        "wave_spawn",
        "mod_lifecycle",
        "main_script",
        "timed",
        "tween",
        "health",
        "count_groups",
        "hero_xp_tracking",
        "pops",
        "goal_line",
        "tower_upgrade",
        "game_upgrades",
        "render",
    }

    game = {
        simulation = M.simulation,
        ref_w = REF_W,
        ref_h = REF_H,
    }
    simulation = M.simulation

    M._bootstrapped = true
end

local function is_tower_locked(store, action_arg)
    local locked = store.level and store.level.locked_towers
    if not locked then return false end
    for i = 1, #locked do
        if locked[i] == action_arg then return true end
    end
    local tpl = M.E:get_template(action_arg)
    if tpl and tpl.build_name then
        for i = 1, #locked do
            if locked[i] == tpl.build_name then return true end
        end
    end
    return false
end

local function get_upgrade_price(action_arg)
    local tpl = M.E:get_template(action_arg)
    if not tpl then return 99999 end
    if tpl.build_name then
        local bt = M.E:get_template(tpl.build_name)
        return (bt and bt.tower and bt.tower.price) or 99999
    end
    return (tpl.tower and tpl.tower.price) or 99999
end

local function can_power_1_at(store, wx, wy)
    local GR = M.GR
    local P = M.P
    local level = store.level
    if GR:cell_is(wx, wy, TERRAIN_CLIFF) or GR:cell_is(wx, wy, TERRAIN_FAERIE) then
        return false
    end
    if P:valid_node_nearby(wx, wy, 1.4285714285714286, NF_POWER_1) then
        return true
    end
    if level and level.fn_can_power and level:fn_can_power(store, GUI_MODE_POWER_1, { x = wx, y = wy }) then
        return true
    end
    if GR:cell_is(wx, wy, TERRAIN_WATER) then
        return true
    end
    return false
end

local function can_power_2_at(wx, wy)
    local GR = M.GR
    local P = M.P
    return P:valid_node_nearby(wx, wy, nil, NF_RALLY)
        and GR:cell_is_only(wx, wy, M.bit.bor(TERRAIN_LAND, TERRAIN_ICE))
end

local function ellipse_dist(x1, y1, x2, y2)
    local dx = x1 - x2
    local dy = (y1 - y2) / ASPECT
    return math.sqrt(dx * dx + dy * dy)
end

-- Sample up to MAX_WAYPOINTS representative spatial nodes covering all active paths
function M._build_waypoints_and_slots()
    local store = M.store
    local P = M.P

    -- 1. Build stable tower slot registry
    local slot_list = {}
    for _, e in pairs(store.entities) do
        if e.tower or e.tower_holder then
            table.insert(slot_list, {
                holder_id = e.tower and e.tower.holder_id or nil,
                x = e.pos.x,
                y = e.pos.y,
                init_id = e.id,
            })
        end
    end
    table.sort(slot_list, function(a, b)
        local ha = tonumber(a.holder_id) or (10000 + a.init_id)
        local hb = tonumber(b.holder_id) or (10000 + b.init_id)
        if ha ~= hb then return ha < hb end
        return a.x < b.x
    end)
    if #slot_list > M.MAX_SLOTS then
        local trimmed = {}
        for i = 1, M.MAX_SLOTS do trimmed[i] = slot_list[i] end
        slot_list = trimmed
    end
    M.slots = slot_list

    -- 2. Sample waypoints across all paths proportionally
    local wps = {}
    local paths = P.paths or {}
    local valid_paths = {}
    local total_len = 0
    for pi = 1, #paths do
        local p = paths[pi]
        local sub = p and p[1]
        if sub and #sub >= 2 then
            -- Find visible start/end nodes on this path
            local s_ni = math.max(1, P:get_start_node(pi) or 1)
            local e_ni = math.min(#sub, P:get_end_node(pi) or #sub)
            if e_ni > s_ni then
                table.insert(valid_paths, { pi = pi, sub = sub, s_ni = s_ni, e_ni = e_ni, len = e_ni - s_ni + 1 })
                total_len = total_len + (e_ni - s_ni + 1)
            end
        end
    end

    -- Check for special Rain-of-Fire targets (e.g., Sasquatch ice cave on Icewind Pass)
    local extra_wps = {}
    for _, e in pairs(store.entities) do
        if e.template_name == "tower_sasquash_holder" then
            table.insert(extra_wps, { x = e.pos.x, y = e.pos.y, pi = 0, ni = 0, dist_to_exit = 0.5 })
        end
    end

    local budget = M.MAX_WAYPOINTS - #extra_wps
    if total_len > 0 and #valid_paths > 0 then
        for _, vp in ipairs(valid_paths) do
            local k = math.max(2, math.floor(budget * vp.len / total_len + 0.5))
            for j = 1, k do
                if #wps >= budget then break end
                local frac = (k == 1) and 0.5 or ((j - 1) / (k - 1))
                local ni = math.floor(vp.s_ni + frac * (vp.e_ni - vp.s_ni) + 0.5)
                local pt = vp.sub[ni]
                if pt then
                    -- Deduplicate waypoints that are extremely close (<22 px) unless near exit
                    local dup = false
                    for _, existing in ipairs(wps) do
                        local dx = existing.x - pt.x
                        local dy = existing.y - pt.y
                        if dx * dx + dy * dy < 484 and math.abs(existing.dist_to_exit - (1 - frac)) < 0.15 then
                            dup = true
                            break
                        end
                    end
                    if not dup then
                        table.insert(wps, {
                            x = pt.x,
                            y = pt.y,
                            pi = vp.pi,
                            ni = ni,
                            dist_to_exit = 1.0 - frac, -- 1.0 at entrance, 0.0 at exit
                        })
                    end
                end
            end
        end
    end

    for _, ew in ipairs(extra_wps) do
        if #wps < M.MAX_WAYPOINTS then
            table.insert(wps, ew)
        end
    end

    -- Precompute terrain validity flags per waypoint
    for i = 1, #wps do
        local w = wps[i]
        w.can_p1 = can_power_1_at(store, w.x, w.y) and 1 or 0
        w.can_p2 = can_power_2_at(w.x, w.y) and 1 or 0
        w.can_hero = (M.GR:cell_is_only(w.x, w.y, M.bit.bor(TERRAIN_LAND, TERRAIN_ICE))
            and M.P:valid_node_nearby(w.x, w.y, nil, NF_RALLY)) and 1 or 0
    end
    M.waypoints = wps

    -- 3. Precompute static slot <-> waypoint geometry [N_slots][N_wps] -> {d_ellip_norm, in_barrack, in_med, in_long}
    local geom = {}
    for si = 1, #M.slots do
        local s = M.slots[si]
        local row = {}
        for wi = 1, #M.waypoints do
            local w = M.waypoints[wi]
            local d = ellipse_dist(w.x, w.y, s.x, s.y + 12)
            row[wi] = {
                math.min(d / 350.0, 2.0),
                d <= 165 and 1 or 0,
                d <= 260 and 1 or 0,
                d <= 380 and 1 or 0,
            }
        end
        geom[si] = row
    end
    M.static_geom = geom
    M._rally_cache = {}
end

-- Map current live tower entities to our stable M.slots indices
function M._resolve_slot_entities()
    local store = M.store
    local resolved = {}
    local by_holder = {}
    local unkeyed = {}

    for _, e in pairs(store.entities) do
        if e.tower or e.tower_holder then
            local hid = e.tower and e.tower.holder_id
            if hid then
                by_holder[hid] = e
            else
                table.insert(unkeyed, e)
            end
        end
    end

    for si = 1, #M.slots do
        local s = M.slots[si]
        local ent = nil
        if s.holder_id and by_holder[s.holder_id] then
            ent = by_holder[s.holder_id]
        else
            local best_d2 = 900 -- within 30px
            for _, e in ipairs(unkeyed) do
                local dx = e.pos.x - s.x
                local dy = e.pos.y - s.y
                local d2 = dx * dx + dy * dy
                if d2 < best_d2 then
                    best_d2 = d2
                    ent = e
                end
            end
            if not ent then
                -- Fallback search across all holder entities by pos
                for _, e in pairs(by_holder) do
                    local dx = e.pos.x - s.x
                    local dy = e.pos.y - s.y
                    if dx * dx + dy * dy < 400 then
                        ent = e
                        break
                    end
                end
            end
        end
        resolved[si] = ent
    end
    return resolved
end

-- Inspect menu items for a tower entity and map them to our standardized op_types
function M._get_slot_actions(e)
    local store = M.store
    local actions = {}
    if not e or not e.tower then return actions end
    if e.tower.blocked then return actions end
    if string.find(e.template_name, "^tower_build_") then return actions end -- under construction

    local ttype = e.tower.type
    local tlvl = e.tower.level or 1
    local menu_levels = M.tower_menus[ttype]
    local menu = menu_levels and menu_levels[tlvl]
    if not menu then return actions end

    local gold = store.player_gold or 0
    local upgrades = {}
    local powers = {}

    for _, item in ipairs(menu) do
        if item.action == "tw_upgrade" or item.action == "tw_unblock" then
            table.insert(upgrades, item)
        elseif item.action == "upgrade_power" then
            table.insert(powers, item)
        elseif item.action == "tw_sell" then
            if e.tower.can_be_sold then
                actions[M.OP_SELL] = { action = "tw_sell", item = item }
            end
        elseif item.action == "tw_buy_soldier" then
            local tpl = M.E:get_template(item.action_arg)
            local price = (tpl and tpl.unit and tpl.unit.price) or 99999
            local cur = 0
            if e.barrack and e.barrack.soldiers then
                for _, s in pairs(e.barrack.soldiers) do
                    if s and s.health and not s.health.dead then cur = cur + 1 end
                end
            end
            local max_s = (e.barrack and e.barrack.max_soldiers) or 1
            if gold >= price and cur < max_s then
                actions[M.OP_UPGRADE_A] = { action = "tw_buy_soldier", arg = item.action_arg, price = price }
            end
        elseif item.action == "tw_rally" then
            if e.barrack and e.barrack.rally_range and e.barrack.rally_range > 0 then
                actions[M.OP_SET_RALLY] = { action = "tw_rally", range = e.barrack.rally_range }
            end
        elseif item.action == "tw_point" then
            if e.user_selection and e.user_selection.allowed then
                actions[M.OP_SET_RALLY] = { action = "tw_point" }
            end
        end
    end

    -- Handle holder builds vs tower upgrades
    if e.tower_holder and ttype == "holder" then
        for _, item in ipairs(upgrades) do
            if not is_tower_locked(store, item.action_arg) then
                local price = get_upgrade_price(item.action_arg)
                if gold >= price then
                    if item.action_arg == "tower_build_archer" then
                        actions[M.OP_BUILD_ARCHER] = { action = "tw_upgrade", arg = item.action_arg, price = price }
                    elseif item.action_arg == "tower_build_barrack" then
                        actions[M.OP_BUILD_BARRACK] = { action = "tw_upgrade", arg = item.action_arg, price = price }
                    elseif item.action_arg == "tower_build_mage" then
                        actions[M.OP_BUILD_MAGE] = { action = "tw_upgrade", arg = item.action_arg, price = price }
                    elseif item.action_arg == "tower_build_engineer" then
                        actions[M.OP_BUILD_ENGINEER] = { action = "tw_upgrade", arg = item.action_arg, price = price }
                    end
                end
            end
        end
    else
        table.sort(upgrades, function(a, b) return (a.place or 0) < (b.place or 0) end)
        for idx, item in ipairs(upgrades) do
            if not is_tower_locked(store, item.action_arg) then
                local price = get_upgrade_price(item.action_arg)
                if gold >= price then
                    local op = (idx == 1) and M.OP_UPGRADE_A or M.OP_UPGRADE_B
                    actions[op] = { action = item.action, arg = item.action_arg, price = price }
                end
            end
        end
    end

    -- Handle tier-4 / special powers
    table.sort(powers, function(a, b) return (a.place or 0) < (b.place or 0) end)
    local power_ops = { M.OP_UPGRADE_POWER_1, M.OP_UPGRADE_POWER_2, M.OP_UPGRADE_POWER_3 }
    for idx, item in ipairs(powers) do
        local op = power_ops[idx]
        if op and e.powers and e.powers[item.action_arg] then
            local p = e.powers[item.action_arg]
            if p.level < p.max_level then
                local price = (p.level == 0) and p.price_base or p.price_inc
                if gold >= price then
                    actions[op] = { action = "upgrade_power", arg = item.action_arg, price = price }
                end
            end
        end
    end

    return actions
end

-- Auto-reflex micro: click boss tower locks (mod_jt_tower / mod_veznan_tower),
-- J.T. death finisher (eb_jt when decal_jt_tap is active), and polymorphed sheep.
function M._auto_reflex_clicks()
    local store = M.store
    local has_jt_tap = false
    for _, e in pairs(store.entities) do
        if e.template_name == "decal_jt_tap" then
            has_jt_tap = true
            break
        end
    end
    for _, e in pairs(store.entities) do
        if e.ui and e.ui.can_click and not e.tower and not e.tower_holder and not e.hero then
            if e.required_clicks or e.clicks_to_destroy or e.modifier then
                e.ui.clicked = true
            elseif has_jt_tap and e.template_name == "eb_jt" then
                e.ui.clicked = true
            end
        end
    end
end

function M.reset(opts)
    opts = opts or {}
    M.bootstrap_engine()

    local level_idx = opts.level_idx or 1
    local level_mode = opts.level_mode or GAME_MODE_CAMPAIGN
    local level_difficulty = opts.level_difficulty or DIFFICULTY_HARD
    local selected_hero = opts.hero
    local upgrade_level = opts.upgrade_level or 5
    local seed = opts.seed
    M.auto_reflex = (opts.auto_reflex ~= false)

    -- Respect KR1 rule: Heroic challenges on levels 1-9 disable heroes
    if level_mode == GAME_MODE_HEROIC and level_idx <= 9 then
        selected_hero = nil
    end

    if seed then
        math.randomseed(seed)
        if love.math then love.math.setRandomSeed(seed) end
    end

    M.active_slot = table.deepclone(M.slot_template)
    for k, _ in pairs(M.active_slot.upgrades) do
        M.active_slot.upgrades[k] = upgrade_level
    end
    M.active_slot.heroes.selected = selected_hero

    M.signal.clearPattern(".*")

    local store = {}
    store.level_idx = level_idx
    store.level_name = string.format("level%02d", level_idx)
    store.level_mode = level_mode
    store.level_difficulty = level_difficulty
    store.level = M.LU.load_level(store, store.level_name)
    store.ephemeral = {}
    store.seen = {}
    store.visible_coords = {
        top = REF_H + (store.level.pan_extension and store.level.pan_extension.top or 0),
        bottom = store.level.pan_extension and store.level.pan_extension.bottom or 0,
        left = -REF_OX,
        right = REF_W + REF_OX,
    }

    M.store = store
    game.store = store

    M.powers = {
        [1] = { unlocked = false, ready_ts = 0, cooldown = 80, blocked_until = 0 },
        [2] = { unlocked = false, ready_ts = 0, cooldown = 10, blocked_until = 0 },
    }
    M.hero_move_ready_ts = 0
    M.rally_ready_ts = {}
    M.rally_global_ready_ts = 0
    M.next_wave_ready = false
    M.early_wave_calls = 0
    M.enemies_killed_step = 0
    M.early_gold_step = 0

    M.signal.register("unlock-user-power", function(power_idx)
        if M.powers[power_idx] then
            M.powers[power_idx].unlocked = true
        end
    end)

    -- Level 1 Campaign unlocks Reinforcements on wave 3 and Fireball on wave 7 via wave-notification
    M.signal.register("wave-notification", function(_, id)
        if id == "POWER_FIREBALL" then
            M.powers[1].unlocked = true
        elseif id == "POWER_REINFORCEMENT" then
            M.powers[2].unlocked = true
        end
    end)

    M.signal.register("next-wave-ready", function()
        M.next_wave_ready = true
    end)

    M.signal.register("next-wave-sent", function()
        M.next_wave_ready = false
        if M.store.wave_group_number == 1 then
            local locks = M.store.level.locked_powers
            if not locks or not locks[1] then M.powers[1].unlocked = true end
            if not locks or not locks[2] then M.powers[2].unlocked = true end
        end
    end)

    M.signal.register("early-wave-called", function(group, reward, remaining_time)
        M.early_wave_calls = M.early_wave_calls + 1
        M.early_gold_step = M.early_gold_step + (reward or 0)
        if remaining_time and remaining_time > 1 then
            for i = 1, 2 do
                if M.powers[i].ready_ts > M.store.tick_ts then
                    M.powers[i].ready_ts = math.max(M.store.tick_ts, M.powers[i].ready_ts - remaining_time)
                end
            end
        end
    end)

    M.signal.register("block-random-power", function(duration)
        local idx = math.random(1, 2)
        M.powers[idx].blocked_until = math.max(M.powers[idx].blocked_until, M.store.tick_ts + (duration or 0))
    end)

    M.signal.register("entity-killed", function(entity)
        if entity and entity.enemy then
            M.enemies_killed_step = M.enemies_killed_step + 1
        end
    end)

    M.simulation:init(store, M.systems, M.headless_systems, TICK_LENGTH)

    local p1_tpl = M.E:get_template("user_power_1")
    local p2_tpl = M.E:get_template("re_current_1")
    M.powers[1].cooldown = p1_tpl and p1_tpl.cooldown or 80
    M.powers[2].cooldown = p2_tpl and p2_tpl.cooldown or 10

    M.max_lives = store.lives or 20
    M.signal.emit("game-start", store)

    -- Flush initial entity spawns (holders, special towers, hero)
    for _ = 1, 2 do
        M.simulation:do_tick()
    end

    M._build_waypoints_and_slots()
    M._precompute_wave_previews()
    return M.get_observation(true)
end

-- Precompute upcoming wave enemy composition summaries (global + per-path O(1) lookup per step)
function M._precompute_wave_previews()
    local previews = {}
    local path_previews = {}
    local groups = (M.W and M.W.db and M.W.db.groups) or {}
    for gi = 1, #groups do
        local g = groups[gi]
        local cnt = 0
        local hp_sum = 0
        local armor_hp = 0
        local marmor_hp = 0
        local fly_hp = 0
        local fast_hp = 0
        local has_boss = 0
        local by_pi = {}
        if g and g.waves then
            for _, w in ipairs(g.waves) do
                local pi = (w and w.path_index) or 1
                local pp = by_pi[pi]
                if not pp then
                    pp = { hp = 0, arm = 0, marm = 0, fly_fast = 0 }
                    by_pi[pi] = pp
                end
                if w and w.spawns then
                    for _, s in ipairs(w.spawns) do
                        local n = tonumber(s.max) or 0
                        if n > 0 then
                            local cname = s.creep
                            local tpl = cname and M.E:get_template(cname)
                            if tpl and tpl.health then
                                local hp = math.max(1, tpl.health.hp_max or 100)
                                local thp = hp * n
                                local arm = tpl.health.armor or 0
                                local marm = tpl.health.magic_armor or 0
                                local is_fly = (tpl.vis and M.bit.band(tpl.vis.flags or 0, F_FLYING) ~= 0)
                                local is_boss = (tpl.vis and M.bit.band(tpl.vis.flags or 0, M.bit.bor(F_BOSS, F_MINIBOSS)) ~= 0)
                                local spd = (tpl.motion and tpl.motion.max_speed) or 30
                                local is_fast = (spd >= 45)

                                cnt = cnt + n
                                hp_sum = hp_sum + thp
                                armor_hp = armor_hp + thp * arm
                                marmor_hp = marmor_hp + thp * marm
                                if is_fly then fly_hp = fly_hp + thp end
                                if is_boss then has_boss = 1 end
                                if is_fast then fast_hp = fast_hp + thp end

                                pp.hp = pp.hp + thp
                                pp.arm = pp.arm + thp * arm
                                pp.marm = pp.marm + thp * marm
                                if is_fly or is_fast then
                                    pp.fly_fast = pp.fly_fast + thp
                                end
                            end
                        end
                    end
                end
            end
        end
        local denom = math.max(hp_sum, 1.0)
        previews[gi] = {
            math.min(cnt / 40.0, 2.0),
            math.log(1 + hp_sum) / 12.0,
            armor_hp / denom,
            marmor_hp / denom,
            fly_hp / denom,
            has_boss,
            fast_hp / denom,
            cnt > 0 and (math.log(1 + hp_sum / cnt) / 9.0) or 0,
        }
        local p_map = {}
        for pi, pp in pairs(by_pi) do
            local pd = math.max(pp.hp, 1.0)
            p_map[pi] = {
                math.log(1 + pp.hp) / 12.0,
                pp.arm / pd,
                pp.marm / pd,
                pp.fly_fast / pd,
            }
        end
        path_previews[gi] = p_map
    end
    M.wave_previews = previews
    M.wave_path_previews = path_previews
end

-- Execute a factorized action: op (0..15), slot_idx (0-based), wp_idx (0-based)
function M.execute_action(op, slot_idx, wp_idx)
    local store = M.store
    local ok = false
    local si = (slot_idx or 0) + 1
    local wi = (wp_idx or 0) + 1

    if op == M.OP_NOOP then
        return true
    elseif op == M.OP_CALL_WAVE then
        if M.next_wave_ready then
            store.send_next_wave = true
            return true
        end
        return false
    elseif op == M.OP_CAST_RAIN then
        local p = M.powers[1]
        local w = M.waypoints[wi]
        if w and p.unlocked and store.tick_ts >= p.ready_ts and store.tick_ts >= p.blocked_until and w.can_p1 == 1 then
            local e = M.E:create_entity("user_power_1")
            e.pos.x = w.x
            e.pos.y = w.y
            M.simulation:insert_entity(e)
            p.ready_ts = store.tick_ts + p.cooldown
            M.signal.emit("power-used", 1)
            return true
        end
        return false
    elseif op == M.OP_CAST_REINFORCE then
        local p = M.powers[2]
        local w = M.waypoints[wi]
        if w and p.unlocked and store.tick_ts >= p.ready_ts and store.tick_ts >= p.blocked_until and w.can_p2 == 1 then
            for _, off in ipairs({ { 10, -10 }, { -10, 10 } }) do
                local i = math.random(1, 3)
                local e = M.E:create_entity("re_current_" .. i)
                e.pos.x = w.x + off[1]
                e.pos.y = w.y + off[2]
                e.nav_rally.center = { x = w.x, y = w.y }
                e.nav_rally.pos = { x = e.pos.x, y = e.pos.y }
                M.simulation:insert_entity(e)
            end
            p.ready_ts = store.tick_ts + p.cooldown
            M.signal.emit("power-used", 2)
            return true
        end
        return false
    elseif op == M.OP_MOVE_HERO then
        local hero = store.main_hero
        local w = M.waypoints[wi]
        if hero and hero.health and not hero.health.dead and w and w.can_hero == 1 then
            local wp_list = nil
            if not hero.nav_grid.ignore_waypoints then
                wp_list = M.GR:find_waypoints(hero.pos, hero.nav_rally.pos, { x = w.x, y = w.y }, hero.nav_grid.valid_terrains)
                if not wp_list then return false end
                hero.nav_grid.waypoints = wp_list
            end
            hero.nav_rally.new = true
            hero.nav_rally.pos = { x = w.x, y = w.y }
            hero.nav_rally.center = { x = w.x, y = w.y }
            M.hero_move_ready_ts = store.tick_ts + 3.0
            return true
        end
        return false
    else
        -- Slot-targeted actions
        local resolved = M._resolve_slot_entities()
        local e = resolved[si]
        if not e then return false end
        local acts = M._get_slot_actions(e)
        local act = acts[op]
        if not act then return false end

        if act.action == "tw_upgrade" or act.action == "tw_unblock" then
            e.tower.upgrade_to = act.arg
            M.signal.emit("tower-built")
            return true
        elseif act.action == "tw_sell" then
            e.tower.sell = true
            return true
        elseif act.action == "upgrade_power" then
            local p = e.powers[act.arg]
            if p and p.level < p.max_level then
                p.level = p.level + 1
                p.changed = true
                local spent = (p.level == 1) and p.price_base or p.price_inc
                store.player_gold = store.player_gold - spent
                e.tower.spent = e.tower.spent + spent
                M.signal.emit("tower-power-upgraded", e, p)
                return true
            end
        elseif act.action == "tw_buy_soldier" then
            e.barrack.unit_bought = act.arg
            return true
        elseif act.action == "tw_rally" then
            local w = M.waypoints[wi]
            if w and e.barrack then
                local rc = { x = e.pos.x + e.tower.range_offset.x, y = e.pos.y + e.tower.range_offset.y }
                if M.U.is_inside_ellipse({ x = w.x, y = w.y }, rc, e.barrack.rally_range)
                   and (e.barrack.rally_anywhere or (M.P:valid_node_nearby(w.x, w.y, nil, NF_RALLY)
                   and M.GR:cell_is_only(w.x, w.y, e.barrack.rally_terrains))) then
                    e.barrack.rally_pos = { x = w.x, y = w.y }
                    e.barrack.rally_new = true
                    M.rally_ready_ts[si] = store.tick_ts + 4.0
                    M.rally_global_ready_ts = store.tick_ts + 3.0
                    return true
                end
            end
        elseif act.action == "tw_point" then
            local w = M.waypoints[wi]
            if w and e.user_selection and e.user_selection.allowed then
                e.user_selection.in_progress = false
                e.user_selection.new_pos = { x = w.x, y = w.y }
                return true
            end
        end
    end
    return ok
end

function M.step(op, slot_idx, wp_idx, frame_skip)
    local store = M.store
    frame_skip = frame_skip or 15 -- 0.5s per decision step

    local lives_before = store.lives or 0
    local wave_before = store.wave_group_number or 0
    local gold_before = store.player_gold or 0
    M.enemies_killed_step = 0
    M.early_gold_step = 0

    local action_ok = M.execute_action(op, slot_idx, wp_idx)

    for _ = 1, frame_skip do
        if store.game_outcome then break end
        if M.auto_reflex then
            M._auto_reflex_clicks()
        end
        M.simulation:do_tick()
    end

    local obs = M.get_observation(false)
    obs.action_ok = action_ok
    obs.delta_lives = (store.lives or 0) - lives_before
    obs.delta_wave = (store.wave_group_number or 0) - wave_before
    obs.delta_gold = (store.player_gold or 0) - gold_before
    obs.enemies_killed = M.enemies_killed_step
    obs.early_gold = M.early_gold_step
    return obs
end

function M.get_observation(include_static)
    local store = M.store
    local n_slots = #M.slots
    local n_wps = #M.waypoints
    local resolved = M._resolve_slot_entities()

    -- 1. Global features (24 floats)
    local hero = store.main_hero
    local has_hero = hero ~= nil and 1 or 0
    local hero_alive = (hero and hero.health and not hero.health.dead) and 1 or 0
    local hero_hp_frac = 0
    local hero_x, hero_y = 0.5, 0.5
    if hero and hero.health and hero.health.hp_max and hero.health.hp_max > 0 then
        hero_hp_frac = math.max(0, (hero.health.hp or 0) / hero.health.hp_max)
        hero_x = hero.pos.x / REF_W
        hero_y = hero.pos.y / REF_H
    end

    local p1, p2 = M.powers[1], M.powers[2]
    local p1_ready = (p1.unlocked and store.tick_ts >= p1.ready_ts and store.tick_ts >= p1.blocked_until) and 1 or 0
    local p2_ready = (p2.unlocked and store.tick_ts >= p2.ready_ts and store.tick_ts >= p2.blocked_until) and 1 or 0
    local p1_cd_frac = p1.unlocked and math.max(0, (p1.ready_ts - store.tick_ts) / math.max(1, p1.cooldown)) or 1
    local p2_cd_frac = p2.unlocked and math.max(0, (p2.ready_ts - store.tick_ts) / math.max(1, p2.cooldown)) or 1

    local gold = store.player_gold or 0
    local lives = store.lives or 0
    local wave_num = store.wave_group_number or 0
    local wave_tot = math.max(1, store.wave_group_total or 1)
    local next_idx = wave_num + 1
    local np = (not store.waves_finished and M.wave_previews and M.wave_previews[next_idx])
        or { 0, 0, 0, 0, 0, 0, 0, 0 }
    local npp_map = (not store.waves_finished and M.wave_path_previews and M.wave_path_previews[next_idx]) or nil

    -- Count current 4-family tower composition normalized by total map slots
    local c_arch, c_barr, c_mage, c_eng = 0, 0, 0, 0
    for si = 1, n_slots do
        local e = resolved[si]
        local ttype = (e and e.tower and e.tower.type) or "holder"
        local fam = TOWER_FAMILY_IDX[ttype] or 14
        if fam == 2 or fam == 6 or fam == 7 then
            c_arch = c_arch + 1
        elseif fam == 3 or fam == 8 or fam == 9 then
            c_barr = c_barr + 1
        elseif fam == 4 or fam == 10 or fam == 11 then
            c_mage = c_mage + 1
        elseif fam == 5 or fam == 12 or fam == 13 then
            c_eng = c_eng + 1
        end
    end
    local slot_denom = math.max(1, n_slots)

    local global_feat = {
        gold / 500.0,
        math.log(1 + math.max(0, gold)) / 7.0,
        lives / 20.0,
        lives / math.max(1, M.max_lives),
        M.max_lives == 1 and 1 or 0,
        wave_num / wave_tot,
        store.waves_finished and 1 or 0,
        M.next_wave_ready and 1 or 0,
        math.min(store.tick_ts / 600.0, 2.0),
        store.level_mode == GAME_MODE_CAMPAIGN and 1 or 0,
        store.level_mode == GAME_MODE_HEROIC and 1 or 0,
        store.level_mode == GAME_MODE_IRON and 1 or 0,
        (store.level_difficulty or 3) / 3.0,
        p1.unlocked and 1 or 0,
        p1_ready,
        math.min(p1_cd_frac, 1.0),
        p2.unlocked and 1 or 0,
        p2_ready,
        math.min(p2_cd_frac, 1.0),
        has_hero,
        hero_alive,
        hero_hp_frac,
        hero_x,
        hero_y,
        -- Upcoming wave preview (8 dims: count, total_hp, armor, magic_armor, flying, boss, fast, avg_hp)
        np[1],
        np[2],
        np[3],
        np[4],
        np[5],
        np[6],
        np[7],
        np[8],
        -- Current 4-family tower composition fractions (4 dims: archer, barrack, mage, engineer)
        c_arch / slot_denom,
        c_barr / slot_denom,
        c_mage / slot_denom,
        c_eng / slot_denom,
    }

    -- 2. Slot features (n_slots x 28) + Slot-level legal action masks
    local slot_feat = {}
    local op_mask = {}
    for op = 1, M.NUM_OPS do op_mask[op] = 0 end
    op_mask[M.OP_NOOP + 1] = 1
    if M.next_wave_ready then op_mask[M.OP_CALL_WAVE + 1] = 1 end

    -- slot_mask[op+1][si] = 0/1 for slot ops (op 2..12)
    local slot_mask = {}
    for op = 1, M.NUM_OPS do
        local row = {}
        for si = 1, n_slots do row[si] = 0 end
        slot_mask[op] = row
    end

    -- rally_wp_mask[si][wi] = 0/1
    local rally_wp_mask = {}

    for si = 1, n_slots do
        local s = M.slots[si]
        local e = resolved[si]
        local f = {
            s.x / REF_W,
            s.y / REF_H,
            1, -- valid slot
        }
        -- 14 tower family one-hot (indices 4..17)
        for k = 1, 14 do f[3 + k] = 0 end
        local ttype = (e and e.tower and e.tower.type) or "holder"
        local fam = TOWER_FAMILY_IDX[ttype] or 14
        f[3 + fam] = 1

        local tlvl = (e and e.tower and e.tower.level) or 0
        local is_building = (e and string.find(e.template_name, "^tower_build_")) and 1 or 0
        local is_blocked = (e and e.tower and e.tower.blocked) and 1 or 0
        local spent = (e and e.tower and e.tower.spent) or 0
        local range = 0
        if e and e.attacks and e.attacks.range then
            range = e.attacks.range
        elseif e and e.barrack and e.barrack.rally_range then
            range = e.barrack.rally_range
        end

        -- Power levels (up to 3)
        local plvls = { 0, 0, 0 }
        if e and e.powers then
            local idx = 1
            for _, pv in pairs(e.powers) do
                if idx <= 3 then
                    plvls[idx] = (pv.level or 0) / math.max(1, pv.max_level or 3)
                    idx = idx + 1
                end
            end
        end

        local rdx, rdy, alive_sol = 0, 0, 0
        if e and e.barrack then
            if e.barrack.rally_pos then
                rdx = (e.barrack.rally_pos.x - s.x) / 200.0
                rdy = (e.barrack.rally_pos.y - s.y) / 200.0
            end
            if e.barrack.soldiers then
                for _, sol in pairs(e.barrack.soldiers) do
                    if sol and sol.health and not sol.health.dead then
                        alive_sol = alive_sol + 1
                    end
                end
            end
        end

        f[18] = tlvl / 4.0
        f[19] = is_building
        f[20] = is_blocked
        f[21] = math.min(spent / 600.0, 2.0)
        f[22] = plvls[1]
        f[23] = plvls[2]
        f[24] = plvls[3]
        f[25] = range / 400.0
        f[26] = (e and e.tower and e.tower.can_be_sold and not e.tower_holder) and 1 or 0
        f[27] = rdx
        f[28] = rdy
        f[29] = alive_sol / 3.0
        slot_feat[si] = f

        -- Populate legal slot actions (cache rally_wp_mask per entity id!)
        local acts = M._get_slot_actions(e)
        local rmask = nil

        for op, act in pairs(acts) do
            if op == M.OP_SET_RALLY then
                local rally_ok = (act.action == "tw_point") or ((store.tick_ts or 0) >= (M.rally_global_ready_ts or 0) and (store.tick_ts or 0) >= (M.rally_ready_ts[si] or 0))
                if rally_ok then
                    local cache_key = (e and e.id or 0) * 10 + (act.action == "tw_point" and 2 or 1)
                    local cached = M._rally_cache[si]
                    if cached and cached.key == cache_key then
                        rmask = cached.mask
                        if cached.any then
                            slot_mask[op + 1][si] = 1
                            op_mask[op + 1] = 1
                        end
                    else
                        rmask = {}
                        local any_wp = false
                        if act.action == "tw_rally" and e.barrack then
                            local rc = { x = e.pos.x + e.tower.range_offset.x, y = e.pos.y + e.tower.range_offset.y }
                            local rrange = e.barrack.rally_range
                            for wi = 1, n_wps do
                                local w = M.waypoints[wi]
                                if M.U.is_inside_ellipse({ x = w.x, y = w.y }, rc, rrange)
                                   and (e.barrack.rally_anywhere or (w.can_p2 == 1)) then
                                    rmask[wi] = 1
                                    any_wp = true
                                else
                                    rmask[wi] = 0
                                end
                            end
                        elseif act.action == "tw_point" then
                            for wi = 1, n_wps do
                                rmask[wi] = 1
                                any_wp = true
                            end
                        else
                            for wi = 1, n_wps do rmask[wi] = 0 end
                        end
                        M._rally_cache[si] = { key = cache_key, mask = rmask, any = any_wp }
                        if any_wp then
                            slot_mask[op + 1][si] = 1
                            op_mask[op + 1] = 1
                        end
                    end
                end
            else
                slot_mask[op + 1][si] = 1
                op_mask[op + 1] = 1
            end
        end
        if not rmask then
            rmask = {}
            for wi = 1, n_wps do rmask[wi] = 0 end
        end
        rally_wp_mask[si] = rmask
    end

    -- 3. Waypoint dynamic features (n_wps x 16) + Waypoint action masks
    local wp_e_cnt = {}
    local wp_e_hp = {}
    local wp_e_armor_hp = {}
    local wp_e_marmor_hp = {}
    local wp_e_fly_hp = {}
    local wp_e_boss = {}
    local wp_e_speed = {}
    local wp_e_unblocked_hp = {}
    local wp_ally_hp = {}
    local wp_hero_here = {}

    for wi = 1, n_wps do
        wp_e_cnt[wi] = 0
        wp_e_hp[wi] = 0
        wp_e_armor_hp[wi] = 0
        wp_e_marmor_hp[wi] = 0
        wp_e_fly_hp[wi] = 0
        wp_e_boss[wi] = 0
        wp_e_speed[wi] = 0
        wp_e_unblocked_hp[wi] = 0
        wp_ally_hp[wi] = 0
        wp_hero_here[wi] = 0
    end

    local function nearest_wp(x, y, pi)
        local best_i = 1
        local best_d2 = 1e18
        for wi = 1, n_wps do
            local w = M.waypoints[wi]
            local dx = w.x - x
            local dy = w.y - y
            local d2 = dx * dx + dy * dy
            -- Slight preference for same path index
            if pi and w.pi == pi then d2 = d2 * 0.5 end
            if d2 < best_d2 then
                best_d2 = d2
                best_i = wi
            end
        end
        return best_i
    end

    local total_enemies = 0
    for _, e in pairs(store.entities) do
        if e.enemy and e.health and not e.health.dead and e.pos then
            total_enemies = total_enemies + 1
            local wi = nearest_wp(e.pos.x, e.pos.y, e.nav_path and e.nav_path.pi)
            local hp = math.max(0, e.health.hp or 0)
            wp_e_cnt[wi] = wp_e_cnt[wi] + 1
            wp_e_hp[wi] = wp_e_hp[wi] + hp
            wp_e_armor_hp[wi] = wp_e_armor_hp[wi] + hp * (e.health.armor or 0)
            wp_e_marmor_hp[wi] = wp_e_marmor_hp[wi] + hp * (e.health.magic_armor or 0)
            if e.vis and M.bit.band(e.vis.flags or 0, F_FLYING) ~= 0 then
                wp_e_fly_hp[wi] = wp_e_fly_hp[wi] + hp
            end
            if e.vis and M.bit.band(e.vis.flags or 0, M.bit.bor(F_BOSS, F_MINIBOSS)) ~= 0 then
                wp_e_boss[wi] = 1
            end
            wp_e_speed[wi] = wp_e_speed[wi] + (e.motion and e.motion.max_speed or 30)
            local blocked = e.enemy.blockers and next(e.enemy.blockers) ~= nil
            if not blocked then
                wp_e_unblocked_hp[wi] = wp_e_unblocked_hp[wi] + hp
            end
        elseif (e.soldier or e.hero) and e.health and not e.health.dead and e.pos then
            local wi = nearest_wp(e.pos.x, e.pos.y, nil)
            wp_ally_hp[wi] = wp_ally_hp[wi] + math.max(0, e.health.hp or 0)
            if e.hero then
                wp_hero_here[wi] = 1
            end
        end
    end

    local wp_feat = {}
    local p1_wp_mask = {}
    local p2_wp_mask = {}
    local hero_wp_mask = {}
    local any_p1, any_p2, any_hero = false, false, false

    for wi = 1, n_wps do
        local w = M.waypoints[wi]
        local hp = wp_e_hp[wi]
        local denom = math.max(hp, 1.0)
        local cnt = wp_e_cnt[wi]
        local pp = (npp_map and w.pi and npp_map[w.pi]) or { 0, 0, 0, 0 }
        wp_feat[wi] = {
            w.x / REF_W,
            w.y / REF_H,
            w.dist_to_exit,
            w.can_p1,
            w.can_p2,
            w.can_hero,
            math.min(cnt / 10.0, 2.0),
            math.log(1 + hp) / 10.0,
            wp_e_armor_hp[wi] / denom,
            wp_e_marmor_hp[wi] / denom,
            wp_e_fly_hp[wi] / denom,
            wp_e_boss[wi],
            cnt > 0 and (wp_e_speed[wi] / cnt / 60.0) or 0,
            wp_e_unblocked_hp[wi] / denom,
            math.log(1 + wp_ally_hp[wi]) / 8.0,
            wp_hero_here[wi],
            -- Per-path next-wave preview (4 dims: active_hp_log, armor, magic_armor, fly_or_fast)
            pp[1],
            pp[2],
            pp[3],
            pp[4],
        }

        local hero_can_move = (hero_alive == 1 and (store.tick_ts or 0) >= (M.hero_move_ready_ts or 0))
        local m1 = (p1_ready == 1 and w.can_p1 == 1) and 1 or 0
        local m2 = (p2_ready == 1 and w.can_p2 == 1) and 1 or 0
        local mh = (hero_can_move and w.can_hero == 1) and 1 or 0
        p1_wp_mask[wi] = m1
        p2_wp_mask[wi] = m2
        hero_wp_mask[wi] = mh
        if m1 == 1 then any_p1 = true end
        if m2 == 1 then any_p2 = true end
        if mh == 1 then any_hero = true end
    end

    if any_p1 then op_mask[M.OP_CAST_RAIN + 1] = 1 end
    if any_p2 then op_mask[M.OP_CAST_REINFORCE + 1] = 1 end
    if any_hero then op_mask[M.OP_MOVE_HERO + 1] = 1 end

    local done = store.game_outcome ~= nil
    local victory = (done and store.game_outcome.victory) and true or false

    local out = {
        global_feat = global_feat,
        slot_feat = slot_feat,
        wp_feat = wp_feat,
        n_slots = n_slots,
        n_wps = n_wps,
        op_mask = op_mask,
        slot_mask = slot_mask,
        p1_wp_mask = p1_wp_mask,
        p2_wp_mask = p2_wp_mask,
        hero_wp_mask = hero_wp_mask,
        rally_wp_mask = rally_wp_mask,
        done = done,
        victory = victory,
        lives = lives,
        max_lives = M.max_lives,
        gold = gold,
        wave = wave_num,
        wave_total = wave_tot,
        tick = store.tick or 0,
        total_enemies = total_enemies,
    }
    if include_static then
        out.static_geom = M.static_geom
    end
    return out
end

-- Ultra-fast flat numeric encoder (avoids O(N^2) pure-Lua JSON encoding on nested tables)
-- Layout: header(14 ints) | global(24) | slots(n_s*29) | wps(n_w*16) | op_mask(16)
--         | slot_mask(16*n_s) | wp_masks(3*n_w) | rally_wp_mask(n_s*n_w) [| static_geom(n_s*n_w*4)]
function M.encode_obs_flat(obs)
    local buf = {}
    local n = 0
    local function push(v)
        n = n + 1
        buf[n] = v
    end

    local n_s = obs.n_slots
    local n_w = obs.n_wps
    local has_static = obs.static_geom ~= nil and 1 or 0

    -- 14-element header
    push(n_s)
    push(n_w)
    push(obs.done and 1 or 0)
    push(obs.victory and 1 or 0)
    push(obs.lives or 0)
    push(obs.max_lives or 20)
    push(obs.gold or 0)
    push(obs.wave or 0)
    push(obs.wave_total or 1)
    push(obs.tick or 0)
    push(obs.action_ok == false and 0 or 1)
    push(obs.delta_lives or 0)
    push(obs.delta_wave or 0)
    push(obs.enemies_killed or 0)
    push(obs.early_gold or 0)
    push(has_static)

    -- global_feat (36)
    local gf = obs.global_feat
    for i = 1, 36 do push(gf[i]) end

    -- slot_feat (n_s * 29)
    local sf = obs.slot_feat
    for si = 1, n_s do
        local row = sf[si]
        for j = 1, 29 do push(row[j]) end
    end

    -- wp_feat (n_w * 20)
    local wf = obs.wp_feat
    for wi = 1, n_w do
        local row = wf[wi]
        for j = 1, 20 do push(row[j]) end
    end

    -- op_mask (16)
    local om = obs.op_mask
    for op = 1, M.NUM_OPS do push(om[op]) end

    -- slot_mask (16 * n_s)
    local sm = obs.slot_mask
    for op = 1, M.NUM_OPS do
        local row = sm[op]
        for si = 1, n_s do push(row[si]) end
    end

    -- wp_masks (3 * n_w)
    local p1m, p2m, hm = obs.p1_wp_mask, obs.p2_wp_mask, obs.hero_wp_mask
    for wi = 1, n_w do push(p1m[wi]) end
    for wi = 1, n_w do push(p2m[wi]) end
    for wi = 1, n_w do push(hm[wi]) end

    -- rally_wp_mask (n_s * n_w)
    local rm = obs.rally_wp_mask
    for si = 1, n_s do
        local row = rm[si]
        for wi = 1, n_w do push(row[wi]) end
    end

    -- optional static_geom (n_s * n_w * 4)
    if has_static == 1 then
        local sg = obs.static_geom
        for si = 1, n_s do
            local srow = sg[si]
            for wi = 1, n_w do
                local g = srow[wi]
                push(g[1]); push(g[2]); push(g[3]); push(g[4])
            end
        end
    end

    return table.concat(buf, " ")
end

return M
