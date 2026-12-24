-- Ultra-fast flat-numeric stdin/stdout IPC bridge for headless Kingdom Rush RL worker
io.stdout:setvbuf("no")
io.stderr:setvbuf("no")

local core = require("kr_headless_core")

local RESP_PREFIX = "KR_FLAT:"

function love.load()
    core.bootstrap_engine()
    local json = core.json

    -- Redirect stray Lua print() calls to stderr so stdout stays strictly protocol-clean
    print = function(...)
        local parts = {}
        for i = 1, select("#", ...) do
            parts[i] = tostring(select(i, ...))
        end
        io.stderr:write(table.concat(parts, "\t") .. "\n")
    end

    io.stdout:write("KR_BRIDGE_READY\n")
    io.stdout:flush()

    while true do
        local line = io.stdin:read("*l")
        if not line then
            break
        end
        local first = string.byte(line, 1)
        if first == 83 then -- 'S' fast step: "S op slot wp frame_skip"
            local op, slot, wp, fskip = string.match(line, "^S%s+(%d+)%s+(%d+)%s+(%d+)%s+(%d+)")
            local obs = core.step(tonumber(op) or 0, tonumber(slot) or 0, tonumber(wp) or 0, tonumber(fskip) or 15)
            io.stdout:write(RESP_PREFIX .. core.encode_obs_flat(obs) .. "\n")
            io.stdout:flush()
        elseif first == 82 then -- 'R' reset with JSON opts: "R {...}"
            local opts = json.decode(string.sub(line, 3))
            local obs = core.reset(opts or {})
            io.stdout:write(RESP_PREFIX .. core.encode_obs_flat(obs) .. "\n")
            io.stdout:flush()
        elseif first == 81 then -- 'Q' quit
            io.stdout:write("KR_BYE\n")
            io.stdout:flush()
            break
        end
    end

    love.event.quit(0)
end
