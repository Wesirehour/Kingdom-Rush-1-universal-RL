-- Native LuaJIT 2.0.x headless runner for Kingdom Rush 1 (zero LÖVE / zero Wine overhead on Linux!)
-- Must be launched with cwd = headless_runtime/game_src (e.g. `luajit kr_luajit_runner.lua`).

io.stdout:setvbuf("no")
io.stderr:setvbuf("no")

package.path = "./?.lua;./?/init.lua;?.lua;?/init.lua;" .. package.path

local function _is_file(p)
    if not p or p == "" then return false end
    local f = io.open(p, "rb")
    if not f then return false end
    -- On Linux, io.open on a directory succeeds, while f:read(1) returns (nil, "Is a directory")
    local data, err = f:read(1)
    f:close()
    return (data ~= nil) or (err == nil)
end

local function _read_file(p)
    local f, err = io.open(p, "rb")
    if not f then return nil, err end
    local content = f:read("*a")
    f:close()
    return content, #content
end

local _time_fn = os.clock
local ok_ffi, ffi = pcall(require, "ffi")
if ok_ffi and ffi.os ~= "Windows" then
    pcall(function()
        ffi.cdef[[
            typedef long time_t;
            struct kr_timespec { time_t tv_sec; long tv_nsec; };
            int clock_gettime(int clk_id, struct kr_timespec *tp);
        ]]
        local ts = ffi.new("struct kr_timespec")
        if ffi.C.clock_gettime(1, ts) == 0 then -- CLOCK_MONOTONIC = 1
            _time_fn = function()
                ffi.C.clock_gettime(1, ts)
                return tonumber(ts.tv_sec) + tonumber(ts.tv_nsec) * 1e-9
            end
        end
    end)
end

local noop = function() end

-- Minimal LÖVE 0.10.2 API shim covering every call made by headless Kingdom Rush across all 78 stages
love = {
    filesystem = {
        setRequirePath = function(p)
            if p and p ~= "" then
                package.path = p .. ";" .. package.path
            end
        end,
        isFile = _is_file,
        exists = _is_file,
        load = function(p)
            return loadfile(p)
        end,
        read = _read_file,
        write = function() return true end,
        createDirectory = function() return true end,
        getWorkingDirectory = function() return "." end,
        getSaveDirectory = function() return "/tmp" end,
        getDirectoryItems = function() return {} end,
        isDirectory = function() return false end,
    },
    math = {
        setRandomSeed = function(seed)
            math.randomseed(tonumber(seed) or 1)
        end,
        random = math.random,
    },
    timer = {
        getTime = function() return _time_fn() end,
        step = noop,
        getDelta = function() return 1 / 30 end,
    },
    event = {
        quit = function(code)
            os.exit(tonumber(code) or 0)
        end,
        pump = noop,
        poll = function() return noop end,
    },
    system = {
        getOS = function() return "Linux" end,
    },
    errhand = function(msg)
        io.stderr:write("LUAJIT HEADLESS ERROR: " .. tostring(msg) .. "\n" .. debug.traceback("", 2) .. "\n")
        io.stderr:flush()
        os.exit(1)
    end,
}

package.loaded["love"] = love
package.loaded["love.filesystem"] = love.filesystem
package.loaded["love.math"] = love.math
package.loaded["love.timer"] = love.timer
package.loaded["love.event"] = love.event
package.loaded["love.system"] = love.system

local entry = os.getenv("KR_ENTRY_SCRIPT") or "kr_headless_bridge"
require(entry)

if type(love.load) == "function" then
    local ok, err = xpcall(function() love.load(arg or {}) end, debug.traceback)
    if not ok then
        io.stderr:write("LUAJIT HEADLESS CRASH:\n" .. tostring(err) .. "\n")
        io.stderr:flush()
        os.exit(1)
    end
end
