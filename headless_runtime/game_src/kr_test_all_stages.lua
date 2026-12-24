io.stdout:setvbuf("no")
local core = require("kr_headless_core")

function love.load()
    core.bootstrap_engine()
    local modes = { GAME_MODE_CAMPAIGN, GAME_MODE_HEROIC, GAME_MODE_IRON }
    local mode_names = { "CAMPAIGN", "HEROIC", "IRON" }
    local passed, failed = 0, 0
    local t0 = love.timer.getTime()

    for lvl = 1, 26 do
        for mi, mode in ipairs(modes) do
            local ok, err = pcall(function()
                local hero = (mode == GAME_MODE_HEROIC and lvl <= 9) and nil or "hero_gerald"
                local obs0 = core.reset({
                    level_idx = lvl,
                    level_mode = mode,
                    level_difficulty = DIFFICULTY_HARD,
                    hero = hero,
                    upgrade_level = 5,
                    seed = 1000 + lvl * 10 + mi,
                })
                assert(obs0.n_slots > 0 and obs0.n_wps > 0, "Missing slots or waypoints")
                local obs1 = core.step(core.OP_CALL_WAVE, 0, 0, 600)
                local flat = core.encode_obs_flat(obs1)
                assert(#flat > 100, "Encoded obs too short")
            end)
            if ok then
                passed = passed + 1
            else
                failed = failed + 1
                print(string.format("FAIL level%02d %s: %s", lvl, mode_names[mi], tostring(err)))
            end
        end
    end

    local dt = love.timer.getTime() - t0
    print(string.format("\nSTANDALONE HEADLESS 78-STAGE TEST: %d/%d PASSED, %d FAILED in %.2fs", passed, passed + failed, failed, dt))
    love.event.quit(failed == 0 and 0 or 1)
end
