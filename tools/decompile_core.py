import os
import sys
import traceback

sys.path.insert(0, r"e:\code\My_Projects\KingDom_Rush\tools\ljd")
from ljd.tools import set_luajit_version, process_file

# Kingdom Rush Steam uses LuaJIT 2.0.4 (bytecode version 1 -> version 20 in ljd)
set_luajit_version(20)

SRC_ROOT = r"e:\code\My_Projects\KingDom_Rush\game_runtime\game_src"
OUT_ROOT = r"e:\code\My_Projects\KingDom_Rush\decompiled"

CORE_FILES = [
    "conf.lua",
    "main.lua",
    "main_globals.lua",
    "features.lua",
    "all/constants.lua",
    "all/difficulty.lua",
    "all/director.lua",
    "all/game.lua",
    "all/systems.lua",
    "all/components.lua",
    "all/entity_db.lua",
    "all/path_db.lua",
    "all/wave_db.lua",
    "all/scripts.lua",
    "all/level_utils.lua",
    "all/script_utils.lua",
    "all/storage.lua",
    "all/templates.lua",
    "all-desktop/game_gui.lua",
    "lib/klove/simulation.lua",
    "lib/klove/image_db.lua",
    "lib/klove/animation_db.lua",
    "lib/klove/sound_db.lua",
    "kr1/game_settings.lua",
    "kr1/game_scripts.lua",
    "kr1/game_templates.lua",
    "kr1/upgrades.lua",
    "kr1/data/tower_menus_data.lua",
    "kr1/data/levels/level01.lua",
    "kr1/data/levels/level01_data.lua",
    "kr1/data/levels/level01_paths.lua",
    "kr1/data/waves/level01_waves_campaign.lua",
    "kr1/data/waves/level01_waves_heroic.lua",
    "kr1/data/waves/level01_waves_iron.lua",
    "kr1-desktop/data/director_data.lua",
    "kr1-desktop/data/map_data.lua",
]

ok_count = 0
fail_files = []

for rel in CORE_FILES:
    in_path = os.path.join(SRC_ROOT, rel)
    out_path = os.path.join(OUT_ROOT, rel)
    if not os.path.exists(in_path):
        print(f"SKIP (not found): {rel}")
        continue
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    try:
        process_file(in_path, out_path)
        ok_count += 1
    except Exception as e:
        fail_files.append((rel, str(e)))
        print(f"FAIL: {rel} -> {e}")

print(f"\nDone: {ok_count}/{len(CORE_FILES)} decompiled, {len(fail_files)} failed.")
