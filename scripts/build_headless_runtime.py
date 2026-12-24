"""Build a minimal, Steam-free (~17 MB) standalone Windows headless runtime for private Git transfer."""

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_RUNTIME = PROJECT_ROOT / "game_runtime"
DST_RUNTIME = PROJECT_ROOT / "headless_runtime"

# DLLs actually needed by love.exe on Windows (no steam_api.dll, no Kingdom Rush.exe)
NEEDED_ROOT_FILES = [
    "love.exe",
    "love.dll",
    "lua51.dll",
    "SDL2.dll",
    "OpenAL32.dll",
    "mpg123.dll",
    "msvcp120.dll",
    "msvcr120.dll",
    "libcurl-x64.dll",
    "khttps.dll",
]

# Only keep tiny text strings from _assets/ (skip 382 MB of images/audio/fonts)
NEEDED_ASSET_FILES = [
    "_assets/kr1-desktop/strings/en.lua",
]


def main() -> None:
    if DST_RUNTIME.exists():
        shutil.rmtree(DST_RUNTIME)
    DST_RUNTIME.mkdir(parents=True)

    # 1. Copy minimal Love2D Windows binaries & DLLs (no Steam API, no 359MB fused exe)
    for fname in NEEDED_ROOT_FILES:
        src = SRC_RUNTIME / fname
        if src.exists():
            shutil.copy2(src, DST_RUNTIME / fname)

    # 2. Copy all non-asset Lua scripts (game logic, levels, waves, paths, headless bridge)
    src_code = SRC_RUNTIME / "game_src"
    dst_code = DST_RUNTIME / "game_src"
    file_count = 0
    for root, dirs, files in os.walk(src_code):
        rel_root = Path(root).relative_to(src_code)
        # Skip heavy _assets directory entirely (handled selectively below)
        if rel_root.parts and rel_root.parts[0] == "_assets":
            dirs[:] = []
            continue
        for f in files:
            # Skip backups and temporary benchmark scripts
            if f in ("conf_orig.lua", "main_orig.lua", "kr_bench_test.lua", "kr_catalog_stages.lua"):
                continue
            src_f = Path(root) / f
            dst_f = dst_code / rel_root / f
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            file_count += 1

    # 3. Copy minimal English strings table for i18n
    for rel in NEEDED_ASSET_FILES:
        src_f = src_code / rel
        if src_f.exists():
            dst_f = dst_code / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            file_count += 1

    # 4. Write pure headless-only conf.lua & main.lua so headless_runtime never looks for main_orig.lua
    (dst_code / "conf.lua").write_text(
        "function love.conf(t)\n"
        "    t.modules.window = false\n"
        "    t.modules.graphics = false\n"
        "    t.modules.audio = false\n"
        "    t.modules.sound = false\n"
        "    t.modules.joystick = false\n"
        "    t.modules.physics = false\n"
        "    t.modules.video = false\n"
        "    t.console = false\n"
        "end\n",
        encoding="utf-8",
    )
    (dst_code / "main.lua").write_text(
        'local entry = os.getenv("KR_ENTRY_SCRIPT") or "kr_headless_bridge"\n'
        "require(entry)\n",
        encoding="utf-8",
    )

    # Calculate total size & largest file
    total_bytes = 0
    max_file = ("", 0)
    for r, _, fs in os.walk(DST_RUNTIME):
        for f in fs:
            p = Path(r) / f
            sz = p.stat().st_size
            total_bytes += sz
            if sz > max_file[1]:
                max_file = (str(p.relative_to(DST_RUNTIME)), sz)

    print(f"Built headless_runtime cleanly!")
    print(f"  Total files:  {file_count + len(NEEDED_ROOT_FILES)}")
    print(f"  Total size:   {total_bytes / 1e6:.2f} MB")
    print(f"  Largest file: {max_file[0]} ({max_file[1] / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
