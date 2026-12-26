"""Fast flat-numeric stdin/stdout client managing a headless Love2D Kingdom Rush worker."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

_WORKER_ID_LOCK = threading.Lock()
_NEXT_WORKER_ID = 0


def _alloc_worker_id() -> int:
    global _NEXT_WORKER_ID
    with _WORKER_ID_LOCK:
        wid = _NEXT_WORKER_ID
        _NEXT_WORKER_ID += 1
        return wid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_HEADLESS_DIR = PROJECT_ROOT / "headless_runtime"
_FULL_DIR = PROJECT_ROOT / "game_runtime"
_DEFAULT_RUNTIME = _HEADLESS_DIR if (_HEADLESS_DIR / "love.exe").exists() else _FULL_DIR

LOVE_EXE = _DEFAULT_RUNTIME / "love.exe"
GAME_SRC = _DEFAULT_RUNTIME / "game_src"
VISUAL_LOVE_EXE = _FULL_DIR / "love.exe"
VISUAL_GAME_SRC = _FULL_DIR / "game_src"
RESP_PREFIX = b"KR_FLAT:"


class KRWorkerClient:
    """Manages one headless Love2D subprocess communicating via flat-numeric stdin/stdout pipes."""

    def __init__(
        self,
        love_exe: Path = LOVE_EXE,
        game_src: Path = GAME_SRC,
        startup_timeout: Optional[float] = None,
        worker_id: Optional[int] = None,
    ) -> None:
        self.love_exe = Path(love_exe)
        self.game_src = Path(game_src)
        self.worker_id = _alloc_worker_id() if worker_id is None else worker_id
        self.startup_timeout = (
            startup_timeout if startup_timeout is not None else (15.0 if sys.platform == "win32" else 30.0)
        )
        self.proc: Optional[subprocess.Popen] = None
        self._start()

    def _build_launch_cmd(self) -> List[str]:
        """Build cross-platform command (native on Windows; wine64 or KR_LOVE_CMD on Linux/Colab)."""
        # Prefer relative 'game_src' when inside cwd so Windows & Wine need zero path translation
        try:
            game_arg = str(self.game_src.relative_to(self.love_exe.parent))
        except ValueError:
            game_arg = str(self.game_src)

        custom_cmd = os.environ.get("KR_LOVE_CMD", "").strip()
        if custom_cmd:
            return shlex.split(custom_cmd) + [game_arg]

        if sys.platform == "win32":
            return [str(self.love_exe), game_arg]

        if self.love_exe.suffix.lower() == ".exe":
            wine_bin = shutil.which("wine64") or shutil.which("wine")
            if not wine_bin:
                raise RuntimeError(
                    "Running headless_runtime/love.exe on Linux requires Wine (`apt-get install -y wine64`) "
                    "or setting KR_LOVE_CMD to a Linux LÖVE 0.10.2 (LuaJIT 2.0) binary."
                )
            return [wine_bin, self.love_exe.name, game_arg]

        return [str(self.love_exe), game_arg]

    def _ensure_wine_prefix(self) -> str:
        """Return an isolated per-worker WINEPREFIX on Linux so each worker has its own wineserver (no IPC lock)."""
        prefix_root = Path(os.environ.get("KR_WINE_PREFIX_ROOT", "/tmp/kr_wine_workers"))
        prefix = prefix_root / f"w{self.worker_id}"
        if not prefix.exists():
            base = Path(os.environ.get("KR_WINE_BASE_PREFIX", "/tmp/kr_wine_base"))
            prefix_root.mkdir(parents=True, exist_ok=True)
            if base.exists():
                shutil.copytree(base, prefix, symlinks=True, dirs_exist_ok=True)
        return str(prefix)

    def _start(self) -> None:
        env = os.environ.copy()
        env["KR_HEADLESS"] = "1"
        env["KR_ENTRY_SCRIPT"] = "kr_headless_bridge"
        cmd = self._build_launch_cmd()
        if sys.platform != "win32":
            env.setdefault("WINEDEBUG", "-all")
            env.setdefault("SDL_VIDEODRIVER", "dummy")
            env.setdefault("SDL_AUDIODRIVER", "dummy")
            env.setdefault("DISPLAY", "")
            # Isolate each Wine worker into its own WINEPREFIX/wineserver to eliminate single-server lock bottleneck
            if (
                os.environ.get("KR_SHARED_WINEPREFIX", "0") != "1"
                and not os.environ.get("WINEPREFIX")
                and len(cmd) > 0
                and "wine" in Path(cmd[0]).name.lower()
            ):
                env["WINEPREFIX"] = self._ensure_wine_prefix()

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=str(self.love_exe.parent),
            bufsize=65536,
        )

        deadline = time.time() + self.startup_timeout
        assert self.proc.stdout is not None
        ready = False
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Love2D worker exited early with code {self.proc.returncode}")
                time.sleep(0.01)
                continue
            if line.strip() == b"KR_BRIDGE_READY":
                ready = True
                break

        if not ready:
            self.close()
            raise TimeoutError("Timed out waiting for KR_BRIDGE_READY from Love2D worker")

    def _read_flat(self) -> np.ndarray:
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise ConnectionError(f"Lost pipe to Love2D worker (returncode={self.proc.poll()})")
            if raw.startswith(RESP_PREFIX):
                return np.fromstring(raw[len(RESP_PREFIX):].decode("ascii"), sep=" ", dtype=np.float32)

    def reset(self, opts: Optional[Dict[str, Any]] = None) -> np.ndarray:
        assert self.proc is not None and self.proc.stdin is not None
        msg = ("R " + json.dumps(opts or {}, separators=(",", ":")) + "\n").encode("utf-8")
        self.proc.stdin.write(msg)
        self.proc.stdin.flush()
        return self._read_flat()

    def step(self, op: int, slot: int = 0, wp: int = 0, frame_skip: int = 15) -> np.ndarray:
        assert self.proc is not None and self.proc.stdin is not None
        msg = f"S {int(op)} {int(slot)} {int(wp)} {int(frame_skip)}\n".encode("ascii")
        self.proc.stdin.write(msg)
        self.proc.stdin.flush()
        return self._read_flat()

    def restart(self) -> None:
        self.close()
        self._start()

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write(b"Q\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def __del__(self) -> None:
        self.close()
