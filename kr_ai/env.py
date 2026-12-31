"""Universal map-agnostic Gymnasium environment for Kingdom Rush 1."""

from typing import Any, Dict, Optional, Tuple
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

from .protocol import KRWorkerClient

MAX_SLOTS = 20
MAX_WPS = 40
NUM_OPS = 16
GLOBAL_DIM = 36
SLOT_DIM = 29
WP_DIM = 20
GEOM_DIM = 4

# Operation IDs (must match kr_headless_core.lua)
OP_NOOP = 0
OP_CALL_WAVE = 1
OP_BUILD_ARCHER = 2
OP_BUILD_BARRACK = 3
OP_BUILD_MAGE = 4
OP_BUILD_ENGINEER = 5
OP_UPGRADE_A = 6
OP_UPGRADE_B = 7
OP_UPGRADE_POWER_1 = 8
OP_UPGRADE_POWER_2 = 9
OP_UPGRADE_POWER_3 = 10
OP_SELL = 11
OP_SET_RALLY = 12
OP_CAST_RAIN = 13
OP_CAST_REINFORCE = 14
OP_MOVE_HERO = 15

# Ops that require selecting a tower slot
SLOT_OPS = {
    OP_BUILD_ARCHER, OP_BUILD_BARRACK, OP_BUILD_MAGE, OP_BUILD_ENGINEER,
    OP_UPGRADE_A, OP_UPGRADE_B, OP_UPGRADE_POWER_1, OP_UPGRADE_POWER_2,
    OP_UPGRADE_POWER_3, OP_SELL, OP_SET_RALLY,
}

# Ops that require selecting a path waypoint
WP_OPS = {OP_SET_RALLY, OP_CAST_RAIN, OP_CAST_REINFORCE, OP_MOVE_HERO}

STAGE_MODES = {
    "campaign": 1,
    "heroic": 2,
    "iron": 3,
}

DIFFICULTIES = {
    "easy": 1,
    "normal": 2,
    "veteran": 3,
}

HEROES = [
    "hero_gerald",
    "hero_alleria",
    "hero_malik",
    "hero_bolin",
    "hero_magnus",
    "hero_ignus",
    "hero_denas",
    "hero_ingvar",
    "hero_elora",
    "hero_oni",
    "hero_hacksaw",
    "hero_thor",
    "hero_10yr",
]


def _unpack_flat(arr: np.ndarray, static_geom: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Unpack C-parsed flat float32 array from Lua into structured obs dict + meta dict."""
    # Header (16 values)
    n_slots = int(arr[0])
    n_wps = int(arr[1])
    done = bool(arr[2] > 0.5)
    victory = bool(arr[3] > 0.5)
    lives = int(arr[4])
    max_lives = int(arr[5])
    gold = int(arr[6])
    wave = int(arr[7])
    wave_total = max(1, int(arr[8]))
    tick = int(arr[9])
    action_ok = bool(arr[10] > 0.5)
    delta_lives = int(arr[11])
    delta_wave = int(arr[12])
    enemies_killed = int(arr[13])
    early_gold = int(arr[14])
    has_static = int(arr[15]) == 1

    p = 16
    global_feat = arr[p : p + GLOBAL_DIM].copy()
    p += GLOBAL_DIM

    slot_feat = np.zeros((MAX_SLOTS, SLOT_DIM), dtype=np.float32)
    slot_valid = np.zeros((MAX_SLOTS,), dtype=np.bool_)
    if n_slots > 0:
        sz = n_slots * SLOT_DIM
        slot_feat[:n_slots] = arr[p : p + sz].reshape(n_slots, SLOT_DIM)
        slot_valid[:n_slots] = True
        p += sz

    wp_feat = np.zeros((MAX_WPS, WP_DIM), dtype=np.float32)
    wp_valid = np.zeros((MAX_WPS,), dtype=np.bool_)
    if n_wps > 0:
        sz = n_wps * WP_DIM
        wp_feat[:n_wps] = arr[p : p + sz].reshape(n_wps, WP_DIM)
        wp_valid[:n_wps] = True
        p += sz

    op_mask = (arr[p : p + NUM_OPS] > 0.5)
    p += NUM_OPS

    slot_mask = np.zeros((NUM_OPS, MAX_SLOTS), dtype=np.bool_)
    if n_slots > 0:
        sz = NUM_OPS * n_slots
        slot_mask[:, :n_slots] = (arr[p : p + sz].reshape(NUM_OPS, n_slots) > 0.5)
        p += sz

    wp_mask = np.zeros((3, MAX_WPS), dtype=np.bool_)
    if n_wps > 0:
        sz = 3 * n_wps
        wp_mask[:, :n_wps] = (arr[p : p + sz].reshape(3, n_wps) > 0.5)
        p += sz

    rally_wp_mask = np.zeros((MAX_SLOTS, MAX_WPS), dtype=np.bool_)
    if n_slots > 0 and n_wps > 0:
        sz = n_slots * n_wps
        rally_wp_mask[:n_slots, :n_wps] = (arr[p : p + sz].reshape(n_slots, n_wps) > 0.5)
        p += sz

    if has_static:
        static_geom.fill(0.0)
        if n_slots > 0 and n_wps > 0:
            sz = n_slots * n_wps * GEOM_DIM
            static_geom[:n_slots, :n_wps] = arr[p : p + sz].reshape(n_slots, n_wps, GEOM_DIM)

    obs = {
        "global_feat": global_feat,
        "slot_feat": slot_feat,
        "wp_feat": wp_feat,
        "slot_valid": slot_valid,
        "wp_valid": wp_valid,
        "static_geom": static_geom.copy(),
        "op_mask": op_mask,
        "slot_mask": slot_mask,
        "wp_mask": wp_mask,
        "rally_wp_mask": rally_wp_mask,
    }
    meta = {
        "n_slots": n_slots,
        "n_wps": n_wps,
        "done": done,
        "victory": victory,
        "lives": lives,
        "max_lives": max_lives,
        "gold": gold,
        "wave": wave,
        "wave_total": wave_total,
        "tick": tick,
        "action_ok": action_ok,
        "delta_lives": delta_lives,
        "delta_wave": delta_wave,
        "enemies_killed": enemies_killed,
        "early_gold": early_gold,
    }
    return obs, meta


class KingdomRushEnv:
    """Map-agnostic Gymnasium-compatible environment for Kingdom Rush 1."""

    def __init__(
        self,
        level_idx: int = 1,
        level_mode: int = 1,
        level_difficulty: int = 3,
        hero: Optional[str] = "hero_gerald",
        upgrade_level: int = 5,
        frame_skip: int = 30,
        max_steps: Optional[int] = None,
        auto_reflex: bool = True,
        leak_penalty: float = 2.0,
    ) -> None:
        self.default_opts = {
            "level_idx": level_idx,
            "level_mode": level_mode,
            "level_difficulty": level_difficulty,
            "hero": hero,
            "upgrade_level": upgrade_level,
            "auto_reflex": auto_reflex,
        }
        self.frame_skip = frame_skip
        # ~25 minutes of in-game time regardless of frame_skip (1500 steps @ frame_skip=30, 3000 @ 15)
        self.max_steps = max_steps if max_steps is not None else max(1200, int(45000 / max(1, frame_skip)))
        self.pre_wave_limit = max(12, int(300 / max(1, frame_skip)))
        self.leak_penalty = leak_penalty

        self.worker = KRWorkerClient()
        self._static_geom = np.zeros((MAX_SLOTS, MAX_WPS, GEOM_DIM), dtype=np.float32)
        self._step_count = 0
        self._pre_wave_steps = 0
        self._cur_opts = dict(self.default_opts)

        if spaces is not None:
            self.observation_space = spaces.Dict({
                "global_feat": spaces.Box(-10.0, 10.0, shape=(GLOBAL_DIM,), dtype=np.float32),
                "slot_feat": spaces.Box(-10.0, 10.0, shape=(MAX_SLOTS, SLOT_DIM), dtype=np.float32),
                "wp_feat": spaces.Box(-10.0, 10.0, shape=(MAX_WPS, WP_DIM), dtype=np.float32),
                "slot_valid": spaces.MultiBinary(MAX_SLOTS),
                "wp_valid": spaces.MultiBinary(MAX_WPS),
                "static_geom": spaces.Box(-10.0, 10.0, shape=(MAX_SLOTS, MAX_WPS, GEOM_DIM), dtype=np.float32),
                "op_mask": spaces.MultiBinary(NUM_OPS),
                "slot_mask": spaces.MultiBinary((NUM_OPS, MAX_SLOTS)),
                "wp_mask": spaces.MultiBinary((3, MAX_WPS)),
                "rally_wp_mask": spaces.MultiBinary((MAX_SLOTS, MAX_WPS)),
            })
            self.action_space = spaces.MultiDiscrete([NUM_OPS, MAX_SLOTS, MAX_WPS])

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        opts = dict(self.default_opts)
        if options:
            opts.update(options)
        if seed is not None:
            opts["seed"] = int(seed)
        self._cur_opts = opts
        self._step_count = 0
        self._pre_wave_steps = 0

        try:
            arr = self.worker.reset(opts)
        except Exception:
            self.worker.restart()
            arr = self.worker.reset(opts)

        obs, raw = _unpack_flat(arr, self._static_geom)
        info = {
            "level_idx": opts["level_idx"],
            "level_mode": opts["level_mode"],
            "level_difficulty": opts["level_difficulty"],
            "lives": raw["lives"],
            "max_lives": raw["max_lives"],
            "gold": raw["gold"],
            "wave": raw["wave"],
            "wave_total": raw["wave_total"],
        }
        return obs, info

    def _apply_pre_wave_mask(self, obs: Dict[str, np.ndarray], wave: int) -> None:
        """Enforce Wave 1 start via op_mask (on-policy, no silent action override)."""
        if wave == 0 and self._pre_wave_steps >= self.pre_wave_limit and obs["op_mask"][OP_CALL_WAVE]:
            obs["op_mask"][:] = False
            obs["op_mask"][OP_CALL_WAVE] = True

    def step(
        self, action: Tuple[int, int, int]
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        op, slot, wp = int(action[0]), int(action[1]), int(action[2])
        self._step_count += 1

        arr = self.worker.step(op=op, slot=slot, wp=wp, frame_skip=self.frame_skip)
        obs, raw = _unpack_flat(arr, self._static_geom)

        done = bool(raw["done"])
        victory = bool(raw["victory"])
        lives = int(raw["lives"])
        max_lives = int(raw["max_lives"])
        wave = int(raw["wave"])
        wave_total = max(1, int(raw["wave_total"]))

        # --- Mode-normalized O(1)-scaled reward shaping (~[-2.6, +2.8] across Campaign/Heroic/Iron) ---
        reward = 0.0
        enemies_killed = int(raw.get("enemies_killed", 0))
        delta_wave = int(raw.get("delta_wave", 0))
        delta_lives = int(raw.get("delta_lives", 0))
        early_gold = int(raw.get("early_gold", 0))

        # Gentle combat & normalized wave-progression signal (kept small so winning dominates Lv1 kill-farming)
        reward += 0.001 * enemies_killed
        if delta_wave > 0:
            reward += 0.40 * (delta_wave / wave_total)
        if early_gold > 0:
            reward += 0.0002 * early_gold

        # Tiny anti-spam cost on zero-gold micro ops & anti-churn feedback on selling
        if op in (OP_MOVE_HERO, OP_SET_RALLY):
            reward -= 0.0005
        elif op == OP_SELL and raw.get("action_ok", False):
            reward -= 0.015

        # Max-lives-normalized leak penalty: full wipe costs -leak_penalty in both 20-life Campaign and 1-life Heroic/Iron
        if delta_lives < 0:
            reward += self.leak_penalty * (delta_lives / max(1, max_lives))

        # Track pre-wave prep time and enforce Wave 1 start cleanly via op_mask on the next obs
        if wave == 0:
            self._pre_wave_steps += 1
            if self._pre_wave_steps > self.pre_wave_limit:
                reward -= 0.005
            self._apply_pre_wave_mask(obs, wave)
        else:
            self._pre_wave_steps = 0

        # Terminal bonuses (victory-dominant so 1,000+ step Elite stages prioritize winning over Lv1 kill-farming)
        truncated = False
        if done:
            if victory:
                reward += 1.50 + 1.00 * (lives / max(1, max_lives))
                if lives >= max_lives:
                    reward += 0.50  # Perfect 3-star / 0-leak clear -> +3.00 total
            else:
                reward -= 0.80
        elif self._step_count >= self.max_steps:
            truncated = True
            reward -= 0.50

        info = {
            "level_idx": self._cur_opts["level_idx"],
            "level_mode": self._cur_opts["level_mode"],
            "level_difficulty": self._cur_opts["level_difficulty"],
            "victory": victory,
            "perfect": bool(done and victory and lives >= max_lives),
            "lives": lives,
            "max_lives": max_lives,
            "gold": int(raw["gold"]),
            "wave": wave,
            "wave_total": wave_total,
            "wave_frac": wave / wave_total,
            "tick": int(raw["tick"]),
            "action_ok": bool(raw.get("action_ok", True)),
            "steps": self._step_count,
        }
        return obs, float(reward), done, truncated, info

    def close(self) -> None:
        self.worker.close()
