"""Parallel multi-core Kingdom Rush environment + Prioritized Level Replay (PLR) curriculum."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .env import KingdomRushEnv


@dataclass
class StageSpec:
    level_idx: int
    level_mode: int = 1        # 1=campaign, 2=heroic, 3=iron
    level_difficulty: int = 3  # 1=easy, 2=normal, 3=veteran
    hero: Optional[str] = "hero_gerald"
    upgrade_level: int = 5

    @property
    def key(self) -> Tuple[int, int, int]:
        return (self.level_idx, self.level_mode, self.level_difficulty)

    def to_opts(self) -> Dict[str, Any]:
        return {
            "level_idx": self.level_idx,
            "level_mode": self.level_mode,
            "level_difficulty": self.level_difficulty,
            "hero": self.hero,
            "upgrade_level": self.upgrade_level,
        }


class StageCurriculum:
    """Progressive Frontier-Unlock + Learnable-Frontier PLR sampler.

    When `tier_sizes` is provided, stages are unlocked tier-by-tier only after the
    currently active pool reaches `unlock_win_threshold` (preventing 0%-win collapse).
    """

    def __init__(
        self,
        stages: List[StageSpec],
        temperature: float = 0.7,
        min_prob: Optional[float] = None,
        tier_sizes: Optional[List[int]] = None,
        unlock_win_threshold: float = 0.70,
        min_tier_stage_win: float = 0.0,
        per_stage_graduation: bool = False,
        anchor_win_threshold: float = 0.0,
        min_episodes_per_stage: int = 12,
        seed: int = 42,
    ) -> None:
        assert len(stages) > 0
        self.stages = stages
        self.temperature = temperature
        self._fixed_min_prob = min_prob
        self.unlock_win_threshold = unlock_win_threshold
        self.min_tier_stage_win = min_tier_stage_win
        self.per_stage_graduation = per_stage_graduation
        self.anchor_win_threshold = anchor_win_threshold
        self.min_episodes_per_stage = min_episodes_per_stage
        self.rng = np.random.default_rng(seed)

        if tier_sizes is not None:
            assert sum(tier_sizes) == len(stages), "tier_sizes must sum to len(stages)"
            self.tier_bounds = list(np.cumsum(tier_sizes))
            self.tier_idx = 0
            self.active_count = int(self.tier_bounds[0])
        else:
            self.tier_bounds = [len(stages)]
            self.tier_idx = 0
            self.active_count = len(stages)

        self.unlocked = np.zeros(len(stages), dtype=np.bool_)
        self.unlocked[: self.active_count] = True

        # Rolling EMA stats per stage
        self.perfect_ema = np.zeros(len(stages), dtype=np.float64)
        self.win_ema = np.zeros(len(stages), dtype=np.float64)
        self.wave_ema = np.zeros(len(stages), dtype=np.float64)
        self.episodes = np.zeros(len(stages), dtype=np.int64)
        self._key_to_idx = {s.key: i for i, s in enumerate(stages)}
        self._num_unique_stages = len({(s.level_idx, s.level_mode) for s in stages})

    def _active_indices(self) -> np.ndarray:
        """Return currently unlocked indices, auto-retiring lower difficulties once a higher difficulty is unlocked."""
        best_diff: Dict[Tuple[int, int], int] = {}
        for i, s in enumerate(self.stages):
            if not self.unlocked[i]:
                continue
            lm = (s.level_idx, s.level_mode)
            if s.level_difficulty > best_diff.get(lm, -1):
                best_diff[lm] = s.level_difficulty
        return np.asarray(
            [
                i
                for i, s in enumerate(self.stages)
                if self.unlocked[i] and s.level_difficulty == best_diff[(s.level_idx, s.level_mode)]
            ],
            dtype=np.int64,
        )

    @property
    def active_stages(self) -> List[StageSpec]:
        return [self.stages[int(i)] for i in self._active_indices()]

    def difficulty_coverage(self) -> float:
        """Weighted coverage in (0, 1]: Easy=1/3, Normal=2/3, Veteran=1.0 per unique (level, mode)."""
        act = self._active_indices()
        weighted = sum(self.stages[int(i)].level_difficulty / 3.0 for i in act)
        return float(weighted / max(1, self._num_unique_stages))

    def sample(self) -> Tuple[int, StageSpec]:
        act = self._active_indices()
        n = len(act)
        win = self.win_ema[act]
        perf = self.perfect_ema[act]
        wave = self.wave_ema[act]
        eps = self.episodes[act]

        # Prioritize learnable frontier stages (partial wins or high wave progress)
        # rather than dumping all rollouts onto 0%-win impossible stages.
        unperf = 1.0 - perf
        win_gap = 1.0 - win
        frontier = 0.6 * (4.0 * win * win_gap) + 0.4 * (win_gap * wave)
        novelty = 1.0 / np.sqrt(eps + 1.0)
        scores = 0.5 * unperf + frontier + 0.5 * novelty

        logits = scores / max(self.temperature, 1e-4)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        # Healthy uniform replay floor (35% of mass) prevents catastrophic forgetting
        min_p = self._fixed_min_prob if self._fixed_min_prob is not None else min(0.15, 0.35 / n)
        floor_mass = min(0.5, min_p * n)
        probs = (1.0 - floor_mass) * probs + (floor_mass / n)
        probs = np.clip(probs, 1e-6, None)
        probs /= probs.sum()

        choice = int(self.rng.choice(n, p=probs))
        idx = int(act[choice])

        # Adaptive lower-difficulty anchor: when a newly graduated higher-difficulty stage
        # has win_ema < anchor_win_threshold (e.g. 0%-win Veteran deadlock), mix 50% of a
        # healthy unlocked lower-difficulty version (preferring highest lower diff with
        # win_ema >= anchor_win_threshold, else falling back to the lowest unlocked diff)
        # so PPO keeps receiving positive victory gradients on the exact same map geometry.
        if self.anchor_win_threshold > 0.0 and float(self.win_ema[idx]) < self.anchor_win_threshold:
            cur_s = self.stages[idx]
            healthy_idx: Optional[int] = None
            healthy_diff = -1
            lowest_idx: Optional[int] = None
            lowest_diff = 999
            for j, cand in enumerate(self.stages):
                if not self.unlocked[j]:
                    continue
                if cand.level_idx == cur_s.level_idx and cand.level_mode == cur_s.level_mode:
                    if cand.level_difficulty < cur_s.level_difficulty:
                        if float(self.win_ema[j]) >= self.anchor_win_threshold and cand.level_difficulty > healthy_diff:
                            healthy_diff = cand.level_difficulty
                            healthy_idx = j
                        if cand.level_difficulty < lowest_diff:
                            lowest_diff = cand.level_difficulty
                            lowest_idx = j
            anchor_idx = healthy_idx if healthy_idx is not None else lowest_idx
            if anchor_idx is not None and float(self.rng.random()) < 0.50:
                idx = anchor_idx

        return idx, self.stages[idx]

    def record(self, stage_idx: int, victory: bool, perfect: bool, wave_frac: float) -> None:
        alpha = 0.15 if self.episodes[stage_idx] >= 5 else (1.0 / (self.episodes[stage_idx] + 1))
        self.episodes[stage_idx] += 1
        self.win_ema[stage_idx] = (1 - alpha) * self.win_ema[stage_idx] + alpha * float(victory)
        self.perfect_ema[stage_idx] = (1 - alpha) * self.perfect_ema[stage_idx] + alpha * float(perfect)
        self.wave_ema[stage_idx] = (1 - alpha) * self.wave_ema[stage_idx] + alpha * float(wave_frac)

    def maybe_unlock(self) -> Optional[Dict[str, Any]]:
        """Unlock the next difficulty/stage tier (or graduate individual stages independently)."""
        act = self._active_indices()
        if self.per_stage_graduation:
            stage_thresh = self.min_tier_stage_win if self.min_tier_stage_win > 0.0 else self.unlock_win_threshold
            graduated_descs: List[str] = []
            graduated_wins: List[float] = []
            for idx in act:
                i = int(idx)
                if int(self.episodes[i]) < self.min_episodes_per_stage:
                    continue
                if float(self.win_ema[i]) < stage_thresh:
                    continue
                cur_s = self.stages[i]
                # Find the lowest locked difficulty strictly higher than cur_s for the same (level, mode)
                next_j: Optional[int] = None
                next_diff = 999
                for j, cand in enumerate(self.stages):
                    if self.unlocked[j]:
                        continue
                    if cand.level_idx == cur_s.level_idx and cand.level_mode == cur_s.level_mode:
                        if cur_s.level_difficulty < cand.level_difficulty < next_diff:
                            next_diff = cand.level_difficulty
                            next_j = j
                if next_j is not None:
                    self.unlocked[next_j] = True
                    graduated_descs.append(
                        f"L{cur_s.level_idx:02d} d{cur_s.level_difficulty}->d{next_diff} ({self.win_ema[i]*100:.1f}%)"
                    )
                    graduated_wins.append(float(self.win_ema[i]))
            if not graduated_descs:
                return None
            old_active = len(act)
            self.tier_idx += len(graduated_descs)
            self.active_count = int(self.unlocked.sum())
            new_act = self._active_indices()
            return {
                "tier_idx": self.tier_idx,
                "old_active": old_active,
                "new_active": len(new_act),
                "difficulty_coverage": self.difficulty_coverage(),
                "active_win_ema": float(self.win_ema[act].mean()),
                "active_perfect_ema": float(self.perfect_ema[act].mean()),
                "newest_tier_min_win": float(min(graduated_wins)),
                "graduated_desc": ", ".join(graduated_descs),
            }

        if self.tier_idx + 1 >= len(self.tier_bounds):
            return None
        if int(self.episodes[act].min()) < self.min_episodes_per_stage:
            return None
        active_win = float(self.win_ema[act].mean())
        if active_win < self.unlock_win_threshold:
            return None

        # Prevent skipping over an unsolved newest tier just because earlier easy stages are at 100%
        prev_start = 0 if self.tier_idx == 0 else int(self.tier_bounds[self.tier_idx - 1])
        newest_tier_wins = self.win_ema[prev_start : self.active_count]
        newest_tier_min_win = float(newest_tier_wins.min())
        if self.min_tier_stage_win > 0.0:
            if newest_tier_min_win < self.min_tier_stage_win:
                return None
        elif float((newest_tier_wins >= 0.25).mean()) < 0.50:
            return None

        old_active = len(act)
        self.tier_idx += 1
        self.active_count = int(self.tier_bounds[self.tier_idx])
        self.unlocked[: self.active_count] = True
        new_act = self._active_indices()
        return {
            "tier_idx": self.tier_idx,
            "old_active": old_active,
            "new_active": len(new_act),
            "difficulty_coverage": self.difficulty_coverage(),
            "active_win_ema": active_win,
            "active_perfect_ema": float(self.perfect_ema[act].mean()),
            "newest_tier_min_win": newest_tier_min_win,
        }

    def summary(self) -> Dict[str, Any]:
        act = self._active_indices()
        return {
            "num_stages": self._num_unique_stages,
            "active_stages": len(act),
            "tier_idx": self.tier_idx,
            "num_tiers": len(self.tier_bounds),
            "difficulty_coverage": self.difficulty_coverage(),
            "mean_win_ema": float(self.win_ema[act].mean()),
            "mean_perfect_ema": float(self.perfect_ema[act].mean()),
            "mean_wave_ema": float(self.wave_ema[act].mean()),
            "global_win_ema": float(self.win_ema[act].mean() * self.difficulty_coverage()),
            "global_perfect_ema": float(self.perfect_ema[act].mean() * self.difficulty_coverage()),
            "total_episodes": int(self.episodes.sum()),
            "perfect_stages": int((self.perfect_ema[act] >= 0.8).sum()),
        }


def make_all_kr1_stages(
    levels: Optional[List[int]] = None,
    modes: Optional[List[int]] = None,
    difficulty: int = 3,
    hero: str = "hero_gerald",
    upgrade_level: int = 5,
) -> List[StageSpec]:
    levels = levels or list(range(1, 27))
    modes = modes or [1, 2, 3]
    out = []
    for lvl in levels:
        for mode in modes:
            h = None if (mode == 2 and lvl <= 9) else hero
            out.append(StageSpec(lvl, mode, difficulty, h, upgrade_level))
    return out


class ParallelKREnv:
    """Runs N independent Love2D headless workers concurrently using a thread pool (GIL-free I/O)."""

    def __init__(
        self,
        num_envs: int,
        curriculum: StageCurriculum,
        frame_skip: int = 30,
        max_steps: Optional[int] = None,
        leak_penalty: float = 2.0,
        base_seed: int = 1000,
    ) -> None:
        self.num_envs = num_envs
        self.curriculum = curriculum
        self.base_seed = base_seed
        self._episode_counter = 0

        self.envs = [
            KingdomRushEnv(
                frame_skip=frame_skip,
                max_steps=max_steps,
                leak_penalty=leak_penalty,
            )
            for _ in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)
        self._stage_indices = [0] * num_envs
        self._ep_returns = np.zeros(num_envs, dtype=np.float32)

    def _next_seed(self) -> int:
        self._episode_counter += 1
        return self.base_seed + self._episode_counter * 97

    def reset(self) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
        def _reset_one(i: int):
            s_idx, spec = self.curriculum.sample()
            self._stage_indices[i] = s_idx
            self._ep_returns[i] = 0.0
            return self.envs[i].reset(seed=self._next_seed(), options=spec.to_opts())

        results = list(self.pool.map(_reset_one, range(self.num_envs)))
        obs_list = [r[0] for r in results]
        infos = [r[1] for r in results]
        return self._stack_obs(obs_list), infos

    def step(
        self, actions: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        def _step_one(i: int):
            obs, rew, done, trunc, info = self.envs[i].step(actions[i])
            self._ep_returns[i] += rew
            terminal = done or trunc
            if terminal:
                info["episode_return"] = float(self._ep_returns[i])
                info["stage_idx"] = self._stage_indices[i]
                self.curriculum.record(
                    self._stage_indices[i],
                    victory=info["victory"],
                    perfect=info["perfect"],
                    wave_frac=info["wave_frac"],
                )
                # Auto-reset onto a freshly sampled curriculum stage
                s_idx, spec = self.curriculum.sample()
                self._stage_indices[i] = s_idx
                self._ep_returns[i] = 0.0
                obs, _ = self.envs[i].reset(seed=self._next_seed(), options=spec.to_opts())
            return obs, rew, terminal, info

        results = list(self.pool.map(_step_one, range(self.num_envs)))
        obs_batch = self._stack_obs([r[0] for r in results])
        rewards = np.asarray([r[1] for r in results], dtype=np.float32)
        dones = np.asarray([r[2] for r in results], dtype=np.bool_)
        infos = [r[3] for r in results]
        return obs_batch, rewards, dones, infos

    @staticmethod
    def _stack_obs(obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        for env in self.envs:
            env.close()
