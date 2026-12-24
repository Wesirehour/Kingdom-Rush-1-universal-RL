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
    """Prioritized Level Replay (PLR) sampler that focuses training on unsolved / low-perfect-rate stages."""

    def __init__(
        self,
        stages: List[StageSpec],
        temperature: float = 1.0,
        min_prob: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        assert len(stages) > 0
        self.stages = stages
        self.temperature = temperature
        # Guarantee healthy floor replay per stage so mastered stages are never forgotten
        self.min_prob = min_prob if min_prob is not None else min(0.15, 0.4 / len(stages))
        self.rng = np.random.default_rng(seed)

        # Rolling EMA stats per stage
        self.perfect_ema = np.zeros(len(stages), dtype=np.float64)
        self.win_ema = np.zeros(len(stages), dtype=np.float64)
        self.wave_ema = np.zeros(len(stages), dtype=np.float64)
        self.episodes = np.zeros(len(stages), dtype=np.int64)
        self._key_to_idx = {s.key: i for i, s in enumerate(stages)}

    def sample(self) -> Tuple[int, StageSpec]:
        # Higher priority for stages with low perfect-clear rate or low visit count
        unsolved = 1.0 - self.perfect_ema
        novelty = 1.0 / np.sqrt(self.episodes + 1.0)
        scores = unsolved + 0.5 * novelty
        logits = scores / max(self.temperature, 1e-4)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        probs = (1.0 - self.min_prob * len(self.stages)) * probs + self.min_prob
        probs = np.clip(probs, 1e-6, None)
        probs /= probs.sum()

        idx = int(self.rng.choice(len(self.stages), p=probs))
        return idx, self.stages[idx]

    def record(self, stage_idx: int, victory: bool, perfect: bool, wave_frac: float) -> None:
        alpha = 0.15 if self.episodes[stage_idx] >= 5 else (1.0 / (self.episodes[stage_idx] + 1))
        self.episodes[stage_idx] += 1
        self.win_ema[stage_idx] = (1 - alpha) * self.win_ema[stage_idx] + alpha * float(victory)
        self.perfect_ema[stage_idx] = (1 - alpha) * self.perfect_ema[stage_idx] + alpha * float(perfect)
        self.wave_ema[stage_idx] = (1 - alpha) * self.wave_ema[stage_idx] + alpha * float(wave_frac)

    def summary(self) -> Dict[str, Any]:
        return {
            "num_stages": len(self.stages),
            "mean_win_ema": float(self.win_ema.mean()),
            "mean_perfect_ema": float(self.perfect_ema.mean()),
            "mean_wave_ema": float(self.wave_ema.mean()),
            "total_episodes": int(self.episodes.sum()),
            "perfect_stages": int((self.perfect_ema >= 0.8).sum()),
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
        frame_skip: int = 15,
        max_steps: int = 2400,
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
