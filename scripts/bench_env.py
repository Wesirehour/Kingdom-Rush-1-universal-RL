"""End-to-end verification and multi-worker throughput benchmark for KingdomRushEnv."""

import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kr_ai.env import (
    KingdomRushEnv,
    OP_NOOP,
    OP_SET_RALLY,
    OP_CAST_RAIN,
    OP_CAST_REINFORCE,
    OP_MOVE_HERO,
    SLOT_OPS,
)
from kr_ai.vec_env import ParallelKREnv, StageCurriculum, make_all_kr1_stages


def sample_valid_action(obs, rng):
    """Sample a 100% legal factorized action (op, slot, wp) respecting hierarchical masks."""
    valid_ops = np.flatnonzero(obs["op_mask"])
    # Bias toward active actions over NO_OP for stress testing
    non_noop = valid_ops[valid_ops != OP_NOOP]
    if len(non_noop) > 0 and rng.random() < 0.7:
        op = int(rng.choice(non_noop))
    else:
        op = int(rng.choice(valid_ops))

    slot = 0
    wp = 0
    if op in SLOT_OPS:
        valid_slots = np.flatnonzero(obs["slot_mask"][op])
        slot = int(rng.choice(valid_slots)) if len(valid_slots) > 0 else 0
        if op == OP_SET_RALLY:
            valid_wps = np.flatnonzero(obs["rally_wp_mask"][slot])
            wp = int(rng.choice(valid_wps)) if len(valid_wps) > 0 else 0
    elif op == OP_CAST_RAIN:
        valid_wps = np.flatnonzero(obs["wp_mask"][0])
        wp = int(rng.choice(valid_wps)) if len(valid_wps) > 0 else 0
    elif op == OP_CAST_REINFORCE:
        valid_wps = np.flatnonzero(obs["wp_mask"][1])
        wp = int(rng.choice(valid_wps)) if len(valid_wps) > 0 else 0
    elif op == OP_MOVE_HERO:
        valid_wps = np.flatnonzero(obs["wp_mask"][2])
        wp = int(rng.choice(valid_wps)) if len(valid_wps) > 0 else 0

    return (op, slot, wp)


def main():
    rng = np.random.default_rng(42)

    print("=== 1. Single-Env Correctness Test (Lvl 1 Campaign Veteran + Lvl 9 Sunray + Lvl 1 Iron) ===")
    env = KingdomRushEnv(frame_skip=15)
    try:
        for lvl, mode, name in [(1, 1, "Lvl1 Campaign"), (9, 1, "Lvl9 Sunray"), (1, 3, "Lvl1 Iron"), (1, 2, "Lvl1 Heroic")]:
            obs, info = env.reset(seed=42, options={"level_idx": lvl, "level_mode": mode, "level_difficulty": 3})
            ok_cnt = 0
            total_rew = 0.0
            for _ in range(40):
                act = sample_valid_action(obs, rng)
                obs, rew, done, trunc, info = env.step(act)
                total_rew += rew
                if info["action_ok"]:
                    ok_cnt += 1
                if done or trunc:
                    break
            print(f"  {name:14s}: n_slots={int(obs['slot_valid'].sum()):2d}, n_wps={int(obs['wp_valid'].sum()):2d}, "
                  f"valid_actions={ok_cnt}/40, wave={info['wave']}/{info['wave_total']}, "
                  f"gold={info['gold']}, lives={info['lives']}/{info['max_lives']}, rew={total_rew:.2f}")
    finally:
        env.close()

    print("\n=== 2. 8-Worker Parallel Throughput Benchmark (All 26 Stages x 3 Modes Veteran) ===")
    stages = make_all_kr1_stages(levels=list(range(1, 27)), modes=[1, 2, 3], difficulty=3)
    curr = StageCurriculum(stages, seed=123)
    num_envs = 8
    vec = ParallelKREnv(num_envs=num_envs, curriculum=curr, frame_skip=15)
    try:
        obs, _ = vec.reset()
        t0 = time.perf_counter()
        n_iters = 200  # 200 * 8 = 1600 env steps = 24,000 game ticks = 800s game time
        for _ in range(n_iters):
            actions = np.zeros((num_envs, 3), dtype=np.int64)
            for i in range(num_envs):
                single_obs = {k: v[i] for k, v in obs.items()}
                actions[i] = sample_valid_action(single_obs, rng)
            obs, rewards, dones, infos = vec.step(actions)
        dt = time.perf_counter() - t0
        total_steps = n_iters * num_envs
        total_ticks = total_steps * 15
        game_secs = total_ticks / 30.0
        print(f"  {num_envs} workers ran {total_steps} env steps ({total_ticks} ticks = {game_secs:.0f}s game time) in {dt:.2f}s")
        print(f"  Throughput: {total_steps/dt:.1f} env_steps/s | {total_ticks/dt:.0f} ticks/s | {game_secs/dt:.1f}x REAL-TIME!")
    finally:
        vec.close()


if __name__ == "__main__":
    main()
