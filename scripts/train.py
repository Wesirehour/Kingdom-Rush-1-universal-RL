"""Main training script for the Universal Kingdom Rush 1 Spatial-Graph MaskablePPO Agent."""

import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kr_ai.model import SpatialGraphPolicy
from kr_ai.ppo import MaskablePPOTrainer, PPOConfig
from kr_ai.vec_env import ParallelKREnv, StageCurriculum, make_all_kr1_stages


def parse_args():
    p = argparse.ArgumentParser(description="Train universal Kingdom Rush 1 MaskablePPO agent")
    p.add_argument(
        "--preset",
        type=str,
        default="mvp",
        choices=["lvl1", "mvp", "campaign", "all", "curriculum"],
        help="Stage preset: lvl1 (stage 1 vet), mvp (stages 1-4 vet), campaign (all 26 vet), all (all 78 vet), curriculum (3-phase auto)",
    )
    p.add_argument("--num-envs", type=int, default=8, help="Number of parallel headless Love2D workers")
    p.add_argument("--total-steps", type=int, default=500_000, help="Total environment decision steps")
    p.add_argument("--frame-skip", type=int, default=15, help="Game ticks per decision step (15 = 0.5s)")
    p.add_argument("--hidden-dim", type=int, default=128, help="Transformer hidden dimension")
    p.add_argument("--num-layers", type=int, default=2, help="Number of spatial graph interaction layers")
    p.add_argument("--num-steps", type=int, default=256, help="Rollout horizon per env per update")
    p.add_argument("--lr", type=float, default=3e-4, help="Initial AdamW learning rate")
    p.add_argument("--ent-coef", type=float, default=0.005, help="Initial entropy bonus coefficient (anneals to 0.0005)")
    p.add_argument("--target-kl", type=float, default=0.025, help="Target KL divergence for PPO early stopping")
    p.add_argument("--hero", type=str, default="hero_gerald", help="Hero template name (e.g. hero_gerald, hero_elora, hero_ignus, hero_oni)")
    p.add_argument("--save-dir", type=str, default="checkpoints/run1", help="Checkpoint output directory")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume weights from")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def build_stages(preset: str, hero: str):
    if preset == "lvl1":
        return make_all_kr1_stages(levels=[1], modes=[1], difficulty=3, hero=hero)
    if preset == "mvp":
        return make_all_kr1_stages(levels=[1, 2, 3, 4], modes=[1], difficulty=3, hero=hero)
    if preset == "campaign":
        return make_all_kr1_stages(levels=list(range(1, 27)), modes=[1], difficulty=3, hero=hero)
    if preset == "all":
        return make_all_kr1_stages(levels=list(range(1, 27)), modes=[1, 2, 3], difficulty=3, hero=hero)
    raise ValueError(f"Unknown preset: {preset}")


def run_phase(name: str, stages, args, policy: SpatialGraphPolicy, steps: int, save_subdir: str, leak_penalty: float):
    print(f"\n================ {name} ({len(stages)} stages, {steps:,} steps) ================", flush=True)
    curr = StageCurriculum(stages, seed=args.seed)
    vec = ParallelKREnv(
        num_envs=args.num_envs,
        curriculum=curr,
        frame_skip=args.frame_skip,
        leak_penalty=leak_penalty,
        base_seed=args.seed * 100,
    )
    cfg = PPOConfig(
        total_timesteps=steps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        minibatch_size=128,
        learning_rate=args.lr,
        ent_coef=args.ent_coef,
        target_kl=args.target_kl,
        save_dir=save_subdir,
    )
    trainer = MaskablePPOTrainer(vec, policy, cfg)
    try:
        res = trainer.train()
        print(f"Finished {name}: {res}", flush=True)
    finally:
        vec.close()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | preset={args.preset} | envs={args.num_envs} | hero={args.hero}", flush=True)

    policy = SpatialGraphPolicy(hidden_dim=args.hidden_dim, num_heads=4, num_layers=args.num_layers).to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"SpatialGraphPolicy parameters: {n_params:,}", flush=True)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model"])
        print(f"Loaded weights from {args.resume}", flush=True)

    if args.preset == "curriculum":
        # 3-phase progressive curriculum toward 78/78 Veteran Perfect Clear
        p1_steps = max(100_000, int(args.total_steps * 0.20))
        p2_steps = max(200_000, int(args.total_steps * 0.35))
        p3_steps = max(300_000, args.total_steps - p1_steps - p2_steps)

        run_phase(
            "Phase 1: Core Campaign Foundations (Lvl 1-6 Normal/Vet)",
            make_all_kr1_stages(levels=list(range(1, 7)), modes=[1], difficulty=2, hero=args.hero)
            + make_all_kr1_stages(levels=list(range(1, 7)), modes=[1], difficulty=3, hero=args.hero),
            args, policy, p1_steps, f"{args.save_dir}/phase1", leak_penalty=1.5,
        )
        run_phase(
            "Phase 2: All 26 Campaign + Elite Stages (Veteran)",
            make_all_kr1_stages(levels=list(range(1, 27)), modes=[1], difficulty=3, hero=args.hero),
            args, policy, p2_steps, f"{args.save_dir}/phase2", leak_penalty=2.5,
        )
        run_phase(
            "Phase 3: Full 78 Stages (Campaign + Heroic + Iron Veteran)",
            make_all_kr1_stages(levels=list(range(1, 27)), modes=[1, 2, 3], difficulty=3, hero=args.hero),
            args, policy, p3_steps, f"{args.save_dir}/phase3", leak_penalty=4.0,
        )
    else:
        stages = build_stages(args.preset, args.hero)
        run_phase(f"Preset {args.preset}", stages, args, policy, args.total_steps, args.save_dir, leak_penalty=2.5)


if __name__ == "__main__":
    main()
