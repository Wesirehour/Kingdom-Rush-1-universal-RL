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
        default="campaign12",
        choices=["lvl1", "mvp", "campaign12", "main36", "breakthrough", "focus_12_14", "elite_ladder", "campaign", "all", "curriculum"],
        help=(
            "Stage preset: lvl1 (stage 1 vet), mvp (stages 1-4 vet), "
            "campaign12 (L1-12 vet progressive [6,6]), "
            "main36 (L1-12 Campaign + progressive Heroic & Iron Veteran [16,4,4,4,4,4] = 36 stages), "
            "breakthrough (L6,8-14 vet focused), "
            "focus_12_14 (compact 7-stage per-stage ladder: L8-12 vet + L13-14 independent Easy->Normal->Veteran), "
            "elite_ladder (L1-26 Easy->Normal->Veteran auto-retiring difficulty ladder), "
            "campaign (all 26 vet fine-grained progressive [6,6,2,2,2,2,2,2,2]), "
            "curriculum (all 78 vet fine-grained progressive), "
            "all (all 78 vet unlocked immediately)"
        ),
    )
    p.add_argument("--num-envs", type=int, default=8, help="Number of parallel headless Love2D workers")
    p.add_argument("--total-steps", type=int, default=800_000, help="Total environment decision steps")
    p.add_argument("--frame-skip", type=int, default=30, help="Game ticks per decision step (30 = 1.0s)")
    p.add_argument("--hidden-dim", type=int, default=128, help="Transformer hidden dimension")
    p.add_argument("--num-layers", type=int, default=2, help="Number of spatial graph interaction layers")
    p.add_argument("--num-steps", type=int, default=512, help="Rollout horizon per env per update")
    p.add_argument("--minibatch-size", type=int, default=256, help="PPO minibatch size")
    p.add_argument("--lr", type=float, default=3e-4, help="Initial AdamW learning rate")
    p.add_argument("--gamma", type=float, default=0.9985, help="Discount factor for long-horizon credit assignment")
    p.add_argument("--ent-coef", type=float, default=0.01, help="Initial entropy bonus coefficient")
    p.add_argument("--ent-coef-end", type=float, default=0.003, help="Final annealed entropy bonus coefficient")
    p.add_argument("--target-kl", type=float, default=0.025, help="Target KL divergence for PPO early stopping")
    p.add_argument("--leak-penalty", type=float, default=2.0, help="Normalized full-wipe leak penalty (constant across modes)")
    p.add_argument("--unlock-win", type=float, default=0.70, help="Active-pool win EMA threshold to unlock next tier")
    p.add_argument(
        "--min-tier-win",
        type=float,
        default=None,
        help="Minimum per-stage win EMA required before graduating/unlocking (default: 0.45 for focus_12_14, 0.0 otherwise)",
    )
    p.add_argument(
        "--anchor-win",
        type=float,
        default=None,
        help="If > 0, mix 50%% lower-difficulty anchor rollouts while a graduated stage has win_ema < anchor-win (default: 0.15 for focus_12_14/elite_ladder)",
    )
    p.add_argument("--hero", type=str, default="hero_gerald", help="Hero template name (e.g. hero_gerald, hero_elora, hero_ignus, hero_oni)")
    p.add_argument("--save-dir", type=str, default="checkpoints/run1", help="Checkpoint output directory")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume weights from")
    p.add_argument("--reset-critic", action="store_true", help="Re-initialize Critic value_head when resuming after reward/gamma changes")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def build_curriculum_plan(preset: str, hero: str):
    """Return (stages, tier_sizes) for the chosen preset."""
    if preset == "lvl1":
        return make_all_kr1_stages(levels=[1], modes=[1], difficulty=3, hero=hero), None
    if preset == "mvp":
        return make_all_kr1_stages(levels=[1, 2, 3, 4], modes=[1], difficulty=3, hero=hero), None
    if preset == "campaign12":
        stages = make_all_kr1_stages(levels=list(range(1, 13)), modes=[1], difficulty=3, hero=hero)
        return stages, [6, 6]
    if preset == "main36":
        # L1-12 Campaign + progressive Heroic & Iron Veteran (36 stages total).
        # Iron's native tower restrictions (B, AB, AM, BE, BM, ABM) force mastery of all 4 tower families!
        tiers = [
            make_all_kr1_stages(levels=list(range(1, 13)), modes=[1], difficulty=3, hero=hero)
            + make_all_kr1_stages(levels=[1, 2], modes=[2, 3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[3, 4], modes=[2, 3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[5, 6], modes=[2, 3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[7, 8], modes=[2, 3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[9, 10], modes=[2, 3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[11, 12], modes=[2, 3], difficulty=3, hero=hero),
        ]
        stages = [s for t in tiers for s in t]
        tier_sizes = [len(t) for t in tiers]
        return stages, tier_sizes
    if preset == "breakthrough":
        # Focused breakthrough pool: retain L6,8-11 (incl. fixed L9) while breaking L12/L13/L14 magic-resist walls
        stages = make_all_kr1_stages(levels=[6, 8, 9, 10, 11, 12, 13, 14], modes=[1], difficulty=3, hero=hero)
        return stages, None
    if preset == "focus_12_14":
        # Compact 7-stage per-stage 3-step graduation ladder: keep mastered L8-L12 Veteran (anti-forgetting)
        # while graduating L13 & L14 independently Easy -> Normal -> Veteran with healthy lower-diff anchoring.
        tiers = [
            make_all_kr1_stages(levels=[8, 9, 10, 11, 12], modes=[1], difficulty=3, hero=hero)
            + make_all_kr1_stages(levels=[13, 14], modes=[1], difficulty=1, hero=hero),
            make_all_kr1_stages(levels=[13, 14], modes=[1], difficulty=2, hero=hero),
            make_all_kr1_stages(levels=[13, 14], modes=[1], difficulty=3, hero=hero),
        ]
        stages = [s for t in tiers for s in t]
        tier_sizes = [len(t) for t in tiers]
        return stages, tier_sizes
    if preset == "elite_ladder":
        # Auto-retiring difficulty ladder (Easy -> Normal -> Veteran per elite block) to break 0%-win sparse-reward deadlocks!
        tiers = [
            make_all_kr1_stages(levels=list(range(1, 12)), modes=[1], difficulty=3, hero=hero)
            + make_all_kr1_stages(levels=[12, 13, 14], modes=[1], difficulty=1, hero=hero),
            make_all_kr1_stages(levels=[12, 13, 14], modes=[1], difficulty=2, hero=hero),
            make_all_kr1_stages(levels=[12, 13, 14], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[15, 16, 17, 18], modes=[1], difficulty=1, hero=hero),
            make_all_kr1_stages(levels=[15, 16, 17, 18], modes=[1], difficulty=2, hero=hero),
            make_all_kr1_stages(levels=[15, 16, 17, 18], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[19, 20, 21, 22], modes=[1], difficulty=1, hero=hero),
            make_all_kr1_stages(levels=[19, 20, 21, 22], modes=[1], difficulty=2, hero=hero),
            make_all_kr1_stages(levels=[19, 20, 21, 22], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[23, 24, 25, 26], modes=[1], difficulty=1, hero=hero),
            make_all_kr1_stages(levels=[23, 24, 25, 26], modes=[1], difficulty=2, hero=hero),
            make_all_kr1_stages(levels=[23, 24, 25, 26], modes=[1], difficulty=3, hero=hero),
        ]
        stages = [s for t in tiers for s in t]
        tier_sizes = [len(t) for t in tiers]
        return stages, tier_sizes
    if preset == "campaign":
        stages = make_all_kr1_stages(levels=list(range(1, 27)), modes=[1], difficulty=3, hero=hero)
        # Fine-grained +2 unlocking for Elite stages (L13-L26) prevents 0%-win overload
        return stages, [6, 6, 2, 2, 2, 2, 2, 2, 2]
    if preset == "curriculum":
        # Continuous fine-grained progressive unlock: Campaign (+2 Elite) -> Heroic -> Iron
        tiers = [
            make_all_kr1_stages(levels=list(range(1, 7)), modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(7, 13)), modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[13, 14], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[15, 16], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[17, 18], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[19, 20], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[21, 22], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[23, 24], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=[25, 26], modes=[1], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(1, 7)), modes=[2], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(7, 13)), modes=[2], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(13, 19)), modes=[2], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(19, 27)), modes=[2], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(1, 7)), modes=[3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(7, 13)), modes=[3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(13, 19)), modes=[3], difficulty=3, hero=hero),
            make_all_kr1_stages(levels=list(range(19, 27)), modes=[3], difficulty=3, hero=hero),
        ]
        stages = [s for t in tiers for s in t]
        tier_sizes = [len(t) for t in tiers]
        return stages, tier_sizes
    if preset == "all":
        return make_all_kr1_stages(levels=list(range(1, 27)), modes=[1, 2, 3], difficulty=3, hero=hero), None
    raise ValueError(f"Unknown preset: {preset}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using device: {device} | preset={args.preset} | envs={args.num_envs} | "
        f"frame_skip={args.frame_skip} | num_steps={args.num_steps} | hero={args.hero}",
        flush=True,
    )

    policy = SpatialGraphPolicy(
        hidden_dim=args.hidden_dim,
        num_heads=4,
        num_layers=args.num_layers,
        debiased_slot_logits=True,
    ).to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"SpatialGraphPolicy parameters: {n_params:,} (debiased_slot_logits=True)", flush=True)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        src_debiased = bool(ckpt.get("meta", {}).get("debiased_slot_logits", False))
        policy.load_state_dict_compat(ckpt["model"], src_debiased=src_debiased)
        if args.reset_critic:
            import math
            torch.nn.init.orthogonal_(policy.value_head[0].weight, gain=math.sqrt(2))
            torch.nn.init.zeros_(policy.value_head[0].bias)
            torch.nn.init.orthogonal_(policy.value_head[-1].weight, gain=1.0)
            torch.nn.init.zeros_(policy.value_head[-1].bias)
            print("Re-initialized Critic value_head (--reset-critic) for updated reward/gamma scale", flush=True)
        print(f"Loaded weights from {args.resume} (src_debiased={src_debiased})", flush=True)

    stages, tier_sizes = build_curriculum_plan(args.preset, args.hero)
    per_stage_grad = args.preset == "focus_12_14"
    min_tier_win = args.min_tier_win
    if min_tier_win is None:
        if per_stage_grad:
            min_tier_win = 0.45
        elif args.preset == "main36":
            min_tier_win = 0.25
        else:
            min_tier_win = 0.0
    anchor_win = args.anchor_win
    if anchor_win is None:
        anchor_win = 0.15 if args.preset in ("focus_12_14", "elite_ladder") else 0.0
    min_eps_per_stage = 15 if (per_stage_grad or min_tier_win > 0.0) else 12
    if per_stage_grad:
        tier_desc = (
            f"per-stage graduation tiers={tier_sizes}, stage_grad_win={min_tier_win:.2f}, "
            f"anchor_win={anchor_win:.2f}, min_eps={min_eps_per_stage}"
        )
    elif tier_sizes:
        tier_desc = (
            f"progressive tiers={tier_sizes}, unlock_win={args.unlock_win:.2f}, "
            f"min_tier_win={min_tier_win:.2f}, anchor_win={anchor_win:.2f}"
        )
    else:
        tier_desc = "all active"
    print(
        f"\n================ Preset {args.preset} ({len(stages)} stages, {tier_desc}, {args.total_steps:,} steps) ================",
        flush=True,
    )

    curr = StageCurriculum(
        stages,
        tier_sizes=tier_sizes,
        unlock_win_threshold=args.unlock_win,
        min_tier_stage_win=min_tier_win,
        per_stage_graduation=per_stage_grad,
        anchor_win_threshold=anchor_win,
        min_episodes_per_stage=min_eps_per_stage,
        seed=args.seed,
    )
    vec = ParallelKREnv(
        num_envs=args.num_envs,
        curriculum=curr,
        frame_skip=args.frame_skip,
        leak_penalty=args.leak_penalty,
        base_seed=args.seed * 100,
    )
    cfg = PPOConfig(
        total_timesteps=args.total_steps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        minibatch_size=args.minibatch_size,
        learning_rate=args.lr,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        target_kl=args.target_kl,
        save_dir=args.save_dir,
    )
    trainer = MaskablePPOTrainer(vec, policy, cfg)
    try:
        res = trainer.train()
        print(f"Finished {args.preset}: {res}", flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    main()
