"""Evaluate a trained SpatialGraphPolicy across Kingdom Rush 1 stages (Campaign / Heroic / Iron Veteran)."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kr_ai.env import KingdomRushEnv
from kr_ai.model import SpatialGraphPolicy
from kr_ai.vec_env import make_all_kr1_stages

MODE_NAMES = {1: "Campaign", 2: "Heroic", 3: "Iron"}


def main():
    p = argparse.ArgumentParser(description="Evaluate Kingdom Rush 1 AI across stages")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    p.add_argument("--levels", type=str, default="1-26", help="Level range e.g. '1-4' or '1-26'")
    p.add_argument("--modes", type=str, default="1,2,3", help="Modes: 1=campaign, 2=heroic, 3=iron")
    p.add_argument("--difficulty", type=int, default=3, help="1=easy, 2=normal, 3=veteran")
    p.add_argument("--hero", type=str, default="hero_gerald")
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--frame-skip", type=int, default=None, help="Override frame_skip (defaults to checkpoint meta or 15)")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy argmax")
    p.add_argument("--out", type=str, default="eval_scorecard.json")
    args = p.parse_args()

    lo, hi = (int(x) for x in args.levels.split("-")) if "-" in args.levels else (int(args.levels), int(args.levels))
    levels = list(range(lo, hi + 1))
    modes = [int(x) for x in args.modes.split(",")]
    stages = make_all_kr1_stages(levels=levels, modes=modes, difficulty=args.difficulty, hero=args.hero)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else int(meta.get("hidden_dim", 128))
    num_layers = args.num_layers if args.num_layers is not None else int(meta.get("num_layers", 2))
    frame_skip = args.frame_skip if args.frame_skip is not None else int(meta.get("frame_skip", 15))
    debiased = bool(meta.get("debiased_slot_logits", False))

    policy = SpatialGraphPolicy(
        hidden_dim=hidden_dim,
        num_heads=4,
        num_layers=num_layers,
        debiased_slot_logits=debiased,
    ).to(device)
    policy.load_state_dict_compat(ckpt["model"], src_debiased=debiased)
    policy.eval()

    env = KingdomRushEnv(frame_skip=frame_skip)
    results = []
    wins = 0
    perfects = 0

    try:
        print(f"Evaluating {args.checkpoint} (frame_skip={frame_skip}, deterministic={not args.stochastic})")
        print(f"{'Stage':>6} {'Mode':<9} {'Result':<9} {'Lives':>7} {'Waves':>7} {'Gold':>6} {'Steps':>6}")
        print("-" * 58)
        for spec in stages:
            obs, info = env.reset(seed=777, options=spec.to_opts())
            done = False
            trunc = False
            while not (done or trunc):
                obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}
                with torch.no_grad():
                    act_t, _, _, _ = policy.get_action_and_value(obs_t, deterministic=(not args.stochastic))
                act = act_t[0].cpu().numpy()
                obs, _, done, trunc, info = env.step(act)

            status = "PERFECT" if info["perfect"] else ("WIN" if info["victory"] else "LOSS")
            if info["victory"]:
                wins += 1
            if info["perfect"]:
                perfects += 1
            print(
                f"Lvl {spec.level_idx:02d} {MODE_NAMES[spec.level_mode]:<9} {status:<9} "
                f"{info['lives']:2d}/{info['max_lives']:<2d}   {info['wave']:2d}/{info['wave_total']:<2d}   "
                f"{info['gold']:6d} {info['steps']:6d}",
                flush=True,
            )
            results.append({
                "level_idx": spec.level_idx,
                "mode": MODE_NAMES[spec.level_mode],
                "status": status,
                "lives": info["lives"],
                "max_lives": info["max_lives"],
                "wave": info["wave"],
                "wave_total": info["wave_total"],
                "steps": info["steps"],
            })
    finally:
        env.close()

    print("-" * 58)
    print(f"Summary: Wins = {wins}/{len(stages)} ({100*wins/len(stages):.1f}%), Perfect = {perfects}/{len(stages)} ({100*perfects/len(stages):.1f}%)")
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
