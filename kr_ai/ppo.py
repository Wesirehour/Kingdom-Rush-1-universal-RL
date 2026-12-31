"""MaskablePPO trainer tailored for RTX 3050 Ti (4GB VRAM) + multi-stage PLR curriculum."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import KingdomRushEnv
from .model import SpatialGraphPolicy
from .vec_env import ParallelKREnv

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


@dataclass
class PPOConfig:
    total_timesteps: int = 1_000_000
    num_envs: int = 8
    num_steps: int = 512          # longer rollout horizon (8 * 512 = 4096 transitions/update)
    minibatch_size: int = 256     # 16 minibatches/epoch
    update_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.9985         # long-horizon discount (0.9985^1100 = 0.192 so Wave-20 victory reaches Wave 1)
    gae_lambda: float = 0.96
    clip_coef: float = 0.2
    target_kl: float = 0.025      # early-stop PPO epochs when approx_kl > 1.5 * target_kl
    ent_coef: float = 0.01        # starting entropy bonus to keep tower diversity healthy
    ent_coef_end: float = 0.003   # non-zero final floor to prevent Barracks/Tesla/Power exploration collapse
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    anneal_lr: bool = True
    save_dir: str = "checkpoints"
    save_every_updates: int = 15
    eval_every_updates: int = 15
    log_every_updates: int = 5
    use_amp: bool = True          # mixed precision FP16 on CUDA Tensor Cores


def _obs_to_torch(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(v)
        out[k] = t.to(device, non_blocking=True)
    return out


class MaskablePPOTrainer:
    """Clean, self-contained MaskablePPO trainer for our factorized SpatialGraphPolicy."""

    def __init__(
        self,
        vec_env: ParallelKREnv,
        policy: SpatialGraphPolicy,
        cfg: PPOConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.vec_env = vec_env
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = policy.to(self.device)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=cfg.learning_rate, eps=1e-5, weight_decay=1e-4)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and self.device.type == "cuda"))

        self.save_dir = Path(cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.save_dir / "tb")) if SummaryWriter is not None else None
        self.global_step = 0
        self.update_idx = 0
        self._eval_envs: List[KingdomRushEnv] = []
        self._eval_pool: Optional[ThreadPoolExecutor] = None

    def _run_greedy_eval(self, max_stages: int = 12) -> Dict[str, float]:
        """Run batched parallel deterministic greedy evaluation across active curriculum stages."""
        stages = self.vec_env.curriculum.active_stages
        if len(stages) > max_stages:
            idxs = np.linspace(0, len(stages) - 1, max_stages, dtype=int)
            eval_stages = [stages[i] for i in idxs]
        else:
            eval_stages = list(stages)

        n_workers = min(4, len(eval_stages), max(1, self.cfg.num_envs))
        if len(self._eval_envs) < n_workers:
            fskip = self.vec_env.envs[0].frame_skip
            for _ in range(n_workers - len(self._eval_envs)):
                self._eval_envs.append(KingdomRushEnv(frame_skip=fskip))
        if self._eval_pool is None:
            self._eval_pool = ThreadPoolExecutor(max_workers=n_workers)

        self.policy.eval()
        wins = 0
        perfects = 0
        lives_fracs: List[float] = []

        # Process eval_stages in parallel batches with single batched GPU forward pass per step
        for b_start in range(0, len(eval_stages), n_workers):
            chunk = eval_stages[b_start : b_start + n_workers]
            k = len(chunk)
            resets = list(
                self._eval_pool.map(
                    lambda idx: self._eval_envs[idx].reset(seed=777, options=chunk[idx].to_opts()),
                    range(k),
                )
            )
            obs_list = [r[0] for r in resets]
            active = list(range(k))

            while active:
                obs_batch = {
                    key: torch.from_numpy(np.stack([obs_list[i][key] for i in active], axis=0)).to(self.device)
                    for key in obs_list[0].keys()
                }
                with torch.no_grad():
                    act_t, _, _, _ = self.policy.get_action_and_value(obs_batch, deterministic=True)
                acts = act_t.cpu().numpy()

                step_res = list(
                    self._eval_pool.map(
                        lambda pair: self._eval_envs[pair[0]].step(pair[1]),
                        zip(active, acts),
                    )
                )
                next_active = []
                for idx, (n_obs, _, done, trunc, info) in zip(active, step_res):
                    obs_list[idx] = n_obs
                    if done or trunc:
                        wins += int(info["victory"])
                        perfects += int(info["perfect"])
                        lives_fracs.append(info["lives"] / max(1, info["max_lives"]))
                    else:
                        next_active.append(idx)
                active = next_active

        n = max(1, len(eval_stages))
        return {
            "eval_win": wins / n,
            "eval_perfect": perfects / n,
            "eval_lives_frac": float(np.mean(lives_fracs)),
            "eval_active_stages": len(stages),
            "eval_num_evaluated": len(eval_stages),
        }

    def save_checkpoint(self, name: str = "latest.pt") -> Path:
        path = self.save_dir / name
        tmp_path = path.with_suffix(".pt.tmp")
        torch.save({
            "model": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "update_idx": self.update_idx,
            "meta": {
                "frame_skip": self.vec_env.envs[0].frame_skip,
                "hidden_dim": self.policy.hidden_dim,
                "num_heads": self.policy.num_heads,
                "num_layers": len(self.policy.wp_self_layers),
                "debiased_slot_logits": bool(getattr(self.policy, "debiased_slot_logits", False)),
            },
            "curriculum": {
                "perfect_ema": self.vec_env.curriculum.perfect_ema,
                "win_ema": self.vec_env.curriculum.win_ema,
                "wave_ema": self.vec_env.curriculum.wave_ema,
                "episodes": self.vec_env.curriculum.episodes,
                "active_count": self.vec_env.curriculum.active_count,
                "tier_idx": self.vec_env.curriculum.tier_idx,
                "unlocked": self.vec_env.curriculum.unlocked,
            },
        }, tmp_path)
        os.replace(tmp_path, path)
        return path

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict_compat(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.update_idx = int(ckpt.get("update_idx", 0))

    def train(self) -> Dict[str, float]:
        cfg = self.cfg
        batch_size = cfg.num_envs * cfg.num_steps
        num_updates = max(1, cfg.total_timesteps // batch_size)

        obs_np, _ = self.vec_env.reset()

        # Preallocate rollout storage on CPU (keeps GPU VRAM tiny!)
        obs_buf: Dict[str, np.ndarray] = {
            k: np.zeros((cfg.num_steps, *v.shape), dtype=v.dtype)
            for k, v in obs_np.items()
        }
        actions_buf = np.zeros((cfg.num_steps, cfg.num_envs, 3), dtype=np.int64)
        logprobs_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
        rewards_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
        dones_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
        values_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)

        recent_returns: List[float] = []
        recent_wins: List[float] = []
        recent_perfects: List[float] = []
        recent_waves: List[float] = []

        t_start = time.perf_counter()
        best_eval_score = -1.0
        best_plr_win = -1.0
        best_vet_score = -1.0
        best_vet_plr_win = -1.0

        try:
            for update in range(1, num_updates + 1):
                self.update_idx += 1
                prog = (update - 1) / max(1, num_updates)
                if cfg.anneal_lr:
                    frac = max(0.10, 1.0 - 0.90 * prog)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = cfg.learning_rate * frac
                cur_ent_coef = cfg.ent_coef + (cfg.ent_coef_end - cfg.ent_coef) * prog

                # --- 1. Rollout collection ---
                self.policy.eval()
                for step in range(cfg.num_steps):
                    for k in obs_buf:
                        obs_buf[k][step] = obs_np[k]

                    with torch.no_grad():
                        obs_t = _obs_to_torch(obs_np, self.device)
                        act_t, logp_t, _, val_t = self.policy.get_action_and_value(obs_t)

                    act_np = act_t.cpu().numpy()
                    actions_buf[step] = act_np
                    logprobs_buf[step] = logp_t.cpu().numpy()
                    values_buf[step] = val_t.cpu().numpy()

                    obs_np, rews, dones, infos = self.vec_env.step(act_np)
                    rewards_buf[step] = rews
                    dones_buf[step] = dones.astype(np.float32)
                    self.global_step += cfg.num_envs

                    for i, d in enumerate(dones):
                        if d:
                            recent_returns.append(infos[i].get("episode_return", 0.0))
                            recent_wins.append(1.0 if infos[i].get("victory") else 0.0)
                            recent_perfects.append(1.0 if infos[i].get("perfect") else 0.0)
                            recent_waves.append(float(infos[i].get("wave_frac", 0.0)))

                # Keep rolling window of last 100 completed episodes
                if len(recent_returns) > 100:
                    recent_returns = recent_returns[-100:]
                    recent_wins = recent_wins[-100:]
                    recent_perfects = recent_perfects[-100:]
                    recent_waves = recent_waves[-100:]

                # --- 2. GAE Advantage Computation ---
                with torch.no_grad():
                    next_val = self.policy.get_value(_obs_to_torch(obs_np, self.device)).cpu().numpy()

                advantages = np.zeros_like(rewards_buf)
                last_gae = np.zeros(cfg.num_envs, dtype=np.float32)
                for t in reversed(range(cfg.num_steps)):
                    next_nonterminal = 1.0 - dones_buf[t]
                    next_values = next_val if t == cfg.num_steps - 1 else values_buf[t + 1]
                    delta = rewards_buf[t] + cfg.gamma * next_values * next_nonterminal - values_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + values_buf

                # --- 3. PPO Minibatch Optimization with KL Early Stopping ---
                b_obs = {k: v.reshape(batch_size, *v.shape[2:]) for k, v in obs_buf.items()}
                b_actions = actions_buf.reshape(batch_size, 3)
                b_logprobs = logprobs_buf.reshape(batch_size)
                b_advantages = advantages.reshape(batch_size)
                b_returns = returns.reshape(batch_size)

                self.policy.train()
                inds = np.arange(batch_size)
                pg_losses, v_losses, ent_losses, approx_kls = [], [], [], []
                early_stopped = False

                for _ in range(cfg.update_epochs):
                    np.random.shuffle(inds)
                    epoch_kls = []
                    for start in range(0, batch_size, cfg.minibatch_size):
                        mb = inds[start : start + cfg.minibatch_size]
                        mb_obs = _obs_to_torch({k: v[mb] for k, v in b_obs.items()}, self.device)
                        mb_act = torch.from_numpy(b_actions[mb]).to(self.device)
                        mb_old_logp = torch.from_numpy(b_logprobs[mb]).to(self.device)
                        mb_adv = torch.from_numpy(b_advantages[mb]).to(self.device)
                        mb_ret = torch.from_numpy(b_returns[mb]).to(self.device)

                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        with torch.amp.autocast("cuda", enabled=(cfg.use_amp and self.device.type == "cuda")):
                            _, new_logp, entropy, new_val = self.policy.get_action_and_value(mb_obs, action=mb_act)
                            new_val = new_val.float()
                            log_ratio = (new_logp - mb_old_logp).clamp(-10.0, 10.0)
                            ratio = log_ratio.exp()

                            pg_loss1 = -mb_adv * ratio
                            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                            v_loss = F.smooth_l1_loss(new_val, mb_ret, beta=1.0)
                            ent_loss = entropy.mean()

                            loss = pg_loss + cfg.vf_coef * v_loss - cur_ent_coef * ent_loss

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        # Pre-step KL circuit breaker: abort BEFORE applying a catastrophic update!
                        if cfg.target_kl > 0 and approx_kl > 2.5 * cfg.target_kl:
                            approx_kls.append(approx_kl)
                            early_stopped = True
                            break

                        self.optimizer.zero_grad(set_to_none=True)
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()

                        pg_losses.append(pg_loss.item())
                        v_losses.append(v_loss.item())
                        ent_losses.append(ent_loss.item())
                        approx_kls.append(approx_kl)
                        epoch_kls.append(approx_kl)

                    if early_stopped or (cfg.target_kl > 0 and epoch_kls and np.mean(epoch_kls) > 1.5 * cfg.target_kl):
                        break

                # Check progressive frontier / difficulty-ladder / per-stage graduation after rollout + update
                unlock_info = self.vec_env.curriculum.maybe_unlock()
                if unlock_info is not None:
                    old_tier = unlock_info["tier_idx"]
                    self.save_checkpoint(f"tier{old_tier}_mastered.pt")
                    if "graduated_desc" in unlock_info:
                        print(
                            f"  *** [STAGE GRADUATION @ Step {self.global_step} | {unlock_info['graduated_desc']}] "
                            f"cov={unlock_info['difficulty_coverage']*100:.1f}%, pool win={unlock_info['active_win_ema']*100:.1f}% "
                            f"perf={unlock_info['active_perfect_ema']*100:.1f}% ***",
                            flush=True,
                        )
                    else:
                        print(
                            f"  *** [CURRICULUM UNLOCK @ Step {self.global_step} | Tier {old_tier}/{len(self.vec_env.curriculum.tier_bounds)}] "
                            f"Active stages: {unlock_info['old_active']} -> {unlock_info['new_active']}/{self.vec_env.curriculum._num_unique_stages} "
                            f"(cov={unlock_info['difficulty_coverage']*100:.1f}%, prev win={unlock_info['active_win_ema']*100:.1f}% "
                            f"min_tier_win={unlock_info.get('newest_tier_min_win', 0.0)*100:.1f}% perf={unlock_info['active_perfect_ema']*100:.1f}%) ***",
                            flush=True,
                        )

                if update % cfg.log_every_updates == 0 or update == num_updates:
                    elapsed = time.perf_counter() - t_start
                    sps = self.global_step / max(elapsed, 1e-6)
                    win_r = float(np.mean(recent_wins)) if recent_wins else 0.0
                    perf_r = float(np.mean(recent_perfects)) if recent_perfects else 0.0
                    ret_m = float(np.mean(recent_returns)) if recent_returns else 0.0
                    wave_m = float(np.mean(recent_waves)) if recent_waves else 0.0
                    csum = self.vec_env.curriculum.summary()
                    print(
                        f"[Upd {update:4d}/{num_updates} | Step {self.global_step:8d} | {sps:5.0f} sps | act={csum['active_stages']:2d}/{csum['num_stages']:2d}] "
                        f"ret={ret_m:6.2f} win={win_r*100:5.1f}% perf={perf_r*100:5.1f}% wave={wave_m*100:5.1f}% | "
                        f"pg={np.mean(pg_losses):+.4f} vf={np.mean(v_losses):.3f} ent={np.mean(ent_losses):.3f}({cur_ent_coef:.4f}) kl={np.mean(approx_kls):.4f} | "
                        f"PLR_win={csum['mean_win_ema']*100:4.1f}% PLR_perf={csum['mean_perfect_ema']*100:4.1f}%",
                        flush=True,
                    )
                    if self.writer is not None:
                        self.writer.add_scalar("charts/mean_return", ret_m, self.global_step)
                        self.writer.add_scalar("charts/win_rate", win_r, self.global_step)
                        self.writer.add_scalar("charts/perfect_rate", perf_r, self.global_step)
                        self.writer.add_scalar("charts/wave_progress", wave_m, self.global_step)
                        self.writer.add_scalar("charts/sps", sps, self.global_step)
                        self.writer.add_scalar("losses/pg_loss", float(np.mean(pg_losses)), self.global_step)
                        self.writer.add_scalar("losses/value_loss", float(np.mean(v_losses)), self.global_step)
                        self.writer.add_scalar("losses/entropy", float(np.mean(ent_losses)), self.global_step)
                        self.writer.add_scalar("losses/ent_coef", cur_ent_coef, self.global_step)
                        self.writer.add_scalar("losses/approx_kl", float(np.mean(approx_kls)), self.global_step)
                        self.writer.add_scalar("plr/active_stages", csum["active_stages"], self.global_step)
                        self.writer.add_scalar("plr/perfect_stages", csum["perfect_stages"], self.global_step)
                        self.writer.add_scalar("plr/mean_win_ema", csum["mean_win_ema"], self.global_step)
                        self.writer.add_scalar("plr/mean_perfect_ema", csum["mean_perfect_ema"], self.global_step)
                        self.writer.add_scalar("plr/global_win_ema", csum["global_win_ema"], self.global_step)

                should_eval = (
                    cfg.eval_every_updates > 0
                    and (update % cfg.eval_every_updates == 0 or update == num_updates)
                ) or (unlock_info is not None)
                if should_eval:
                    ev = self._run_greedy_eval()
                    csum = self.vec_env.curriculum.summary()
                    raw_eval_score = 0.50 * ev["eval_perfect"] + 0.35 * ev["eval_win"] + 0.15 * ev["eval_lives_frac"]
                    # Weight by difficulty-scaled curriculum coverage (Veteran > Normal > Easy)
                    global_eval_score = csum["difficulty_coverage"] * raw_eval_score
                    plr_gwin = csum["global_win_ema"]
                    print(
                        f"  >>> [GREEDY EVAL @ Step {self.global_step} | {ev['eval_num_evaluated']}/{ev['eval_active_stages']} active stages] "
                        f"win={ev['eval_win']*100:5.1f}% perf={ev['eval_perfect']*100:5.1f}% lives={ev['eval_lives_frac']*100:5.1f}% "
                        f"(score={global_eval_score:.3f})",
                        flush=True,
                    )
                    if self.writer is not None:
                        self.writer.add_scalar("eval/win_rate", ev["eval_win"], self.global_step)
                        self.writer.add_scalar("eval/perfect_rate", ev["eval_perfect"], self.global_step)
                        self.writer.add_scalar("eval/lives_frac", ev["eval_lives_frac"], self.global_step)
                        self.writer.add_scalar("eval/global_score", global_eval_score, self.global_step)
                    improved = (global_eval_score > best_eval_score + 1e-6) or (
                        abs(global_eval_score - best_eval_score) <= 1e-6 and plr_gwin > best_plr_win + 1e-4
                    )
                    if improved:
                        best_eval_score = global_eval_score
                        best_plr_win = plr_gwin
                        self.save_checkpoint("best.pt")
                    if csum["difficulty_coverage"] >= 0.9999:
                        vet_improved = (raw_eval_score > best_vet_score + 1e-6) or (
                            abs(raw_eval_score - best_vet_score) <= 1e-6 and plr_gwin > best_vet_plr_win + 1e-4
                        )
                        if vet_improved:
                            best_vet_score = raw_eval_score
                            best_vet_plr_win = plr_gwin
                            self.save_checkpoint("best_vet.pt")
                            print(
                                f"    *** Saved best_vet.pt (100% Veteran win={ev['eval_win']*100:.1f}% "
                                f"perf={ev['eval_perfect']*100:.1f}% score={raw_eval_score:.3f}) ***",
                                flush=True,
                            )

                if update % cfg.save_every_updates == 0 or update == num_updates:
                    self.save_checkpoint("latest.pt")
        finally:
            if self._eval_pool is not None:
                self._eval_pool.shutdown(wait=False)
                self._eval_pool = None
            for ev_env in self._eval_envs:
                ev_env.close()
            self._eval_envs.clear()

        return {
            "global_step": self.global_step,
            "win_rate": float(np.mean(recent_wins)) if recent_wins else 0.0,
            "perfect_rate": float(np.mean(recent_perfects)) if recent_perfects else 0.0,
            "mean_return": float(np.mean(recent_returns)) if recent_returns else 0.0,
        }
