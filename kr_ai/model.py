"""Map-agnostic Spatial-Bias Cross-Attention + Pointer Network for Kingdom Rush 1."""

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import (
    GLOBAL_DIM,
    SLOT_DIM,
    WP_DIM,
    GEOM_DIM,
    NUM_OPS,
    MAX_SLOTS,
    MAX_WPS,
    OP_SET_RALLY,
    OP_CAST_RAIN,
    OP_CAST_REINFORCE,
    OP_MOVE_HERO,
    SLOT_OPS,
    WP_OPS,
)

# Precomputed lookup tables for Joint (Non-Slot-5 + Slot x 11) Action Space
_SLOT_OP_FLAG = [1 if i in SLOT_OPS else 0 for i in range(NUM_OPS)]
_WP_OP_FLAG = [1 if i in WP_OPS else 0 for i in range(NUM_OPS)]
_NON_SLOT_OPS = [i for i in range(NUM_OPS) if i not in SLOT_OPS]  # [0, 1, 13, 14, 15]
_SLOT_OPS_LIST = [i for i in range(NUM_OPS) if i in SLOT_OPS]     # [2, 3, ..., 12]
_NUM_NON_SLOT = len(_NON_SLOT_OPS)  # 5
_NUM_SLOT_OPS = len(_SLOT_OPS_LIST)  # 11
_OP_TO_NON_SLOT_IDX = [_NON_SLOT_OPS.index(i) if i in _NON_SLOT_OPS else -1 for i in range(NUM_OPS)]
_OP_TO_SLOT_OP_IDX = [_SLOT_OPS_LIST.index(i) if i in _SLOT_OPS_LIST else -1 for i in range(NUM_OPS)]


class SpatialCrossAttention(nn.Module):
    """Multi-head attention supporting an additive per-head spatial geometry bias [B, H, Q, K]."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_valid: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Lq, D = q.shape
        Lk = kv.shape[1]
        H = self.num_heads

        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)

        Q = self.q_proj(qn).view(B, Lq, H, self.head_dim).transpose(1, 2)  # [B, H, Lq, hd]
        K = self.k_proj(kvn).view(B, Lk, H, self.head_dim).transpose(1, 2)  # [B, H, Lk, hd]
        V = self.v_proj(kvn).view(B, Lk, H, self.head_dim).transpose(1, 2)  # [B, H, Lk, hd]

        logits = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, H, Lq, Lk]
        if attn_bias is not None:
            logits = logits + attn_bias

        # Mask invalid keys in fp32 for numerical stability under FP16 AMP
        mask = kv_valid[:, None, None, :]  # [B, 1, 1, Lk]
        logits_f32 = logits.float().masked_fill(~mask, -1e9)
        attn = F.softmax(logits_f32, dim=-1).to(V.dtype)
        attn = attn * mask.to(V.dtype)

        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Lq, D)
        x = q + self.out_proj(out)
        x = x + self.ffn(x)
        return x


def _masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    """Create a numerically safe FP32 masked Categorical distribution (safe under FP16 AMP)."""
    logits_f32 = logits.float()
    has_any = mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(has_any, mask, torch.zeros_like(mask).index_fill(-1, torch.tensor(0, device=mask.device), True))
    masked_logits = logits_f32.masked_fill(~safe_mask, -1e8)
    return torch.distributions.Categorical(logits=masked_logits)


class SpatialGraphPolicy(nn.Module):
    """Universal Map-Agnostic Actor-Critic using Spatial-Biased Entity Attention + Pointer Heads."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        debiased_slot_logits: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.debiased_slot_logits = debiased_slot_logits

        self.global_enc = nn.Sequential(
            nn.Linear(GLOBAL_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.slot_enc = nn.Sequential(
            nn.Linear(SLOT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.wp_enc = nn.Sequential(
            nn.Linear(WP_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Spatial geometry edge bias per attention head: [B, S, W, 4] -> [B, H, S, W]
        self.geom_bias = nn.Sequential(
            nn.Linear(GEOM_DIM, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_heads),
        )

        # Stacked spatial graph layers
        self.wp_self_layers = nn.ModuleList([SpatialCrossAttention(hidden_dim, num_heads) for _ in range(num_layers)])
        self.slot_from_wp_layers = nn.ModuleList([SpatialCrossAttention(hidden_dim, num_heads) for _ in range(num_layers)])
        self.wp_from_slot_layers = nn.ModuleList([SpatialCrossAttention(hidden_dim, num_heads) for _ in range(num_layers)])
        self.slot_self_layers = nn.ModuleList([SpatialCrossAttention(hidden_dim, num_heads) for _ in range(num_layers)])

        # Global fusion layer
        self.global_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Joint (Global-5 + Per-Slot x 11) Primary Action Heads + Waypoint Pointer Head
        self.global_op_head = nn.Linear(hidden_dim, _NUM_NON_SLOT)
        self.global_slot_op_bias = nn.Linear(hidden_dim, _NUM_SLOT_OPS)
        self.slot_op_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, _NUM_SLOT_OPS),
        )
        self.op_embed = nn.Embedding(NUM_OPS, hidden_dim)

        self.wp_ptr_q = nn.Linear(hidden_dim, hidden_dim)
        self.wp_ptr_k = nn.Linear(hidden_dim, hidden_dim)

        # Critic Head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.register_buffer("slot_op_flag", torch.tensor(_SLOT_OP_FLAG, dtype=torch.bool))
        self.register_buffer("wp_op_flag", torch.tensor(_WP_OP_FLAG, dtype=torch.bool))
        self.register_buffer("non_slot_ops", torch.tensor(_NON_SLOT_OPS, dtype=torch.long))
        self.register_buffer("slot_ops_list", torch.tensor(_SLOT_OPS_LIST, dtype=torch.long))
        self.register_buffer("op_to_non_slot_idx", torch.tensor(_OP_TO_NON_SLOT_IDX, dtype=torch.long))
        self.register_buffer("op_to_slot_op_idx", torch.tensor(_OP_TO_SLOT_OP_IDX, dtype=torch.long))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.global_op_head.weight, gain=0.01)
        nn.init.orthogonal_(self.global_slot_op_bias.weight, gain=0.01)
        nn.init.orthogonal_(self.slot_op_head[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)

    def load_state_dict_compat(
        self,
        state_dict: Dict[str, torch.Tensor],
        src_debiased: Optional[bool] = None,
    ) -> None:
        """Load v2 checkpoints or semi-transfer v1 checkpoints (zero-init new inputs + map old op_head)."""
        cur = self.state_dict()
        adapted = dict(cur)
        expanded_keys = []
        notes = []

        # Semi-transfer legacy v1 op_head [16, D] -> global_op_head [5, D] + global_slot_op_bias [11, D]
        if "op_head.weight" in state_dict and "global_op_head.weight" not in state_dict:
            old_w = state_dict["op_head.weight"]
            old_b = state_dict["op_head.bias"]
            ns_idx = torch.tensor(_NON_SLOT_OPS, dtype=torch.long, device=old_w.device)
            so_idx = torch.tensor(_SLOT_OPS_LIST, dtype=torch.long, device=old_w.device)
            adapted["global_op_head.weight"] = old_w[ns_idx].to(cur["global_op_head.weight"].device, dtype=cur["global_op_head.weight"].dtype)
            adapted["global_op_head.bias"] = old_b[ns_idx].to(cur["global_op_head.bias"].device, dtype=cur["global_op_head.bias"].dtype)
            adapted["global_slot_op_bias.weight"] = old_w[so_idx].to(cur["global_slot_op_bias.weight"].device, dtype=cur["global_slot_op_bias.weight"].dtype)
            adapted["global_slot_op_bias.bias"] = old_b[so_idx].to(cur["global_slot_op_bias.bias"].device, dtype=cur["global_slot_op_bias.bias"].dtype)
            notes.append("semi-transferred v1 op_head -> Joint Slot-Op head (fresh slot_op_head)")

        for k, v in state_dict.items():
            if k not in cur:
                continue
            if v.shape != cur[k].shape and v.ndim == 2 and cur[k].ndim == 2:
                if v.shape[0] == cur[k].shape[0] and v.shape[1] < cur[k].shape[1]:
                    new_w = torch.zeros_like(cur[k])
                    new_w[:, : v.shape[1]] = v.to(new_w.device, dtype=new_w.dtype)
                    adapted[k] = new_w
                    expanded_keys.append((k, tuple(v.shape), tuple(cur[k].shape)))
                    continue
            if v.shape == cur[k].shape:
                adapted[k] = v.to(cur[k].device, dtype=cur[k].dtype)

        # When hot-starting a non-debiased checkpoint into debiased (-log(N_k)) mode,
        # shift global_slot_op_bias by +log(6) (typical mean legal slot count) so Step-0
        # NOOP/CALL probabilities stay smooth while immediately suppressing N=16 empty-slot spam.
        if self.debiased_slot_logits and src_debiased is False and "global_slot_op_bias.bias" in adapted:
            adapted["global_slot_op_bias.bias"] = adapted["global_slot_op_bias.bias"] + math.log(6.0)
            notes.append("aligned global_slot_op_bias (+log(6)) for -log(N_k) debiased slot logits")

        self.load_state_dict(adapted)
        if expanded_keys:
            notes.append("expanded " + ", ".join(f"{k}: {a}->{b}" for k, a, b in expanded_keys))
        if notes:
            print("Compat-loaded checkpoint: " + " | ".join(notes), flush=True)

    def encode(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.global_enc(obs["global_feat"])  # [B, D]
        s = self.slot_enc(obs["slot_feat"]) + g.unsqueeze(1)  # [B, S, D]
        w = self.wp_enc(obs["wp_feat"]) + g.unsqueeze(1)      # [B, W, D]

        s_valid = obs["slot_valid"].bool()
        w_valid = obs["wp_valid"].bool()

        # Spatial bias [B, H, S, W] and transposed [B, H, W, S]
        bias_sw = self.geom_bias(obs["static_geom"]).permute(0, 3, 1, 2).contiguous()
        bias_ws = bias_sw.transpose(-2, -1).contiguous()

        for wp_self, s_from_w, w_from_s, s_self in zip(
            self.wp_self_layers,
            self.slot_from_wp_layers,
            self.wp_from_slot_layers,
            self.slot_self_layers,
        ):
            w = wp_self(w, w, w_valid)
            s = s_from_w(s, w, w_valid, attn_bias=bias_sw)
            w = w_from_s(w, s, s_valid, attn_bias=bias_ws)
            s = s_self(s, s, s_valid)

        # Masked mean + max pooling over slots & waypoints
        s_m = s_valid.unsqueeze(-1).float()
        w_m = w_valid.unsqueeze(-1).float()
        s_mean = (s * s_m).sum(dim=1) / s_m.sum(dim=1).clamp(min=1.0)
        w_mean = (w * w_m).sum(dim=1) / w_m.sum(dim=1).clamp(min=1.0)
        s_max = s.masked_fill(~s_valid.unsqueeze(-1), -1e4).max(dim=1).values
        w_max = w.masked_fill(~w_valid.unsqueeze(-1), -1e4).max(dim=1).values

        h_global = self.global_fuse(torch.cat([g, s_mean, s_max, w_mean, w_max], dim=-1))
        return h_global, s, w

    def get_value(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        h_global, _, _ = self.encode(obs)
        return self.value_head(h_global).squeeze(-1)

    def get_action_and_value(
        self,
        obs: Dict[str, torch.Tensor],
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs["global_feat"].shape[0]
        device = obs["global_feat"].device
        batch_idx = torch.arange(B, device=device)

        h_global, h_slots, h_wps = self.encode(obs)
        value = self.value_head(h_global).squeeze(-1)

        # 1. Joint primary decision over 5 non-slot ops + (MAX_SLOTS x 11) per-slot ops = 225 actions
        global_op_logits = self.global_op_head(h_global)                         # [B, 5]
        slot_local_logits = self.slot_op_head(h_slots)                           # [B, S, 11]
        slot_global_bias = self.global_slot_op_bias(h_global).unsqueeze(1)       # [B, 1, 11]
        slot_op_logits_grid = slot_local_logits + slot_global_bias               # [B, S, 11]

        non_slot_mask = obs["op_mask"].bool()[:, self.non_slot_ops]              # [B, 5]
        slot_valid = obs["slot_valid"].bool().unsqueeze(-1)                      # [B, S, 1]
        slot_op_mask_grid = obs["slot_mask"].bool()[:, self.slot_ops_list, :].transpose(1, 2) & slot_valid  # [B, S, 11]

        if self.debiased_slot_logits:
            # Subtract log(N_k) per slot-op so 16 empty slots do not outvote NOOP or 1 Lv3->Lv4 upgrade by 16:1
            n_legal = slot_op_mask_grid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            slot_op_logits_grid = slot_op_logits_grid - n_legal.log()

        slot_op_logits = slot_op_logits_grid.reshape(B, MAX_SLOTS * _NUM_SLOT_OPS)
        joint_logits = torch.cat([global_op_logits, slot_op_logits], dim=-1)     # [B, 225]
        slot_op_mask = slot_op_mask_grid.contiguous().reshape(B, MAX_SLOTS * _NUM_SLOT_OPS)  # [B, 220]
        joint_mask = torch.cat([non_slot_mask, slot_op_mask], dim=-1)            # [B, 225]

        joint_dist = _masked_categorical(joint_logits, joint_mask)
        probs = joint_dist.probs
        p_slot_grid = probs[:, _NUM_NON_SLOT:].view(B, MAX_SLOTS, _NUM_SLOT_OPS)
        p_op_all = torch.cat([probs[:, :_NUM_NON_SLOT], p_slot_grid.sum(dim=1)], dim=-1)

        if action is None:
            if deterministic:
                # Hierarchical marginal-op greedy decoding: compare each global op against the
                # total marginal probability of each slot-op (summed over valid slots) so NOOP
                # never overrides a high-probability build/upgrade spread across many slots.
                op_cat = p_op_all.argmax(dim=-1)
                is_slot = op_cat >= _NUM_NON_SLOT
                ns_idx = op_cat.clamp(max=_NUM_NON_SLOT - 1)
                so_idx = (op_cat - _NUM_NON_SLOT).clamp(min=0)
                best_slot = p_slot_grid[batch_idx, :, so_idx].argmax(dim=-1)
                slot = torch.where(is_slot, best_slot, torch.zeros_like(op_cat))
                op = torch.where(is_slot, self.slot_ops_list[so_idx], self.non_slot_ops[ns_idx])
                joint_idx = torch.where(is_slot, _NUM_NON_SLOT + slot * _NUM_SLOT_OPS + so_idx, ns_idx)
            else:
                joint_idx = joint_dist.sample()
                is_slot = joint_idx >= _NUM_NON_SLOT
                ns_idx = joint_idx.clamp(max=_NUM_NON_SLOT - 1)
                rem = (joint_idx - _NUM_NON_SLOT).clamp(min=0)
                slot = torch.where(is_slot, rem // _NUM_SLOT_OPS, torch.zeros_like(joint_idx))
                op = torch.where(is_slot, self.slot_ops_list[rem % _NUM_SLOT_OPS], self.non_slot_ops[ns_idx])
        else:
            op = action[:, 0].long()
            slot = action[:, 1].long()
            is_slot = self.slot_op_flag[op]
            ns_idx = self.op_to_non_slot_idx[op].clamp(min=0)
            so_idx = self.op_to_slot_op_idx[op].clamp(min=0)
            joint_idx = torch.where(is_slot, _NUM_NON_SLOT + slot * _NUM_SLOT_OPS + so_idx, ns_idx)

        logp_joint = joint_dist.log_prob(joint_idx)

        # Chain-rule balanced entropy: H(Op) + 0.05 * H(Slot | Op) prevents high-slot-count ops
        # (SELL/RALLY) from farming entropy over NOOP while preserving per-slot diversity.
        ent_op = -(p_op_all * p_op_all.clamp(min=1e-8).log()).sum(dim=-1)
        ent_slot_given_op = (joint_dist.entropy() - ent_op).clamp(min=0.0)
        op_emb = self.op_embed(op)

        # 2. Sample or evaluate target waypoint (conditioned on op & selected slot if SET_RALLY)
        is_wp = self.wp_op_flag[op]
        is_rally = op == OP_SET_RALLY

        selected_slot_h = h_slots[batch_idx, slot]  # [B, D]
        wq_in = h_global + op_emb + torch.where(is_rally.unsqueeze(-1), selected_slot_h, torch.zeros_like(selected_slot_h))
        wq = self.wp_ptr_q(wq_in)
        wk = self.wp_ptr_k(h_wps)
        wp_logits = torch.einsum("bd,bwd->bw", wq, wk) / math.sqrt(self.hidden_dim)

        # Select the exact legal waypoint mask for each batch element
        rally_mask = obs["rally_wp_mask"].bool()[batch_idx, slot]  # [B, W]
        # Map CAST_RAIN(13)->0, CAST_REINFORCE(14)->1, MOVE_HERO(15)->2
        power_idx = (op - OP_CAST_RAIN).clamp(0, 2)
        power_mask = obs["wp_mask"].bool()[batch_idx, power_idx]     # [B, W]
        wp_mask = torch.where(is_rally.unsqueeze(-1), rally_mask, power_mask)

        wp_dist = _masked_categorical(wp_logits, wp_mask)
        if action is None:
            wp = wp_dist.probs.argmax(dim=-1) if deterministic else wp_dist.sample()
            wp = torch.where(is_wp, wp, torch.zeros_like(wp))
        else:
            wp = action[:, 2].long()

        logp_wp = torch.where(is_wp, wp_dist.log_prob(wp), torch.zeros_like(logp_joint))
        ent_wp = torch.where(is_wp, wp_dist.entropy(), torch.zeros_like(ent_op))

        total_action = torch.stack([op, slot, wp], dim=-1) if action is None else action
        total_logp = logp_joint + logp_wp
        total_ent = ent_op + 0.05 * ent_slot_given_op + 0.02 * ent_wp
        return total_action, total_logp, total_ent, value
