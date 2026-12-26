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

# Precomputed lookup masks for op types
_SLOT_OP_FLAG = [1 if i in SLOT_OPS else 0 for i in range(NUM_OPS)]
_WP_OP_FLAG = [1 if i in WP_OPS else 0 for i in range(NUM_OPS)]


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

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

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

        # Factorized Pointer Action Heads
        self.op_head = nn.Linear(hidden_dim, NUM_OPS)
        self.op_embed = nn.Embedding(NUM_OPS, hidden_dim)

        self.slot_ptr_q = nn.Linear(hidden_dim, hidden_dim)
        self.slot_ptr_k = nn.Linear(hidden_dim, hidden_dim)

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

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.op_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)

    def load_state_dict_compat(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load weights with lossless zero-init expansion if input feature dims grew (e.g. GLOBAL_DIM 24 -> 32)."""
        cur = self.state_dict()
        adapted = {}
        expanded_keys = []
        for k, v in state_dict.items():
            if k in cur and v.shape != cur[k].shape and v.ndim == 2 and cur[k].ndim == 2:
                if v.shape[0] == cur[k].shape[0] and v.shape[1] < cur[k].shape[1]:
                    new_w = torch.zeros_like(cur[k])
                    new_w[:, : v.shape[1]] = v.to(new_w.device, dtype=new_w.dtype)
                    adapted[k] = new_w
                    expanded_keys.append((k, tuple(v.shape), tuple(cur[k].shape)))
                    continue
            adapted[k] = v
        self.load_state_dict(adapted)
        if expanded_keys:
            desc = ", ".join(f"{k}: {a}->{b}" for k, a, b in expanded_keys)
            print(f"Compat-loaded checkpoint with zero-initialized new feature weights ({desc})", flush=True)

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

        # 1. Sample or evaluate operation type
        op_logits = self.op_head(h_global)
        op_dist = _masked_categorical(op_logits, obs["op_mask"].bool())
        if action is None:
            op = op_dist.probs.argmax(dim=-1) if deterministic else op_dist.sample()
        else:
            op = action[:, 0].long()

        logp_op = op_dist.log_prob(op)
        ent_op = op_dist.entropy()
        op_emb = self.op_embed(op)

        # 2. Sample or evaluate target slot (conditioned on op)
        is_slot = self.slot_op_flag[op]  # [B] bool
        sq = self.slot_ptr_q(h_global + op_emb)  # [B, D]
        sk = self.slot_ptr_k(h_slots)            # [B, S, D]
        slot_logits = torch.einsum("bd,bsd->bs", sq, sk) / math.sqrt(self.hidden_dim)
        slot_mask = obs["slot_mask"].bool()[batch_idx, op]  # [B, S]
        slot_dist = _masked_categorical(slot_logits, slot_mask)

        if action is None:
            slot = slot_dist.probs.argmax(dim=-1) if deterministic else slot_dist.sample()
            slot = torch.where(is_slot, slot, torch.zeros_like(slot))
        else:
            slot = action[:, 1].long()

        logp_slot = torch.where(is_slot, slot_dist.log_prob(slot), torch.zeros_like(logp_op))
        ent_slot = torch.where(is_slot, slot_dist.entropy(), torch.zeros_like(ent_op))

        # 3. Sample or evaluate target waypoint (conditioned on op & selected slot if SET_RALLY)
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

        logp_wp = torch.where(is_wp, wp_dist.log_prob(wp), torch.zeros_like(logp_op))
        ent_wp = torch.where(is_wp, wp_dist.entropy(), torch.zeros_like(ent_op))

        total_action = torch.stack([op, slot, wp], dim=-1) if action is None else action
        total_logp = logp_op + logp_slot + logp_wp
        # Keep pointer entropy weights tiny (0.02) so high-branching ops (HERO/RALLY/SELL)
        # have zero entropy-farming advantage over NOOP/BUILD/UPGRADE.
        total_ent = ent_op + 0.02 * ent_slot + 0.02 * ent_wp
        return total_action, total_logp, total_ent, value
