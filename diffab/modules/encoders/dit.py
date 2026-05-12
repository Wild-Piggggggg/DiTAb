import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Project-local geometry helpers (GAEncoder-style)
from diffab.modules.common.geometry import global_to_local, local_to_global, normalize_vector
from diffab.modules.common.layers import LayerNorm
from diffab.utils.protein.constants import BBHeavyAtom

# --- Attention helpers ---

def _alpha_from_logits(logits, mask, inf=1e5):
    """
    Attention weights from logits and residue mask.
    Masking is handled inside; do not add an extra mask outside.
    """
    N, L, _, _ = logits.size()
    mask_row = mask.view(N, L, 1, 1).expand_as(logits)
    mask_pair = mask_row * mask_row.permute(0, 2, 1, 3)

    logits = torch.where(mask_pair, logits, logits - inf)
    alpha = torch.softmax(logits, dim=2)
    alpha = torch.where(mask_row, alpha, torch.zeros_like(alpha))
    return alpha


def _heads(x, n_heads, n_ch):
    """Reshape last dim into (n_heads, n_ch) for multi-head attention."""
    s = list(x.size())[:-1] + [n_heads, n_ch]
    return x.view(*s)


# --- RoPE (rotary positional embedding), LLaMA / RoFormer style ---

class RotaryEmbedding(nn.Module):
    """
    Precompute cos/sin tables for RoPE on Q/K.

    Args:
        dim: Per-head Q/K dim (must be even for paired rotation).
        base: Inverse-frequency base (default 10000).
    """
    def __init__(self, dim, base=10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE dim must be even (query_key_dim % 2 == 0)"
        self.dim = dim
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # Not in state_dict (recomputed from base if needed)
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, positions):
        """
        Args:
            positions: (N, L) int or float indices
        Returns:
            cos, sin each (N, L, dim)
        """
        inv_freq = self.inv_freq.to(device=positions.device, dtype=torch.float32)
        freqs = torch.einsum('nl,d->nld', positions.float(), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x):
    """Split last dim into halves (x1, x2) and return (-x2, x1) for RoPE."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(x, cos, sin):
    """
    Apply RoPE to head-split Q or K.

    Args:
        x:   (N, L, H, D)
        cos, sin: (N, L, D)
    Returns:
        Same shape as x.
    """
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    return (x * cos) + (rotate_half(x) * sin)


# --- Geometric DiT block ---

class GeometricDiTBlock(nn.Module):
    """
    DiT-style timestep conditioning + GAEncoder-style geometric attention.
    """
    def __init__(self, hidden_dim, pair_feat_dim, num_heads=8, value_dim=32, query_key_dim=32, 
                 num_query_points=8, num_value_points=8, mlp_ratio=4.0, use_learnable_logit_fusion=False,
                 use_adaln=True, use_pair_aggregation=False):
        super().__init__()
        self.num_heads = num_heads
        self.value_dim = value_dim
        self.query_key_dim = query_key_dim
        self.num_query_points = num_query_points
        self.num_value_points = num_value_points
        self.use_learnable_logit_fusion = use_learnable_logit_fusion
        # Ablation: False -> GABlock-like LN + residual; True -> DiT AdaLN (default)
        self.use_adaln = use_adaln
        # Ablation: True -> aggregate pair_feat in values (feat_p2n); False -> pair only biases logits
        self.use_pair_aggregation = use_pair_aggregation

        if self.use_adaln:
            self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
            )
        else:
            self.norm1 = LayerNorm(hidden_dim)
            self.norm2 = LayerNorm(hidden_dim)
            self.adaLN_modulation = None

        self.proj_query = nn.Linear(hidden_dim, query_key_dim * num_heads)
        self.proj_key = nn.Linear(hidden_dim, query_key_dim * num_heads)
        self.proj_value = nn.Linear(hidden_dim, value_dim * num_heads)
        self.proj_pair_bias = nn.Linear(pair_feat_dim, num_heads)

        self.spatial_coef = nn.Parameter(torch.full([1, 1, 1, num_heads], fill_value=np.log(np.exp(1.) - 1.)))
        self.proj_query_point = nn.Linear(hidden_dim, num_query_points * num_heads * 3)
        self.proj_key_point = nn.Linear(hidden_dim, num_query_points * num_heads * 3)
        self.proj_value_point = nn.Linear(hidden_dim, num_value_points * num_heads * 3)

        # Optional learnable softmax weights over node / pair / spatial logits
        if self.use_learnable_logit_fusion:
            self.logit_weight_node = nn.Parameter(torch.tensor(1.0))
            self.logit_weight_pair = nn.Parameter(torch.tensor(1.0))
            self.logit_weight_spatial = nn.Parameter(torch.tensor(1.0))

        spatial_feat_dim = num_heads * num_value_points * 7
        node_feat_dim = num_heads * value_dim
        pair_agg_dim = (num_heads * pair_feat_dim) if self.use_pair_aggregation else 0
        self.out_transform = nn.Linear(
            in_features=node_feat_dim + spatial_feat_dim + pair_agg_dim,
            out_features=hidden_dim,
        )
        
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_dim)
        )
        
    def forward(self, x, t_emb, R, t, pair_feat, mask_res, *, adaln_recorder=None, timestep=None, block_idx=None, rope_cache=None):
        # Optional (cos, sin) with shape (N, L, query_key_dim), shared across blocks
        N, L, _ = x.shape

        if self.use_adaln:
            modulation = self.adaLN_modulation(t_emb).unsqueeze(1)
            shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=2)

            if adaln_recorder is not None:
                t_int = None
                if timestep is not None:
                    try:
                        t_int = int(timestep[0].detach().item())
                    except Exception:
                        t_int = None
                layer_name = f"block_{int(block_idx)}" if block_idx is not None else "block"
                adaln_recorder.log(
                    t=t_int,
                    beta=None,
                    layer=layer_name,
                    kind="attn",
                    shift=shift_attn,
                    scale=scale_attn,
                    gate=gate_attn,
                )
                adaln_recorder.log(
                    t=t_int,
                    beta=None,
                    layer=layer_name,
                    kind="mlp",
                    shift=shift_mlp,
                    scale=scale_mlp,
                    gate=gate_mlp,
                )

            residual = x
            x_norm = self.norm1(x) * (1 + scale_attn) + shift_attn
        else:
            shift_attn = scale_attn = gate_attn = shift_mlp = scale_mlp = gate_mlp = None
            residual = x
            x_norm = self.norm1(x)

        query_l = _heads(self.proj_query(x_norm), self.num_heads, self.query_key_dim)
        key_l = _heads(self.proj_key(x_norm), self.num_heads, self.query_key_dim)
        if rope_cache is not None:
            cos, sin = rope_cache
            query_l = apply_rotary_emb(query_l, cos, sin)
            key_l = apply_rotary_emb(key_l, cos, sin)
        logits_node = torch.einsum('bihd,bjhd->bijh', query_l, key_l) / np.sqrt(self.query_key_dim)
        
        logits_pair = self.proj_pair_bias(pair_feat)
        
        q_pts_local = _heads(self.proj_query_point(x_norm), self.num_heads * self.num_query_points, 3)
        k_pts_local = _heads(self.proj_key_point(x_norm), self.num_heads * self.num_query_points, 3)
        q_pts_global = local_to_global(R, t, q_pts_local)
        k_pts_global = local_to_global(R, t, k_pts_local)
        q_s = q_pts_global.reshape(N, L, self.num_heads, -1)
        k_s = k_pts_global.reshape(N, L, self.num_heads, -1)
        sum_sq_dist = ((q_s.unsqueeze(2) - k_s.unsqueeze(1))**2).sum(-1)
        gamma = F.softplus(self.spatial_coef)
        logits_spatial = sum_sq_dist * ((-1 * gamma * np.sqrt(2 / (9 * self.num_query_points))) / 2)

        if self.use_learnable_logit_fusion:
            weight_vec = torch.stack([
                self.logit_weight_node,
                self.logit_weight_pair,
                self.logit_weight_spatial
            ], dim=0)
            weight_norm = F.softmax(weight_vec, dim=0)
            w_node, w_pair, w_spatial = weight_norm[0], weight_norm[1], weight_norm[2]
            logits = w_node * logits_node + w_pair * logits_pair + w_spatial * logits_spatial
        else:
            logits = logits_node + logits_pair + logits_spatial
        
        alpha = _alpha_from_logits(logits, mask_res)

        value_l = _heads(self.proj_value(x_norm), self.num_heads, self.value_dim)
        feat_node = torch.einsum('bijh,bjhd->bihd', alpha, value_l).reshape(N, L, -1)

        if self.use_pair_aggregation:
            feat_p2n = torch.einsum('bijh,bijc->bihc', alpha, pair_feat).reshape(N, L, -1)
        
        v_pts_local = _heads(self.proj_value_point(x_norm), self.num_heads * self.num_value_points, 3)
        v_pts_global = local_to_global(R, t, v_pts_local.view(N, L, self.num_heads, self.num_value_points, 3))
        aggr_pts = torch.einsum('bijh,bjhpd->bihpd', alpha, v_pts_global)
        feat_pts_local = global_to_local(R, t, aggr_pts)
        feat_dist = feat_pts_local.norm(dim=-1)
        feat_dir = normalize_vector(feat_pts_local, dim=-1, eps=1e-4)
        feat_spatial = torch.cat([
            feat_pts_local.reshape(N, L, -1),
            feat_dist.reshape(N, L, -1),
            feat_dir.reshape(N, L, -1),
        ], dim=-1)

        if self.use_pair_aggregation:
            feat_all = self.out_transform(torch.cat([feat_p2n, feat_node, feat_spatial], dim=-1))
        else:
            feat_all = self.out_transform(torch.cat([feat_node, feat_spatial], dim=-1))

        if self.use_adaln:
            x = residual + gate_attn * feat_all
            residual = x
            x_norm = self.norm2(x) * (1 + scale_mlp) + shift_mlp
            mlp_out = self.mlp(x_norm)
            x = residual + gate_mlp * mlp_out
        else:
            x = residual + feat_all
            residual = x
            x_norm = self.norm2(x)
            mlp_out = self.mlp(x_norm)
            x = residual + mlp_out
        
        return x * mask_res.unsqueeze(-1)
