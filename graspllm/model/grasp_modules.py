"""Grasp generation modules for Multi-GraspLLM.

This file implements the flow-matching grasp head described in the paper:
    Encode (hand-specific) -> Fuse (query tokens, in the LLM) ->
    Generate (shared flow-matching backbone) -> Decode (hand-specific).

The LLM backbone fusion lives in ``graspllm.py``; this file contains the
embodiment-specific encoders/decoders, the learnable query tokens, the time
embedding, and the hand-agnostic denoiser (a lightweight Llama-style
transformer whose hidden size is intentionally smaller than the LLM).
"""

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Hand specification registry
# ---------------------------------------------------------------------------
# Hand state layout (matches Multi-GraspSet ``angle``):
#   theta = [ translation(3) ; rot6d(6) ; joint_angles(n_joints) ]
# rot6d is the first two columns of the rotation matrix (R[:, :2].T.ravel()).
# Panda is a parallel gripper stored as a 4x4 pose -> no joint angles.
WRIST_DIM = 3 + 6  # translation(3) + rot6d(6)

HAND_SPECS: Dict[str, Dict] = {
    "allegro": {"token": "<allegro_hand>", "n_joints": 16},
    "shadow":  {"token": "<shadow_hand>",  "n_joints": 22},
    "barrett": {"token": "<barrett_hand>", "n_joints": 8},
    "jaco":    {"token": "<jaco_hand>",    "n_joints": 3},
    "panda":   {"token": "<panda_gripper>", "n_joints": 0},
}

# Deterministic ordering so indices are stable across runs.
HAND_NAMES: List[str] = ["allegro", "shadow", "barrett", "jaco", "panda"]
HAND_NAME_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(HAND_NAMES)}


def hand_dof(name: str) -> int:
    """Total degrees of freedom for a hand state vector theta."""
    return WRIST_DIM + HAND_SPECS[name]["n_joints"]


def hand_tokens() -> List[str]:
    return [HAND_SPECS[name]["token"] for name in HAND_NAMES]


# ---------------------------------------------------------------------------
# rot6d <-> rotation matrix utilities (Zhou et al. 2019)
# ---------------------------------------------------------------------------
def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """rot6d (..., 6) -> rotation matrix (..., 3, 3).

    The 6 numbers are the first two *columns* of R, stacked as
    [c0_x, c0_y, c0_z, c1_x, c1_y, c1_z] (this matches R[:, :2].T.ravel()).
    """
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    a2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    # columns are b1, b2, b3
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rot6d(matrix: torch.Tensor) -> torch.Tensor:
    """rotation matrix (..., 3, 3) -> rot6d (..., 6) using first two columns."""
    c0 = matrix[..., :, 0]
    c1 = matrix[..., :, 1]
    return torch.cat([c0, c1], dim=-1)


# ---------------------------------------------------------------------------
# Per-hand state normalizer
# ---------------------------------------------------------------------------
class HandStateNormalizer(nn.Module):
    """Standardizes hand states per embodiment with (mean, std) buffers.

    Stats are stored as fixed-length padded buffers (max dof) so the module
    can be (de)serialized regardless of which hands are present. Default is an
    identity transform until ``set_stats`` is called from data.
    """

    def __init__(self, max_dof: int):
        super().__init__()
        self.max_dof = max_dof
        n = len(HAND_NAMES)
        self.register_buffer("mean", torch.zeros(n, max_dof))
        self.register_buffer("std", torch.ones(n, max_dof))

    @torch.no_grad()
    def set_stats(self, name: str, mean: torch.Tensor, std: torch.Tensor):
        idx = HAND_NAME_TO_ID[name]
        d = mean.shape[0]
        self.mean[idx, :d] = mean
        std = std.clone()
        std[std < 1e-4] = 1.0
        self.std[idx, :d] = std

    def normalize(self, theta: torch.Tensor, hand_id: int) -> torch.Tensor:
        d = theta.shape[-1]
        return (theta - self.mean[hand_id, :d]) / self.std[hand_id, :d]

    def denormalize(self, theta: torch.Tensor, hand_id: int) -> torch.Tensor:
        d = theta.shape[-1]
        return theta * self.std[hand_id, :d] + self.mean[hand_id, :d]


# ---------------------------------------------------------------------------
# Hand-specific encoder / decoder (supports "linear" [paper Eq. 7/10] & "mlp")
# ---------------------------------------------------------------------------
class HandEncoder(nn.Module):
    """Eh: theta (R^d) -> latent sequence A (R^{S x D})."""

    def __init__(self, dof: int, num_tokens: int, hidden: int, io_type: str = "linear"):
        super().__init__()
        self.num_tokens = num_tokens
        self.hidden = hidden
        self.io_type = io_type
        if io_type == "mlp":
            self.proj = nn.Sequential(
                nn.Linear(dof, hidden),
                nn.SiLU(),
                nn.Linear(hidden, num_tokens * hidden),
            )
        else:
            self.proj = nn.Linear(dof, num_tokens * hidden)

    def reset_init(self):
        """Variance-preserving Kaiming fan_in init (immune to HF post_init std=0.02 shrink
        and avoids xavier's fan_out=S*D dilution so hand_enc RMS ~ 1.0)."""
        if self.io_type == "mlp":
            nn.init.kaiming_normal_(self.proj[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.proj[0].bias)
            nn.init.kaiming_normal_(self.proj[2].weight, nonlinearity="linear")
            nn.init.zeros_(self.proj[2].bias)
        else:
            nn.init.kaiming_normal_(self.proj.weight, nonlinearity="linear")
            nn.init.zeros_(self.proj.bias)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        # theta: (B, dof) -> (B, S, D)
        x = self.proj(theta)
        return x.view(theta.shape[0], self.num_tokens, self.hidden)


class HandDecoder(nn.Module):
    """Dh: flattened grasp tokens (R^{S x D}) -> velocity field (R^d)."""

    def __init__(self, dof: int, num_tokens: int, hidden: int, io_type: str = "linear"):
        super().__init__()
        self.io_type = io_type
        if io_type == "mlp":
            self.proj = nn.Sequential(
                nn.Linear(num_tokens * hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, dof),
            )
        else:
            self.proj = nn.Linear(num_tokens * hidden, dof)

    def reset_init(self):
        if self.io_type == "mlp":
            nn.init.kaiming_normal_(self.proj[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.proj[0].bias)
            nn.init.normal_(self.proj[2].weight, std=0.01)
            nn.init.zeros_(self.proj[2].bias)
        else:
            nn.init.normal_(self.proj.weight, std=0.01)
            nn.init.zeros_(self.proj.bias)

    def forward(self, grasp_tokens: torch.Tensor) -> torch.Tensor:
        # grasp_tokens: (B, S, D) -> (B, dof)
        b = grasp_tokens.shape[0]
        return self.proj(grasp_tokens.reshape(b, -1))


# ---------------------------------------------------------------------------
# Sinusoidal time embedding
# ---------------------------------------------------------------------------
class TimeEmbedding(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def reset_init(self):
        nn.init.kaiming_normal_(self.mlp[0].weight, nonlinearity="relu")
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.xavier_uniform_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def _sinusoidal(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half = self.hidden // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t[:, None].float() * freqs[None] * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.hidden % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self._sinusoidal(t).to(self.mlp[0].weight.dtype))


# ---------------------------------------------------------------------------
# Lightweight Llama-style transformer (the flow-matching denoiser backbone)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLayerNorm(nn.Module):
    """Adaptive LayerNorm (GR00T-N1.5 / StarVLA style, no zero-gate starvation)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(hidden, 2 * hidden, bias=True)
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=eps)

    def reset_init(self):
        # Start close to identity LayerNorm (scale=0 -> 1+scale=1, shift=0) with active non-zero
        # weights so timestep modulation flows smoothly from step 1 without gating out the block.
        nn.init.normal_(self.linear.weight, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(self.silu(time_emb)).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class CrossAttention(nn.Module):
    """Multi-head cross-attention from denoiser tokens to VLM/LLM text+point and/or Point-BERT tokens.

    Supports an optional boolean ``context_mask`` of shape ``(B, M)`` where
    ``True`` (or ``1``) indicates valid tokens and ``False`` (or ``0``) indicates
    padded positions to mask out.
    """

    def __init__(self, hidden: int, num_heads: int, qk_norm: bool = False, bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.qk_norm = qk_norm
        assert self.head_dim * num_heads == hidden, "hidden must be divisible by num_heads"
        self.q_proj = nn.Linear(hidden, hidden, bias=bias)
        self.k_proj = nn.Linear(hidden, hidden, bias=bias)
        self.v_proj = nn.Linear(hidden, hidden, bias=bias)
        self.o_proj = nn.Linear(hidden, hidden, bias=bias)
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        b, n, h = x.shape
        m = context.shape[1]
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        attn_mask = None
        if context_mask is not None:
            # (B, M) -> (B, 1, 1, M) boolean mask (True = attend, False = masked)
            attn_mask = context_mask.to(device=x.device, dtype=torch.bool)[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, n, h)
        return self.o_proj(out)


class LlamaStyleBlock(nn.Module):
    """Pre-norm block reusing the LLM backbone design (RMSNorm + MHA + SwiGLU).

    Bidirectional self-attention: the grasp denoiser attends over the full
    [query; grasp] token set (no causal mask), matching Eq. (9) in the paper.
    Optionally adds cross-attention to VLM/LLM text+point and/or Point-BERT tokens.
    """

    def __init__(self, hidden: int, num_heads: int, intermediate: int, use_cross_attn: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.use_cross_attn = use_cross_attn
        assert self.head_dim * num_heads == hidden, "hidden must be divisible by num_heads"
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.attn_norm = RMSNorm(hidden)
        if use_cross_attn:
            self.ca_norm = RMSNorm(hidden)
            self.cross_attn = CrossAttention(hidden, num_heads)
        self.ffn_norm = RMSNorm(hidden)
        self.ffn = SwiGLU(hidden, intermediate)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        b, n, h = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)  # full (bidirectional) attention
        out = out.transpose(1, 2).contiguous().view(b, n, h)
        return self.o_proj(out)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor = None,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        x = x + self._attn(self.attn_norm(x))
        if self.use_cross_attn and context is not None:
            x = x + self.cross_attn(self.ca_norm(x), context, context_mask=context_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class DiTAdaLNBlock(nn.Module):
    """VLA DiT block (Peebles & Xie adaLN-Zero + GR00T-N1.5/StarVLA cross-attention).

    Applies per-layer timestep-modulated Self-Attention, optional Cross-Attention
    to full VLM text+point hidden states and/or Point-BERT 3D patch tokens, and SwiGLU FFN.
    """

    def __init__(self, hidden: int, num_heads: int, intermediate: int, use_cross_attn: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.use_cross_attn = use_cross_attn
        assert self.head_dim * num_heads == hidden, "hidden must be divisible by num_heads"
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.attn_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        if use_cross_attn:
            self.ca_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            self.cross_attn = CrossAttention(hidden, num_heads)
        self.ffn_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.ffn = SwiGLU(hidden, intermediate)

        n_chunks = 9 if use_cross_attn else 6
        mod_linear = nn.Linear(hidden, n_chunks * hidden, bias=True)
        nn.init.zeros_(mod_linear.weight)
        nn.init.zeros_(mod_linear.bias)
        mod_linear._is_hf_initialized = True
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), mod_linear)

    def reset_adaln_zero(self):
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        b, n, h = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(b, n, h)
        return self.o_proj(out)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.use_cross_attn:
            (
                shift_msa, scale_msa, gate_msa,
                shift_ca, scale_ca, gate_ca,
                shift_mlp, scale_mlp, gate_mlp,
            ) = self.adaLN_modulation(time_emb).chunk(9, dim=-1)
            x = x + gate_msa.unsqueeze(1) * self._attn(_modulate(self.attn_norm(x), shift_msa, scale_msa))
            if context is not None:
                x = x + gate_ca.unsqueeze(1) * self.cross_attn(
                    _modulate(self.ca_norm(x), shift_ca, scale_ca), context, context_mask=context_mask
                )
            x = x + gate_mlp.unsqueeze(1) * self.ffn(_modulate(self.ffn_norm(x), shift_mlp, scale_mlp))
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(time_emb).chunk(6, dim=-1)
            )
            x = x + gate_msa.unsqueeze(1) * self._attn(_modulate(self.attn_norm(x), shift_msa, scale_msa))
            x = x + gate_mlp.unsqueeze(1) * self.ffn(_modulate(self.ffn_norm(x), shift_mlp, scale_mlp))
        return x


class VLADiTBlock(nn.Module):
    """VLA DiT block aligned with StarVLA / GR00T-N1.5.

    Interleaved single-attention architecture (1 attention + 1 FFN per block):
      - Even layers (is_cross=True):  AdaLayerNorm(x, t) -> CrossAttention(x, VLM) -> +x -> LayerNorm -> SwiGLU -> +x
      - Odd  layers (is_cross=False): AdaLayerNorm(x, t) -> SelfAttention(x)       -> +x -> LayerNorm -> SwiGLU -> +x
    No zero-init residual gates, no QK-Norm flattening over 600 VLM tokens,
    and depth-scaled residual projections so residual stream RMS stays O(1).
    """

    def __init__(self, hidden: int, num_heads: int, intermediate: int, is_cross: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden // num_heads
        self.is_cross = is_cross
        assert self.head_dim * num_heads == hidden, "hidden must be divisible by num_heads"
        self.norm1 = AdaLayerNorm(hidden)
        if is_cross:
            self.cross_attn = CrossAttention(hidden, num_heads, qk_norm=False, bias=True)
        else:
            self.q_proj = nn.Linear(hidden, hidden, bias=True)
            self.k_proj = nn.Linear(hidden, hidden, bias=True)
            self.v_proj = nn.Linear(hidden, hidden, bias=True)
            self.o_proj = nn.Linear(hidden, hidden, bias=True)
        self.norm_ff = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.ffn = SwiGLU(hidden, intermediate)

    def reset_init(self, num_layers: int = 12):
        # Depth-scaled output projections keep residual stream variance strictly O(1) across all layers
        resid_scale = 1.0 / math.sqrt(2.0 * max(1, num_layers))
        self.norm1.reset_init()
        if self.is_cross:
            for lin in (self.cross_attn.q_proj, self.cross_attn.k_proj, self.cross_attn.v_proj):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
            nn.init.xavier_uniform_(self.cross_attn.o_proj.weight, gain=resid_scale)
            nn.init.zeros_(self.cross_attn.o_proj.bias)
        else:
            for lin in (self.q_proj, self.k_proj, self.v_proj):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
            nn.init.xavier_uniform_(self.o_proj.weight, gain=resid_scale)
            nn.init.zeros_(self.o_proj.bias)
        for lin in (self.ffn.gate, self.ffn.up):
            nn.init.xavier_uniform_(lin.weight)
        nn.init.xavier_uniform_(self.ffn.down.weight, gain=resid_scale)

    def _self_attn(self, x: torch.Tensor) -> torch.Tensor:
        b, n, h = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(b, n, h)
        return self.o_proj(out)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        h = self.norm1(x, time_emb)
        if self.is_cross and context is not None:
            if context.shape[0] == h.shape[0]:
                x = x + self.cross_attn(h, context, context_mask=context_mask)
            else:
                # R-major repeats are independent queries against the same prompt.
                # Fold only cross-attention. Self-attention stays [R*B, N, D].
                b, n, d = context.shape[0], h.shape[1], h.shape[2]
                r = h.shape[0] // b
                q = h.reshape(r, b, n, d).transpose(0, 1).reshape(b, r * n, d)
                out = self.cross_attn(q, context, context_mask=context_mask)
                x = x + out.reshape(b, r, n, d).transpose(0, 1).reshape_as(h)
        elif not self.is_cross:
            x = x + self._self_attn(h)
        x = x + self.ffn(self.norm_ff(x))
        return x


class FlowMatchingBackbone(nn.Module):
    """Hand-agnostic denoiser shared across all embodiments.

    Supports:
      - ``block_type="dit"``:   GR00T-N1.5 / StarVLA interleaved Cross-Attn /
                                Self-Attn DiT + Action-Time nonlinear fusion + norm_out (NO bypass!)
      - ``block_type="adaln"``: Peebles & Xie adaLN-Zero per-layer timestep modulation
      - ``block_type="llama"``: paper Eq. (8)-(9) broadcast time-add + LlamaStyleBlock
    and optional ``use_cross_attn=True`` to cross-attend directly to full VLM
    ``[point; <hand>; text]`` hidden states and/or Point-BERT local 3D patch tokens.
    """

    def __init__(
        self,
        hidden: int,
        num_layers: int,
        num_heads: int,
        num_query: int,
        num_grasp_tokens: int,
        intermediate: int = None,
        block_type: str = "llama",
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.num_query = num_query
        self.num_grasp_tokens = num_grasp_tokens
        self.block_type = block_type
        self.use_cross_attn = use_cross_attn
        if intermediate is None:
            intermediate = int(hidden * 8 / 3)
            intermediate = (intermediate + 63) // 64 * 64  # round to multiple of 64
        self.pos_emb = nn.Parameter(torch.zeros(1, num_query + num_grasp_tokens, hidden))
        nn.init.normal_(self.pos_emb, std=0.02)

        if block_type == "dit":
            # Nonlinear [action_emb, time_emb] fusion (GR00T / StarVLA ActionEncoder: W2 -> SiLU -> W3)
            self.action_time_fuse = nn.Sequential(
                nn.Linear(2 * hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
            )
            # Interleaved Cross-Attention (even layers) & Self-Attention (odd layers)
            self.blocks = nn.ModuleList(
                [VLADiTBlock(hidden, num_heads, intermediate, is_cross=(use_cross_attn and (idx % 2 == 0)))
                 for idx in range(num_layers)]
            )
            self.final_norm = AdaLayerNorm(hidden)
            self.final_adaLN = None
        elif block_type == "adaln":
            self.action_time_fuse = None
            self.blocks = nn.ModuleList(
                [DiTAdaLNBlock(hidden, num_heads, intermediate, use_cross_attn=use_cross_attn)
                 for _ in range(num_layers)]
            )
            self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
            final_mod = nn.Linear(hidden, 2 * hidden, bias=True)
            nn.init.zeros_(final_mod.weight)
            nn.init.zeros_(final_mod.bias)
            final_mod._is_hf_initialized = True
            self.final_adaLN = nn.Sequential(nn.SiLU(), final_mod)
        elif block_type == "llama":
            self.action_time_fuse = None
            self.blocks = nn.ModuleList(
                [LlamaStyleBlock(hidden, num_heads, intermediate, use_cross_attn=use_cross_attn)
                 for _ in range(num_layers)]
            )
            self.final_norm = RMSNorm(hidden)
            self.final_adaLN = None
        else:
            raise ValueError(f"Unknown grasp block_type={block_type!r}; expected 'dit', 'adaln', or 'llama'.")

    def reset_adaln_zero(self):
        """Post-HF-init weight initialization for the denoiser backbone."""
        if self.block_type == "dit":
            nn.init.normal_(self.pos_emb, std=0.02)
            nn.init.kaiming_normal_(self.action_time_fuse[0].weight, nonlinearity="relu")
            nn.init.zeros_(self.action_time_fuse[0].bias)
            nn.init.xavier_uniform_(self.action_time_fuse[2].weight)
            nn.init.zeros_(self.action_time_fuse[2].bias)
            n_layers = len(self.blocks)
            for blk in self.blocks:
                blk.reset_init(num_layers=n_layers)
            self.final_norm.reset_init()
            return
        if self.block_type != "adaln":
            return
        for blk in self.blocks:
            blk.reset_adaln_zero()
        if self.final_adaLN is not None:
            nn.init.zeros_(self.final_adaLN[1].weight)
            nn.init.zeros_(self.final_adaLN[1].bias)

    def forward(
        self,
        q_query: torch.Tensor,
        grasp_latent: torch.Tensor,
        time_emb: torch.Tensor,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # q_query: (B, K, D), grasp_latent: (B, S, D), time_emb: (B, D)
        # context: optional (B, M, D) cross-attn conditioning, context_mask: (B, M)
        if self.block_type == "dit":
            # Fuse [grasp_latent, time_emb] nonlinearly before Layer 0
            t_exp = time_emb[:, None, :].expand(-1, grasp_latent.shape[1], -1)
            grasp_latent = self.action_time_fuse(torch.cat([grasp_latent, t_exp], dim=-1))
        z = torch.cat([q_query, grasp_latent], dim=1)  # (B, K+S, D)
        if self.block_type == "llama":
            z = z + time_emb[:, None, :]  # broadcast time over all tokens (Eq. 8)
        z = z + self.pos_emb[:, : z.shape[1], :]
        for blk in self.blocks:
            z = blk(z, time_emb=time_emb, context=context, context_mask=context_mask)
        if self.block_type == "dit":
            # Pure AdaLN norm_out (NO grasp_in bypass; forces 100% signal through DiT + Cross-Attn)
            z = self.final_norm(z, time_emb)
        elif self.block_type == "adaln":
            shift, scale = self.final_adaLN(time_emb).chunk(2, dim=-1)
            z = _modulate(self.final_norm(z), shift, scale)
        else:
            z = self.final_norm(z)
        # slice grasp-token slots (Eq. C: A_tilde = Z_L[K : K+S])
        return z[:, self.num_query:, :]
