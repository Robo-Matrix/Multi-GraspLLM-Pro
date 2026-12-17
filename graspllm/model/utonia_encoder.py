"""Utonia (PTv3 + 3D RoPE) point cloud encoder wrapper for Multi-GraspLLM.

Converts batched point clouds ``(B, N, 3|6)`` into fixed-length multi-scale
point tokens ``(B, G + 1, D)`` (1 global summary token + ``G`` FPS-anchored
local patch tokens) with the exact same interface as ``PointTransformer``
(Point-BERT), while natively preserving metric physical scale via fixed-size
voxelization and 3D RoPE.
"""

import logging
import math
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from graspllm.model.pointbert.dvae import knn_point
from graspllm.model.pointbert.misc import fps
from graspllm.model.utonia.model import PointTransformerV3

logger = logging.getLogger(__name__)

try:
    import flash_attn  # noqa: F401
    _HAS_FLASH_ATTN = True
except ImportError:
    _HAS_FLASH_ATTN = False


UTONIA_PRESETS: Dict[str, dict] = {
    "utonia": dict(
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(54, 108, 216, 432, 576),
        enc_num_head=(3, 6, 12, 24, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        shuffle_orders=False,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=_HAS_FLASH_ATTN,
        upcast_attention=False,
        upcast_softmax=False,
        traceable=True,
        enc_mode=True,
        mask_token=True,
        rope_base=10,
    ),
    "utonia_small": dict(
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 288, 432),
        enc_num_head=(2, 4, 8, 16, 24),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        shuffle_orders=False,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=_HAS_FLASH_ATTN,
        upcast_attention=False,
        upcast_softmax=False,
        traceable=True,
        enc_mode=True,
        mask_token=True,
        rope_base=10,
    ),
    "utonia_tiny": dict(
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(18, 36, 72, 144, 216),
        enc_num_head=(1, 2, 4, 8, 12),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        shuffle_orders=False,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=_HAS_FLASH_ATTN,
        upcast_attention=False,
        upcast_softmax=False,
        traceable=True,
        enc_mode=True,
        mask_token=True,
        rope_base=10,
    ),
}


@torch.no_grad()
def _estimate_normals_chunked(xyz: torch.Tensor, k: int = 16, chunk_size: int = 1024) -> torch.Tensor:
    """Fast GPU PCA surface normal estimation in FP32 for ``xyz: (B, N, 3)``."""
    with torch.amp.autocast("cuda", enabled=False):
        B, N, _ = xyz.shape
        xyz_f = xyz.float()
        k_eff = min(k, N)
        normals = torch.empty_like(xyz_f)
        centroid = xyz_f.mean(dim=1, keepdim=True)  # (B, 1, 3)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            q = xyz_f[:, start:end, :]  # (B, C, 3)
            dists = torch.cdist(q, xyz_f)  # (B, C, N)
            idx = dists.topk(k_eff, dim=-1, largest=False).indices  # (B, C, k)
            # Gather neighbors: (B, C, k, 3)
            batch_idx = torch.arange(B, device=xyz.device).view(B, 1, 1)
            nbrs = xyz_f[batch_idx, idx]  # (B, C, k, 3)
            diff = nbrs - nbrs.mean(dim=2, keepdim=True)  # (B, C, k, 3)
            cov = torch.matmul(diff.transpose(-1, -2), diff) / max(k_eff - 1, 1)  # (B, C, 3, 3)
            # Smallest eigenvector is normal (eigh returns ascending eigenvalues)
            _, evecs = torch.linalg.eigh(cov)
            n_chunk = evecs[..., :, 0]  # (B, C, 3)
            # Orient outward from object centroid for sign consistency
            outward = q - centroid
            flip = (n_chunk * outward).sum(dim=-1, keepdim=True) < 0
            n_chunk = torch.where(flip, -n_chunk, n_chunk)
            normals[:, start:end, :] = n_chunk

        return normals


def _metric_fourier_pe(xyz: torch.Tensor, num_freqs: int = 6) -> torch.Tensor:
    """Deterministic multi-frequency sinusoidal PE of metric 3D coords.

    Args:
        xyz: ``(..., 3)`` coordinates in fixed physical scale.
    Returns:
        ``(..., 3 + 6 * num_freqs)`` tensor (default 39 dims).
    """
    xyz_f = xyz.float()
    freqs = (2.0 ** torch.arange(num_freqs, device=xyz.device, dtype=torch.float32)) * math.pi
    # (..., 3, num_freqs)
    angles = xyz_f.unsqueeze(-1) * freqs
    sin_enc = torch.sin(angles).reshape(*xyz_f.shape[:-1], -1)
    cos_enc = torch.cos(angles).reshape(*xyz_f.shape[:-1], -1)
    return torch.cat([xyz_f, sin_enc, cos_enc], dim=-1)


def _global_scale_pe(xyz: torch.Tensor, num_freqs: int = 6) -> torch.Tensor:
    """Encode global object metric bbox extents (3) + max radius (1) into same dim as _metric_fourier_pe."""
    xyz_f = xyz.float()  # (B, N, 3)
    extents = xyz_f.amax(dim=1) - xyz_f.amin(dim=1)  # (B, 3)
    centroid = xyz_f.mean(dim=1, keepdim=True)
    max_r = torch.linalg.norm(xyz_f - centroid, dim=-1).amax(dim=1, keepdim=True)  # (B, 1)
    # Encode extents with identical 3D sinusoidal PE (39 dims), then replace raw xyz slot with
    # extents and scale-aware log/radius info? Even cleaner: directly use _metric_fourier_pe(extents)
    # and add max_r into raw-extents + sin/cos so dim matches 3 + 6*num_freqs exactly.
    pe = _metric_fourier_pe(extents, num_freqs=num_freqs)  # (B, 39)
    # Blend max_r into last two unused/high-freq or keep pure extents PE (extents already determine bbox + scale!)
    # Replace nothing; extents (dx, dy, dz) in physical units is exact & clean.
    _ = max_r
    return pe.unsqueeze(1)  # (B, 1, 3 + 6*num_freqs)


class UtoniaPointEncoder(nn.Module):
    """Multi-scale Utonia (PTv3) encoder producing fixed-length LLM point tokens.

    Pipeline:
      1. Pure-GPU batched voxel grid sampling in FP32 at fixed physical ``grid_size``
         (preserving exact metric scale; zero per-object unit-sphere normalization).
      2. Utonia PTv3 hierarchical 5-stage sparse-conv + 3D-RoPE attention forward.
      3. Multi-scale upcast (default ``upcast_levels=2``: concat stages 4, 3, 2,
         matching Utonia's official manipulation & object recipes) back to input points.
      4. FP32 FPS sampling of ``num_tokens`` anchor centers + local ``k``-NN pooling
         of multi-scale features, plus 1 global summary token -> ``(B, num_tokens + 1, out_dim)``.
    """

    def __init__(
        self,
        variant: str = "utonia",
        num_tokens: int = 256,
        grid_size: float = 0.01,
        coord_scale: float = 1.0,
        upcast_levels: int = 2,
        pool_k: int = 16,
        apply_z_positive: bool = True,
        estimate_normals: bool = False,
        add_metric_pe: bool = False,
        add_normal_pe: bool = False,
        metric_pe_freqs: int = 6,
        drop_path: float = 0.0,
        custom_config: Optional[dict] = None,
    ):
        super().__init__()
        if variant not in UTONIA_PRESETS:
            raise ValueError(f"Unknown Utonia variant {variant!r}; expected one of {list(UTONIA_PRESETS)}")

        cfg = dict(UTONIA_PRESETS[variant])
        cfg["drop_path"] = float(drop_path)
        if custom_config:
            cfg.update(custom_config)

        self.variant = variant
        self.num_tokens = int(num_tokens)
        self.grid_size = float(grid_size)
        self.coord_scale = float(coord_scale)
        self.upcast_levels = int(upcast_levels)
        self.pool_k = int(pool_k)
        self.apply_z_positive = bool(apply_z_positive)
        self.estimate_normals = bool(estimate_normals)
        self.add_metric_pe = bool(add_metric_pe)
        self.add_normal_pe = bool(add_normal_pe)
        self.metric_pe_freqs = int(metric_pe_freqs)
        self.point_dims = 6
        self.expects_fp32_input = True

        self.backbone = PointTransformerV3(**cfg)
        enc_channels = cfg["enc_channels"]
        assert 0 <= self.upcast_levels < len(enc_channels), (
            f"upcast_levels={self.upcast_levels} must be in [0, {len(enc_channels) - 1}]"
        )
        # Multi-scale concat of deepest (upcast_levels + 1) stages
        self.feat_dim = sum(enc_channels[len(enc_channels) - 1 - self.upcast_levels :])
        self.metric_pe_dim = (3 + 6 * self.metric_pe_freqs) if self.add_metric_pe else 0
        self.normal_pe_dim = 3 if self.add_normal_pe else 0
        self.out_dim = self.feat_dim + self.metric_pe_dim + self.normal_pe_dim
        self.point_token_len = self.num_tokens + 1

    def load_checkpoint(self, ckpt_path: str):
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Utonia checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        incompatible = self.backbone.load_state_dict(state_dict, strict=True)
        logger.info(
            f"Loaded Utonia ({self.variant}) checkpoint from {ckpt_path} "
            f"(missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)})."
        )

    def _prepare_batched_point_dict(
        self, pts: torch.Tensor, target_dtype: torch.dtype
    ) -> Tuple[dict, torch.Tensor, torch.Tensor]:
        """Pure-GPU batched voxelization in FP32.

        Returns:
            data_dict: input dict for ``PointTransformerV3``.
            xyz_orig: ``(B, N, 3)`` FP32 input coordinates (unshifted).
            grid_inverse: ``(B * N,)`` LongTensor mapping voxel features back to all ``B * N`` points.
        """
        B, N, C = pts.shape
        device = pts.device
        xyz_orig = pts[..., :3].float()  # (B, N, 3)

        # Prepare color in [0, 1] (or zeros if absent / all-zero)
        if C >= 6:
            color = pts[..., 3:6].float()
            color = torch.where(color.max() > 1.5, color / 255.0, color)
        else:
            color = torch.zeros_like(xyz_orig)

        # Optional GPU PCA surface normals
        if self.estimate_normals or self.add_normal_pe:
            normal = _estimate_normals_chunked(xyz_orig, k=16)
        else:
            normal = torch.zeros_like(xyz_orig)

        # Apply fixed global physical scale (preserves exact relative & metric sizes!)
        coord = xyz_orig * self.coord_scale  # (B, N, 3) FP32

        # Translation-only CenterShift (matching Utonia pretraining convention: x,y centered, z>=0)
        if self.apply_z_positive:
            c_min = coord.amin(dim=1, keepdim=True)
            c_max = coord.amax(dim=1, keepdim=True)
            shift = torch.cat(
                [0.5 * (c_min[..., :2] + c_max[..., :2]), c_min[..., 2:3]], dim=-1
            )
            coord = coord - shift

        # Per-sample grid coordinates in FP32 (translation-invariant, metric grid_size)
        c_min = coord.amin(dim=1, keepdim=True)
        grid_coord = torch.div(
            coord - c_min, self.grid_size, rounding_mode="trunc"
        ).to(torch.int64)  # (B, N, 3), non-negative

        # Flatten batch and pack (batch_id, gx, gy, gz) for single-pass GPU voxelization
        batch_ids = (
            torch.arange(B, device=device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(B, N)
            .reshape(-1)
        )
        grid_flat = grid_coord.reshape(B * N, 3)
        keys = torch.cat([batch_ids.unsqueeze(1), grid_flat], dim=1)  # (B*N, 4)

        uniq_keys, grid_inverse = torch.unique(keys, sorted=True, return_inverse=True, dim=0)
        M = uniq_keys.shape[0]
        uniq_batch = uniq_keys[:, 0]
        uniq_grid_coord = uniq_keys[:, 1:].to(torch.int32)

        # Average coord and 9-ch feat per voxel (deterministic, pure GPU, zero point-dropping)
        coord_flat = coord.reshape(B * N, 3)
        vox_normal_in = normal if self.estimate_normals else torch.zeros_like(xyz_orig)
        feat_flat = torch.cat([coord_flat, color.reshape(B * N, 3), vox_normal_in.reshape(B * N, 3)], dim=-1)  # (B*N, 9)

        idx3 = grid_inverse.unsqueeze(1).expand(-1, 3)
        idx9 = grid_inverse.unsqueeze(1).expand(-1, 9)
        vox_coord = torch.empty((M, 3), device=device, dtype=torch.float32)
        vox_coord.scatter_reduce_(0, idx3, coord_flat, reduce="mean", include_self=False)
        vox_feat = torch.empty((M, 9), device=device, dtype=torch.float32)
        vox_feat.scatter_reduce_(0, idx9, feat_flat, reduce="mean", include_self=False)

        data_dict = {
            "coord": vox_coord,  # keep FP32 for Point3DRoPE & pooling!
            "grid_coord": uniq_grid_coord,
            "feat": vox_feat.to(dtype=target_dtype),
            "batch": uniq_batch,
            "grid_size": self.grid_size,
        }
        return data_dict, xyz_orig, normal, grid_inverse

    def forward(
        self, pts: torch.Tensor, return_centers: bool = False
    ):
        """Encode point cloud batch ``pts: (B, N, 3|6)`` -> ``(B, num_tokens + 1, out_dim)``."""
        B, N, _ = pts.shape
        param_dtype = next(self.backbone.parameters()).dtype
        data_dict, xyz_orig, normal_orig, grid_inverse = self._prepare_batched_point_dict(pts, target_dtype=param_dtype)

        point = self.backbone(data_dict)

        # Official Utonia multi-scale upcast: concat top (upcast_levels + 1) stages,
        # then propagate features back up to Stage 0 voxel resolution.
        for _ in range(self.upcast_levels):
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        while "pooling_parent" in point.keys():
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = point.feat[inverse]
            point = parent

        # Map voxel features back to all N input points: (B, N, feat_dim)
        full_feat = point.feat[grid_inverse].view(B, N, self.feat_dim)

        # FP32 FPS to select fixed G anchor centers & local k-NN pooling
        G = min(self.num_tokens, N)
        # Autocast would otherwise lower the FP32 distance matmul in knn_point.
        with torch.no_grad(), torch.autocast(device_type=pts.device.type, enabled=False):
            centers = fps(xyz_orig, G)  # (B, G, 3) FP32
            k_eff = min(self.pool_k, N)
            knn_idx = knn_point(k_eff, xyz_orig, centers)  # (B, G, k)

        batch_idx = torch.arange(B, device=pts.device).view(B, 1, 1)
        local_nbrs = full_feat[batch_idx, knn_idx]  # (B, G, k, feat_dim)
        local_tokens = local_nbrs.mean(dim=2)  # (B, G, feat_dim)
        global_token = full_feat.mean(dim=1, keepdim=True)  # (B, 1, feat_dim)

        if self.add_metric_pe:
            local_pe = _metric_fourier_pe(centers, num_freqs=self.metric_pe_freqs).to(dtype=local_tokens.dtype)
            global_pe = _global_scale_pe(xyz_orig, num_freqs=self.metric_pe_freqs).to(dtype=global_token.dtype)
            local_tokens = torch.cat([local_tokens, local_pe], dim=-1)
            global_token = torch.cat([global_token, global_pe], dim=-1)

        if self.add_normal_pe:
            # Explicit pooled outward surface normal per FPS anchor (direct contact-orientation cue!)
            local_n = normal_orig[batch_idx, knn_idx].mean(dim=2)  # (B, G, 3) FP32
            local_n = torch.nn.functional.normalize(local_n, dim=-1, eps=1e-6).to(dtype=local_tokens.dtype)
            global_n = torch.nn.functional.normalize(normal_orig.mean(dim=1, keepdim=True), dim=-1, eps=1e-6).to(dtype=global_token.dtype)
            local_tokens = torch.cat([local_tokens, local_n], dim=-1)
            global_token = torch.cat([global_token, global_n], dim=-1)

        tokens = torch.cat([global_token, local_tokens], dim=1)  # (B, G + 1, out_dim)
        if return_centers:
            return tokens, centers
        return tokens
