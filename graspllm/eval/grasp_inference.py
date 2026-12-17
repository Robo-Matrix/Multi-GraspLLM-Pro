"""Inference for Multi-GraspLLM: generate grasp poses for a point cloud + hand + instruction.

Supports:
  - Both LLaMA/Vicuna and Qwen3.5 (2B/4B) checkpoints (auto-detected)
  - 10-step Euler ODE flow-matching integration (Sec. 4.5)
  - One-switch 100% pure point-cloud Vector Guidance (``--vector_guidance`` /
    ``vector_guidance=True``): Hand-Link Convex-Hull Analytical SDF + Consensus-Medoid
    Best-of-12 + 10-step joint-bounded do-no-harm manifold polish. Requires ONLY raw
    ``(N, 3)`` point clouds (zero object mesh, zero object normals).
"""

import argparse
import json
import os
import time
from typing import Optional

import numpy as np
import torch
import transformers

from graspllm import conversation as conversation_lib
from graspllm.data.grasp_dataset import (
    HAND_DISPLAY,
    format_object_size_tag,
    format_point_tokens,
    scale_pointcloud,
)
from graspllm.model import DifferentiableHandFK, PhysicsGuidance, detect_backbone_type, load_graspllm_model
from graspllm.model.grasp_modules import (
    HAND_NAMES,
    HAND_NAME_TO_ID,
    HAND_SPECS,
    hand_dof,
    rot6d_to_matrix,
)

# Module-level FK cache (avoids re-parsing URDF & convex hulls across repeated inference calls)
_FK_CACHE = {}


def _get_cached_fk(hand_name: str, hand_model_root: str, device: str) -> DifferentiableHandFK:
    key = (hand_name, os.path.abspath(hand_model_root), str(device))
    fk = _FK_CACHE.get(key)
    if fk is None:
        fk = DifferentiableHandFK(hand_name, hand_model_root, device=device)
        _FK_CACHE[key] = fk
    return fk


# Default pure point-cloud SOTA Vector Guidance preset (activated by vector_guidance=True)
VECTOR_GUIDANCE_DEFAULTS = dict(
    guidance_mode="sota",
    num_samples=12,
    guidance_scale=0.0,
    guidance_steps=1,
    guidance_refine_steps=10,
    lambda_pen=3.0,
    w_contact=1.5,
    w_fc=0.015,
    w_prior=2.0,
)


def pc_norm(pc):
    centroid = np.mean(pc[:, :3], axis=0)
    xyz = pc[:, :3] - centroid
    m = np.max(np.sqrt(np.sum(xyz ** 2, axis=1)))
    m = m if m > 1e-6 else 1.0
    return xyz / m, centroid, m


def build_input_ids(
    tokenizer,
    point_backbone_config,
    hand_name: str,
    object_name: str,
    part: Optional[str] = None,
    contact: Optional[str] = None,
    conv_template: str = "vicuna_v1_1",
    size_tag: Optional[str] = None,
):
    tok = HAND_SPECS[hand_name]["token"]
    hand_disp = HAND_DISPLAY[hand_name]
    if contact:
        instr = f"{tok} Demonstrate the ideal pose of the {hand_disp} to grasp the {object_name}: {contact}"
    elif part:
        instr = f"{tok} How do you grasp the {part} of the {object_name} using the {hand_disp}?"
    else:
        instr = f"{tok} How can the {hand_disp} securely grasp the {object_name}?"

    prefix = f"<point>\n{size_tag}\n{instr}" if size_tag else f"<point>\n{instr}"
    value = format_point_tokens(prefix, point_backbone_config, "<point>")

    conv = conversation_lib.conv_templates[conv_template].copy()
    conv.messages = []
    conv.append_message(conv.roles[0], value)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    return tokenizer(prompt, return_tensors="pt").input_ids


def load_model_and_tokenizer(model_path: str, device: str = "cuda"):
    backbone_type = detect_backbone_type(model_path)
    use_fast = (backbone_type == "qwen3_5")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, use_fast=use_fast)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token

    model = load_graspllm_model(model_path).to(device).eval()
    # Critical: populate point_patch_token / default_point_patch_token in point_backbone_config
    model.initialize_tokenizer_point_backbone_config_wo_embedding(tokenizer)
    return model, tokenizer


@torch.no_grad()
def generate_for_pointcloud(
    model,
    tokenizer,
    pc,
    hand_name: str,
    object_name: str,
    part: Optional[str] = None,
    contact: Optional[str] = None,
    num_steps: int = 10,
    device: str = "cpu",
    mesh_file: Optional[str] = None,
    hand_model_root: Optional[str] = None,
    vector_guidance: bool = False,
    guidance_scale: float = 0.0,
    guidance_steps: int = 1,
    lambda_pen: Optional[float] = None,
    guidance_mode: Optional[str] = None,
    guidance_refine_steps: Optional[int] = None,
    w_contact: Optional[float] = None,
    w_fc: Optional[float] = None,
    w_prior: Optional[float] = None,
    guidance_obj=None,
    num_samples: Optional[int] = None,
    pc_only_guidance: bool = False,
):
    """Generate a grasp pose for raw point cloud ``pc: (N, >=3)``.

    Set ``vector_guidance=True`` to enable our training-free 100% pure point-cloud
    Vector Guidance (Hand-Link Convex-Hull SDF + Consensus-Medoid Best-of-12 +
    10-step joint-bounded polish; zero object mesh required).

    Returns dict with ``theta``, ``translation``, ``rotation``, ``joints``,
    ``translation_normframe``, and ``vector_guidance`` status.
    """
    if vector_guidance:
        guidance_mode = guidance_mode if guidance_mode is not None else VECTOR_GUIDANCE_DEFAULTS["guidance_mode"]
        num_samples = num_samples if num_samples is not None else VECTOR_GUIDANCE_DEFAULTS["num_samples"]
        guidance_refine_steps = (
            guidance_refine_steps
            if guidance_refine_steps is not None
            else VECTOR_GUIDANCE_DEFAULTS["guidance_refine_steps"]
        )
        lambda_pen = lambda_pen if lambda_pen is not None else VECTOR_GUIDANCE_DEFAULTS["lambda_pen"]
        w_contact = w_contact if w_contact is not None else VECTOR_GUIDANCE_DEFAULTS["w_contact"]
        w_fc = w_fc if w_fc is not None else VECTOR_GUIDANCE_DEFAULTS["w_fc"]
        w_prior = w_prior if w_prior is not None else VECTOR_GUIDANCE_DEFAULTS["w_prior"]
        pc_only_guidance = True
        if hand_model_root is None:
            hand_model_root = os.environ.get("GRASPLLM_HAND_MODEL_ROOT", "./assets/hand_model")
    else:
        guidance_mode = guidance_mode if guidance_mode is not None else "paper"
        num_samples = num_samples if num_samples is not None else 1
        guidance_refine_steps = guidance_refine_steps if guidance_refine_steps is not None else 0
        lambda_pen = lambda_pen if lambda_pen is not None else 10.0
        w_contact = w_contact if w_contact is not None else 1.0
        w_fc = w_fc if w_fc is not None else 0.015
        w_prior = w_prior if w_prior is not None else 2.0

    use_color = getattr(model.config, "use_color", False)
    normalize_pc = getattr(model.config, "normalize_pc", True)
    pc_scale_mode = getattr(
        model.config, "pc_scale_mode", "unit" if normalize_pc else "none"
    )
    pc_fixed_scale = float(getattr(model.config, "pc_fixed_scale", 0.20))
    include_object_size = getattr(model.config, "include_object_size", False)
    conv_template = getattr(
        model.config,
        "conv_template",
        "qwen3_5" if "qwen3_5" in getattr(model.config, "model_type", "") else "vicuna_v1_1",
    )

    pc = np.asarray(pc, dtype=np.float64)
    size_tag = format_object_size_tag(pc) if include_object_size else None
    xyz, centroid, m = scale_pointcloud(pc, pc_scale_mode, pc_fixed_scale)

    points = xyz.astype(np.float32)
    if use_color:
        color = np.zeros((points.shape[0], 3), dtype=np.float32)
        points = np.concatenate([points, color], axis=1)

    point_clouds = torch.from_numpy(points).unsqueeze(0).to(device)
    pbc = model.get_model().point_backbone_config
    if "default_point_patch_token" not in pbc:
        model.initialize_tokenizer_point_backbone_config_wo_embedding(tokenizer)

    input_ids = build_input_ids(
        tokenizer, pbc, hand_name, object_name,
        part=part, contact=contact, conv_template=conv_template, size_tag=size_tag,
    ).to(device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    hand_id = HAND_NAME_TO_ID[hand_name]

    guidance = guidance_obj
    world_transform_fn = None
    need_pg = (vector_guidance or guidance_scale > 0.0 or guidance_refine_steps > 0 or num_samples > 1)
    if need_pg and guidance is None and hand_model_root is not None:
        fk = _get_cached_fk(hand_name, hand_model_root, device=device)
        guidance = PhysicsGuidance(
            hand_name=hand_name,
            hand_model_root=hand_model_root,
            object_mesh_path=None if pc_only_guidance else mesh_file,
            object_points=pc[:, :3],
            lambda_pen=lambda_pen,
            device=device,
            fk=fk,
            guidance_mode=guidance_mode,
            w_contact=w_contact,
            w_fc=w_fc,
            w_prior=w_prior,
        )
    if guidance is not None and (guidance_scale > 0.0 or num_samples > 1):
        centroid_t = torch.tensor(centroid, dtype=torch.float32, device=device)
        m_val = float(m)

        def world_transform_fn(th_raw: torch.Tensor) -> torch.Tensor:
            trans_w = th_raw[:3] * m_val + centroid_t.to(th_raw.dtype)
            return torch.cat([trans_w, th_raw[3:]], dim=0)

    thetas = model.generate_grasp(
        input_ids=input_ids,
        attention_mask=attention_mask,
        point_clouds=point_clouds,
        hand_ids=[hand_id],
        num_steps=num_steps,
        denormalize=True,
        physics_guidance=guidance if (guidance_scale > 0.0 or num_samples > 1) else None,
        guidance_scale=guidance_scale,
        guidance_steps=guidance_steps,
        world_transform_fn=world_transform_fn,
        num_samples=num_samples,
    )
    theta = thetas[0].float()

    trans_norm = theta[:3]
    trans_world = trans_norm * m + torch.from_numpy(centroid.astype(np.float32)).to(theta.device)
    rot6d = theta[3:9]
    joints = theta[9:]
    theta_world = torch.cat([trans_world, rot6d, joints], dim=0)

    guidance_info = None
    if guidance is not None and guidance_refine_steps > 0:
        theta_world, guidance_info = guidance.refine_pose(theta_world, steps=guidance_refine_steps)
    elif guidance is not None:
        _, guidance_info = guidance.compute_loss(theta_world)

    theta_world = theta_world.cpu()
    trans_world = theta_world[:3]
    rot6d = theta_world[3:9]
    R = rot6d_to_matrix(rot6d)
    joints = theta_world[9:]
    out = dict(
        theta=theta_world.numpy(),
        translation=trans_world.numpy(),
        rotation=R.numpy(),
        joints=joints.numpy(),
        translation_normframe=trans_norm.cpu().numpy(),
        vector_guidance=bool(vector_guidance or need_pg),
    )
    if guidance_info is not None:
        out["guidance_info"] = guidance_info
    return out


def main():
    ap = argparse.ArgumentParser(description="Multi-GraspLLM inference with optional pure point-cloud Vector Guidance")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--pc_file", required=True, help="Path to a (N,3+) .npy point cloud")
    ap.add_argument("--mesh_file", default=None, help="Optional object .obj mesh (NOT required for --vector_guidance)")
    ap.add_argument(
        "--hand_model_root",
        default=os.environ.get("GRASPLLM_HAND_MODEL_ROOT", "./assets/hand_model"),
    )
    ap.add_argument("--hand", default="allegro", choices=HAND_NAMES)
    ap.add_argument("--object", default="object")
    ap.add_argument("--part", default=None)
    ap.add_argument("--contact", default=None)
    ap.add_argument("--num_steps", type=int, default=10)
    ap.add_argument(
        "--vector_guidance",
        action="store_true",
        help="Master switch: enable 100%% pure point-cloud Vector Guidance (Hand-Hull SDF + Consensus-Medoid Best-of-12 + 10-step bounded polish; zero object mesh required)",
    )
    ap.add_argument("--best_of_k", type=int, default=None, help="Override candidate count K (default 12 with --vector_guidance, else 1)")
    ap.add_argument("--guidance_refine_steps", type=int, default=None, help="Override post-ODE polish steps (default 10 with --vector_guidance, else 0)")
    ap.add_argument("--guidance_mode", default=None, choices=["paper", "sota"], help="Override guidance mode")
    ap.add_argument("--guidance_scale", type=float, default=0.0, help="Optional in-ODE guidance strength s")
    ap.add_argument("--guidance_steps", type=int, default=1, help="Final ODE steps for in-ODE guidance")
    ap.add_argument("--lambda_pen", type=float, default=None, help="Override penetration weight (default 3.0 with --vector_guidance)")
    ap.add_argument("--w_contact", type=float, default=None, help="Override contact weight (default 1.5 with --vector_guidance)")
    ap.add_argument("--w_fc", type=float, default=None, help="Override force-closure weight (default 0.015 with --vector_guidance)")
    ap.add_argument("--w_prior", type=float, default=None, help="Override trust-region anchor weight (default 2.0 with --vector_guidance)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_json", default=None, help="Optional JSON path to save predicted grasp pose")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)
    pc = np.load(args.pc_file)
    t0 = time.time()
    out = generate_for_pointcloud(
        model, tokenizer, pc, args.hand, args.object,
        part=args.part, contact=args.contact,
        num_steps=args.num_steps, device=args.device,
        mesh_file=args.mesh_file, hand_model_root=args.hand_model_root,
        vector_guidance=args.vector_guidance,
        guidance_scale=args.guidance_scale, guidance_steps=args.guidance_steps,
        lambda_pen=args.lambda_pen, guidance_mode=args.guidance_mode,
        guidance_refine_steps=args.guidance_refine_steps,
        w_contact=args.w_contact, w_fc=args.w_fc, w_prior=args.w_prior,
        num_samples=args.best_of_k,
    )
    elapsed = time.time() - t0
    print(f"hand: {args.hand} | dof: {hand_dof(args.hand)} | vector_guidance: {args.vector_guidance} | time: {elapsed:.3f}s")
    if "guidance_info" in out:
        gi = out["guidance_info"]
        print(f"guidance_info: l_phy={gi.get('l_phy', 0):.4f}, l_dist={gi.get('l_dist', 0):.4f}, l_pen={gi.get('l_pen', 0):.4f}, pc_max_pen={gi.get('max_pen_cm', 0):.2f}cm")
    print("translation (world):", out["translation"])
    print("rotation:\n", out["rotation"])
    print("joints:", out["joints"])

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        payload = {
            "hand": args.hand,
            "object": args.object,
            "part": args.part,
            "vector_guidance": args.vector_guidance,
            "elapsed_s": elapsed,
            "theta": out["theta"].tolist(),
            "translation": out["translation"].tolist(),
            "rotation": out["rotation"].tolist(),
            "joints": out["joints"].tolist(),
            **({"guidance_info": out["guidance_info"]} if "guidance_info" in out else {}),
        }
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved grasp prediction to {args.save_json}")


if __name__ == "__main__":
    main()
