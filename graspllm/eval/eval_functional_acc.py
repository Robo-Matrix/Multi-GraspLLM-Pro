"""Part-level Functional Accuracy evaluation for Multi-GraspLLM.

Measures the probability that a generated grasp actually contacts the target
object part specified in the language instruction (e.g., grasping the *handle*
vs the *blade* of a knife, or the *brim* vs *crown* of a cap) across all 5
robotic hands (allegro, shadow, barrett, jaco, panda).

How part ground truth is constructed (zero external annotations required):
  Multi-GraspSet provides part/contact labels for ~84% of objects (>= 2 distinct
  functional parts per object, e.g., handle vs body/blade). For each multi-part
  object, we run DifferentiableHandFK on GT grasps of each part p in P to obtain:
    1) Per-point object part labels on the 8,192 object surface points via
       nearest GT-part hand-surface proximity (part_label(x) = argmin_p d(x, G_p)).
    2) Per-part GT hand surface point clouds for Chamfer comparison.

For every multi-part object, we evaluate **counterfactually** across ALL parts
p in P on the exact same object and report:
  - ContactFuncAcc : P(majority contacted object part == target_part & contact <= 5cm)
  - NearestPartAcc : P(argmin_p min_{g in G_p} CD(V_pred, V_gt(g)) == target_part)
  - TargetRatio    : fraction of contacted object points belonging to target_part
  - AllPartsAcc    : P(ALL distinct parts of the same object are grasped correctly;
                     penalizes mode collapse onto a single dominant part!)
  - Chance         : random baseline 1 / |P|

Usage:
    # 1. Sanity check on held-out GT grasps (positive & swapped-part negative control):
    python graspllm/eval/eval_functional_acc.py --gt_sanity_check --max_objs_per_hand 15

    # 2. Evaluate a trained Multi-GraspLLM checkpoint:
    python graspllm/eval/eval_functional_acc.py \
        --model_path outputs/.../stage2/checkpoint-5435 \
        --hands allegro shadow barrett jaco panda \
        --instruction_level mid --max_objs_per_hand 20 \
        --save_json /tmp/func_acc.json
"""

import argparse
import json
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from graspllm.data.grasp_dataset import (
    _clean_object_name,
    _extract_part_name,
    _theta_from_dex_angle,
    _theta_from_panda_pose,
    load_object_provenance_index,
    resolve_hand_model_root,
)
from graspllm.eval.grasp_inference import (
    VECTOR_GUIDANCE_DEFAULTS,
    generate_for_pointcloud,
    load_model_and_tokenizer,
)
from graspllm.model.grasp_modules import HAND_NAMES
from graspllm.model.physics_guidance import DifferentiableHandFK, PhysicsGuidance


def _subsample_pts(pts: torch.Tensor, max_n: int) -> torch.Tensor:
    if pts.shape[0] <= max_n:
        return pts
    idx = torch.linspace(0, pts.shape[0] - 1, max_n, device=pts.device).long()
    return pts[idx]


def _chamfer_batch_cm(v_pred: torch.Tensor, v_gts: torch.Tensor) -> torch.Tensor:
    """Symmetric Chamfer distance (cm) between v_pred (Nv,3) and v_gts (M,Nv,3)."""
    # v_pred: (1, Nv, 3), v_gts: (M, Nv, 3) -> d: (M, Nv, Nv)
    d = torch.cdist(v_pred.unsqueeze(0).expand(v_gts.shape[0], -1, -1), v_gts)
    cd = 0.5 * (d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1))
    return cd * 100.0  # (M,)


def _collect_multipart_objects(
    data_root: str,
    hand_name: str,
    split: str = "val",
    split_ratio: float = 0.95,
    min_grasps_per_part: int = 3,
    max_gt_per_part: int = 32,
) -> List[Dict]:
    """Return multi-part objects (>=2 parts, each with >=min_grasps_per_part GT grasps)."""
    meta_path = os.path.join(data_root, "mid-level-data", f"{hand_name}.pkl")
    pc_dir = os.path.join(data_root, "pc_8192")
    avail_pcs = set(os.listdir(pc_dir))
    obj_prov = load_object_provenance_index(data_root)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    # Deterministic object-level or sample-level split matching GraspDataset
    obj_codes = sorted(k for k in meta.keys() if f"{k}.npy" in avail_pcs)
    rng = np.random.RandomState(42)
    rng.shuffle(obj_codes)
    if split == "val":
        # Prefer objects from tail for val, fall back to all if small
        cut = int(split_ratio * len(obj_codes))
        val_codes = obj_codes[cut:]
        # If very few objects in 5% object split, include additional objects deterministically
        if len(val_codes) < 50:
            val_codes = obj_codes[-min(200, len(obj_codes)):]
        obj_codes = val_codes
    elif split == "train":
        cut = int(split_ratio * len(obj_codes))
        obj_codes = obj_codes[:cut]

    records = []
    for obj_code in obj_codes:
        entries = meta[obj_code]
        part_to_grasps: Dict[str, List[Tuple[np.ndarray, Optional[str]]]] = defaultdict(list)
        obj_name = _clean_object_name(obj_code, obj_prov=obj_prov)

        if hand_name == "panda":
            if not isinstance(entries, dict):
                continue
            for part_raw, poses in entries.items():
                part_name = str(part_raw).replace("_", " ").strip()
                if not part_name:
                    continue
                pose_list = list(poses.values()) if isinstance(poses, dict) else list(poses)
                for pose in pose_list:
                    try:
                        th = _theta_from_panda_pose(pose)
                    except Exception:
                        continue
                    contact = f"the gripper fingers touch the {part_name} of {obj_name}"
                    part_to_grasps[part_name].append((th, contact))
        else:
            entry_list = list(entries.values()) if isinstance(entries, dict) else list(entries)
            for entry in entry_list:
                if not isinstance(entry, dict) or "angle" not in entry:
                    continue
                ci = entry.get("contact_info")
                if isinstance(ci, (list, tuple)):
                    ci = ci[0] if len(ci) else None
                part_name = _extract_part_name(entry, ci)
                if not part_name:
                    continue
                obj_name = _clean_object_name(obj_code, entry.get("object_class"), obj_prov=obj_prov)
                try:
                    th = _theta_from_dex_angle(entry["angle"])
                except Exception:
                    continue
                part_to_grasps[part_name].append((th, ci))

        valid_parts = {
            p: gs for p, gs in part_to_grasps.items() if len(gs) >= min_grasps_per_part
        }
        if len(valid_parts) < 2:
            continue

        # Deterministically subsample per-part GT grasps (reserve index 0 for GT sanity check)
        parts_sorted = sorted(valid_parts.keys())
        trimmed = {}
        for p in parts_sorted:
            gs = valid_parts[p]
            if len(gs) > max_gt_per_part + 1:
                step = len(gs) / (max_gt_per_part + 1)
                gs = [gs[int(i * step)] for i in range(max_gt_per_part + 1)]
            trimmed[p] = gs

        records.append({
            "hand": hand_name,
            "obj_code": obj_code,
            "obj_name": obj_name,
            "parts": parts_sorted,
            "part_grasps": trimmed,
            "pc_path": os.path.join(pc_dir, f"{obj_code}.npy"),
        })
    return records


def _norm_part_label(s: str) -> str:
    return " ".join(str(s or "").lower().replace("_", " ").split())


def try_load_direct_part_ids(
    data_root: str,
    obj_code: str,
    parts: List[str],
    orig_pc_len: int,
    max_obj_pts: int = 2048,
    device: str = "cpu",
) -> Optional[torch.Tensor]:
    """Load exact ground-truth per-point part IDs from part_meshes/<obj>/pc_part_labels.npy.

    Maps raw part IDs to indices in `parts` via normalized `part_meta.json` names
    (unmapped/other parts get -1 so they are never silently absorbed into a target part).
    Returns None if direct labels are unavailable (e.g. legacy Multi-GraspSet).
    """
    lbl_path = os.path.join(data_root, "part_meshes", obj_code, "pc_part_labels.npy")
    meta_path = os.path.join(data_root, "part_meshes", obj_code, "part_meta.json")
    if not (os.path.exists(lbl_path) and os.path.exists(meta_path)):
        return None
    try:
        raw_lbl = np.load(lbl_path).astype(np.int64)
        if len(raw_lbl) != orig_pc_len:
            return None
        meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
        id_to_name = meta.get("part_id_to_name") or {}
        if not id_to_name:
            return None
    except Exception:
        return None

    part_norm_to_idx = {_norm_part_label(p): i for i, p in enumerate(parts)}
    raw_to_target: Dict[int, int] = {}
    matched_targets = set()
    for pid_str, pname in id_to_name.items():
        try:
            pid_int = int(pid_str)
        except Exception:
            continue
        pn = _norm_part_label(pname)
        if pn in part_norm_to_idx:
            t_idx = part_norm_to_idx[pn]
            raw_to_target[pid_int] = t_idx
            matched_targets.add(t_idx)

    # Require every evaluated part to be present in direct part labels
    if len(matched_targets) < len(parts):
        return None

    if orig_pc_len > max_obj_pts:
        sub_idx = np.linspace(0, orig_pc_len - 1, max_obj_pts).astype(np.int64)
        sub_raw = raw_lbl[sub_idx]
    else:
        sub_raw = raw_lbl

    mapped = np.full(len(sub_raw), -1, dtype=np.int64)
    for r_id, t_id in raw_to_target.items():
        mapped[sub_raw == r_id] = t_id

    # Verify every evaluated part has >= 5 points after subsampling
    for i in range(len(parts)):
        if int((mapped == i).sum()) < 5:
            return None
    return torch.tensor(mapped, dtype=torch.long, device=device)


@torch.no_grad()
def build_part_geometry(
    fk: DifferentiableHandFK,
    obj_xyz: torch.Tensor,
    part_grasps: Dict[str, List[Tuple[np.ndarray, Optional[str]]]],
    parts: List[str],
    device: str,
    max_hand_pts: int = 256,
    holdout_first: bool = False,
    data_root: Optional[str] = None,
    obj_code: Optional[str] = None,
):
    """Build per-part GT hand clouds and per-object-point functional part labels.

    Prefers direct GT `pc_part_labels.npy` whenever available (Pro Seen/Unseen),
    falling back to GT-grasp contact proximity proxy ONLY when direct labels are absent (MGS).
    """
    orig_len = int(obj_xyz.shape[0])
    obj_pts = _subsample_pts(obj_xyz, 2048)  # (N_o, 3)
    part_hand_clouds: Dict[str, torch.Tensor] = {}

    direct_ids = None
    if data_root and obj_code:
        direct_ids = try_load_direct_part_ids(
            data_root, obj_code, parts, orig_pc_len=orig_len, max_obj_pts=2048, device=device
        )

    part_min_dists = []
    for p in parts:
        gs = part_grasps[p][1:] if (holdout_first and len(part_grasps[p]) > 1) else part_grasps[p]
        clouds = []
        contact_score = None if direct_ids is not None else torch.zeros((obj_pts.shape[0],), device=device, dtype=torch.float32)
        for th_np, _ in gs:
            th_t = torch.tensor(th_np, dtype=torch.float32, device=device)
            verts, _ = fk.forward(th_t)
            verts = _subsample_pts(verts.float(), max_hand_pts)
            clouds.append(verts)
            if contact_score is not None:
                d_obj = torch.cdist(obj_pts, verts).min(dim=1).values  # (N_o,)
                contact_score = contact_score + torch.exp(-d_obj / 0.015)
        part_hand_clouds[p] = torch.stack(clouds, dim=0)  # (M, Nv, 3)
        if contact_score is not None:
            part_min_dists.append(contact_score / max(1, len(gs)))

    if direct_ids is not None:
        return obj_pts, part_hand_clouds, direct_ids, "direct_pc_labels"

    scores_stack = torch.stack(part_min_dists, dim=0)  # (P, N_o)
    _, obj_part_ids = scores_stack.max(dim=0)  # (N_o,)
    return obj_pts, part_hand_clouds, obj_part_ids, "gt_grasp_proxy"


@torch.no_grad()
def score_single_grasp(
    fk: DifferentiableHandFK,
    theta_pred: np.ndarray,
    target_part_idx: int,
    parts: List[str],
    obj_pts: torch.Tensor,
    part_hand_clouds: Dict[str, torch.Tensor],
    obj_part_ids: torch.Tensor,
    device: str,
    contact_thresh_m: float = 0.02,
    max_miss_dist_m: float = 0.02,
    max_hand_pts: int = 256,
) -> Dict:
    """Evaluate functional part accuracy of a single predicted grasp pose (tightened 2cm contact)."""
    th_t = torch.tensor(theta_pred, dtype=torch.float32, device=device)
    v_pred, _ = fk.forward(th_t)
    v_pred = _subsample_pts(v_pred.float(), max_hand_pts)

    # 1. Part-contact functional accuracy strictly on actual <= contact_thresh_m contact points
    d_obj = torch.cdist(obj_pts, v_pred).min(dim=1).values  # (N_o,)
    min_dist_m = float(d_obj.min().item())
    contact_mask = d_obj <= contact_thresh_m
    n_contact = int(contact_mask.sum().item())

    tgt_pts_mask = obj_part_ids == target_part_idx
    target_min_dist_m = float(d_obj[tgt_pts_mask].min().item()) if bool(tgt_pts_mask.any()) else 9.99

    if n_contact >= 4:
        c_ids = obj_part_ids[contact_mask]
        # Ignore unmapped (-1) points only in argmax over evaluated parts, but include ALL contacted
        # object points in denominator so touching an unrequested part still lowers target_ratio!
        valid_c = c_ids[c_ids >= 0]
        counts = torch.bincount(valid_c, minlength=len(parts)) if valid_c.numel() > 0 else torch.zeros(len(parts), dtype=torch.long, device=device)
        pred_part_contact_idx = int(counts.argmax().item()) if counts.max().item() > 0 else -1
        target_ratio = float((c_ids == target_part_idx).float().mean().item())
        # Strict: unique winner == target AND target part itself within contact_thresh_m (no floating 5cm hands!)
        top_count = int(counts.max().item())
        n_tied = int((counts == top_count).sum().item()) if top_count > 0 else 0
        contact_correct = (
            pred_part_contact_idx == target_part_idx
            and n_tied == 1
            and target_min_dist_m <= contact_thresh_m
        )
        # Soft30: target part itself contacted <= 2cm AND >= 30% of all contacted points belong to target
        soft_contact_correct = (target_ratio >= 0.30) and (target_min_dist_m <= contact_thresh_m)
        off_target = (target_ratio < 0.10) or (target_min_dist_m > 0.05)

        # Empirical negative-swap & dual-hit check across non-target parts on the same prediction
        other_soft_hits = []
        for q in range(len(parts)):
            if q == target_part_idx:
                continue
            q_mask = obj_part_ids == q
            q_min_d = float(d_obj[q_mask].min().item()) if bool(q_mask.any()) else 9.99
            q_ratio = float((c_ids == q).float().mean().item())
            other_soft_hits.append((q_ratio >= 0.30) and (q_min_d <= contact_thresh_m))
        neg_swap_soft30 = float(np.mean(other_soft_hits)) if other_soft_hits else 0.0
        dual_hit_soft30 = bool(soft_contact_correct and any(other_soft_hits))
    else:
        pred_part_contact_idx = -1
        target_ratio = 0.0
        contact_correct = False
        soft_contact_correct = False
        off_target = True
        neg_swap_soft30 = 0.0
        dual_hit_soft30 = False

    # 2. Nearest-GT-part Chamfer accuracy (grasp similarity reference)
    part_cds = []
    for p in parts:
        cds = _chamfer_batch_cm(v_pred, part_hand_clouds[p])
        part_cds.append(float(cds.min().item()))
    nearest_part_idx = int(np.argmin(part_cds))
    nearest_correct = (nearest_part_idx == target_part_idx)

    return {
        "target_part": parts[target_part_idx],
        "pred_part_contact": parts[pred_part_contact_idx] if pred_part_contact_idx >= 0 else "<no_contact>",
        "pred_part_nearest": parts[nearest_part_idx],
        "contact_correct": bool(contact_correct),
        "soft_contact_correct": bool(soft_contact_correct),
        "off_target": bool(off_target),
        "neg_swap_soft30": float(neg_swap_soft30),
        "dual_hit_soft30": bool(dual_hit_soft30),
        "nearest_correct": bool(nearest_correct),
        "target_ratio": target_ratio,
        "min_dist_cm": min_dist_m * 100.0,
        "target_min_dist_cm": target_min_dist_m * 100.0,
        "n_contact_pts": n_contact,
        "cd_target_cm": part_cds[target_part_idx],
        "cd_best_any_cm": min(part_cds),
        "num_parts": len(parts),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate Part-Level Functional Accuracy for Multi-GraspLLM")
    ap.add_argument("--model_path", default=None, help="Path to trained Multi-GraspLLM checkpoint")
    ap.add_argument("--data_root", default=os.environ.get("GRASPLLM_DATA_ROOT", "./data/Multi-GraspSet-16M-pro/eval_seen"))
    ap.add_argument("--hands", nargs="+", default=list(HAND_NAMES), choices=HAND_NAMES)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--instruction_level", default="mid", choices=["mid", "high"],
                    help="'mid' prompts with target part name; 'high' prompts with target part contact_info")
    ap.add_argument("--max_objs_per_hand", type=int, default=20,
                    help="Number of multi-part objects to test per hand (each tested across ALL its parts)")
    ap.add_argument("--max_gt_per_part", type=int, default=32)
    ap.add_argument("--num_steps", type=int, default=10)
    ap.add_argument(
        "--vector_guidance",
        action="store_true",
        help="Master switch: enable 100%% pure point-cloud Vector Guidance preset (Hand-Hull SDF + Consensus-Medoid Best-of-12 + 10-step bounded polish; zero object mesh)",
    )
    ap.add_argument("--guidance_scale", type=float, default=0.0)
    ap.add_argument("--guidance_steps", type=int, default=1)
    ap.add_argument("--lambda_pen", type=float, default=None)
    ap.add_argument("--guidance_mode", default=None, choices=["paper", "sota"])
    ap.add_argument("--guidance_refine_steps", type=int, default=None)
    ap.add_argument("--w_contact", type=float, default=None)
    ap.add_argument("--w_fc", type=float, default=None)
    ap.add_argument("--w_prior", type=float, default=None)
    ap.add_argument("--best_of_k", type=int, default=None,
                    help="Batched Best-of-K on-manifold physics energy reranking (single LLM pass)")
    ap.add_argument("--pc_only_guidance", action="store_true",
                    help="100%% pure point-cloud guidance (zero object mesh)")
    ap.add_argument("--contact_thresh_cm", type=float, default=2.0)
    ap.add_argument("--max_miss_dist_cm", type=float, default=2.0)
    ap.add_argument("--clean_manifest_json", default=None)
    ap.add_argument("--clean_manifest_split", default=None, choices=["seen", "unseen", "unseen_strict14", "mgs"])
    ap.add_argument("--gt_sanity_check", action="store_true",
                    help="Run positive (held-out GT) & negative (swapped part GT) sanity check without loading LLM")
    ap.add_argument("--save_json", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.vector_guidance:
        args.pc_only_guidance = True
        args.guidance_mode = args.guidance_mode or VECTOR_GUIDANCE_DEFAULTS["guidance_mode"]
        args.best_of_k = args.best_of_k if args.best_of_k is not None else VECTOR_GUIDANCE_DEFAULTS["num_samples"]
        args.guidance_refine_steps = args.guidance_refine_steps if args.guidance_refine_steps is not None else VECTOR_GUIDANCE_DEFAULTS["guidance_refine_steps"]
        args.lambda_pen = args.lambda_pen if args.lambda_pen is not None else VECTOR_GUIDANCE_DEFAULTS["lambda_pen"]
        args.w_contact = args.w_contact if args.w_contact is not None else VECTOR_GUIDANCE_DEFAULTS["w_contact"]
        args.w_fc = args.w_fc if args.w_fc is not None else VECTOR_GUIDANCE_DEFAULTS["w_fc"]
        args.w_prior = args.w_prior if args.w_prior is not None else VECTOR_GUIDANCE_DEFAULTS["w_prior"]
    else:
        args.guidance_mode = args.guidance_mode or "paper"
        args.best_of_k = args.best_of_k if args.best_of_k is not None else 1
        args.guidance_refine_steps = args.guidance_refine_steps if args.guidance_refine_steps is not None else 0
        args.lambda_pen = args.lambda_pen if args.lambda_pen is not None else 5.0
        args.w_contact = args.w_contact if args.w_contact is not None else 1.0
        args.w_fc = args.w_fc if args.w_fc is not None else 0.015
        args.w_prior = args.w_prior if args.w_prior is not None else 2.0

    if not args.gt_sanity_check and not args.model_path:
        ap.error("--model_path is required unless --gt_sanity_check is set.")

    model, tokenizer = (None, None)
    if not args.gt_sanity_check:
        model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)

    hand_model_root = resolve_hand_model_root(args.data_root)
    mesh_dir = os.path.join(args.data_root, "Mesh_nor")

    summary_by_hand = {}
    all_records = []

    allow_objs = None
    ban_objs = None
    if args.clean_manifest_json and args.clean_manifest_split and os.path.exists(args.clean_manifest_json):
        cm = json.loads(open(args.clean_manifest_json, "r", encoding="utf-8").read())
        if args.clean_manifest_split == "seen":
            allow_objs = set(cm["seen"]["clean_objects"])
        elif args.clean_manifest_split == "unseen":
            allow_objs = set(cm["unseen"]["clean_objects"])
        elif args.clean_manifest_split == "unseen_strict14":
            allow_objs = set(cm["unseen"]["strict_non_synonym_clean_objects"])
        elif args.clean_manifest_split == "mgs":
            ban_objs = set(cm.get("mgs_val_excluded_near_dupes_of_pro", []))

    for hand_name in args.hands:
        objs = _collect_multipart_objects(
            args.data_root, hand_name, split=args.split, max_gt_per_part=args.max_gt_per_part
        )
        if allow_objs is not None:
            objs = [o for o in objs if o["obj_code"] in allow_objs]
        if ban_objs is not None:
            objs = [o for o in objs if o["obj_code"] not in ban_objs]
        objs = objs[:args.max_objs_per_hand]
        if not objs:
            print(f"[FuncAcc] {hand_name}: no multi-part objects found, skipping.")
            continue

        fk = DifferentiableHandFK(hand_name, hand_model_root, device=args.device)
        per_hand = {
            "contact_acc": [], "soft_contact_acc": [], "off_target": [],
            "neg_swap_soft30": [], "dual_hit_soft30": [], "direct_label_used": [],
            "nearest_acc": [], "target_ratio": [],
            "all_parts_contact": [], "all_parts_soft": [], "all_parts_nearest": [],
            "cf_wrist_shift_cm": [],
            "chance": [], "cd_target_cm": [], "min_dist_cm": [],
            "neg_contact_acc": [],
        }

        for rec in objs:
            pc = np.load(rec["pc_path"])
            obj_xyz = torch.tensor(pc[:, :3], dtype=torch.float32, device=args.device)
            parts = rec["parts"]
            obj_pts, part_clouds, obj_part_ids, label_src = build_part_geometry(
                fk, obj_xyz, rec["part_grasps"], parts, device=args.device,
                holdout_first=args.gt_sanity_check,
                data_root=args.data_root,
                obj_code=rec["obj_code"],
            )

            mesh_path = os.path.join(mesh_dir, f"{rec['obj_code']}.obj")
            if not os.path.exists(mesh_path):
                mesh_path = None

            pg = None
            if (not args.gt_sanity_check) and (
                args.guidance_scale > 0.0 or args.guidance_refine_steps > 0 or args.best_of_k > 1
            ):
                pg = PhysicsGuidance(
                    hand_name=hand_name,
                    hand_model_root=hand_model_root,
                    object_mesh_path=None if args.pc_only_guidance else mesh_path,
                    object_points=pc[:, :3],
                    lambda_pen=args.lambda_pen,
                    device=args.device,
                    guidance_mode=args.guidance_mode,
                    w_contact=args.w_contact,
                    w_fc=args.w_fc,
                    w_prior=args.w_prior,
                    fk=fk,
                )

            obj_contact_hits = []
            obj_soft_hits = []
            obj_nearest_hits = []
            obj_wrists = []
            for pi, part_name in enumerate(parts):
                gt_theta, gt_contact = rec["part_grasps"][part_name][0]
                if args.gt_sanity_check:
                    pred_theta = gt_theta
                else:
                    out = generate_for_pointcloud(
                        model, tokenizer, pc, hand_name, rec["obj_name"],
                        part=part_name if args.instruction_level == "mid" else None,
                        contact=gt_contact if args.instruction_level == "high" else None,
                        num_steps=args.num_steps,
                        device=args.device,
                        mesh_file=None if args.pc_only_guidance else mesh_path,
                        hand_model_root=hand_model_root,
                        guidance_scale=args.guidance_scale,
                        guidance_steps=args.guidance_steps,
                        lambda_pen=args.lambda_pen,
                        guidance_mode=args.guidance_mode,
                        guidance_refine_steps=args.guidance_refine_steps,
                        w_contact=args.w_contact,
                        w_fc=args.w_fc,
                        w_prior=args.w_prior,
                        guidance_obj=pg,
                        num_samples=args.best_of_k,
                    )
                    pred_theta = out["theta"]

                res = score_single_grasp(
                    fk, pred_theta, pi, parts, obj_pts, part_clouds, obj_part_ids,
                    device=args.device,
                    contact_thresh_m=args.contact_thresh_cm / 100.0,
                    max_miss_dist_m=args.max_miss_dist_cm / 100.0,
                )
                per_hand["contact_acc"].append(float(res["contact_correct"]))
                per_hand["soft_contact_acc"].append(float(res["soft_contact_correct"]))
                per_hand["off_target"].append(float(res["off_target"]))
                per_hand["neg_swap_soft30"].append(float(res["neg_swap_soft30"]))
                per_hand["dual_hit_soft30"].append(float(res["dual_hit_soft30"]))
                per_hand["direct_label_used"].append(float(label_src == "direct_pc_labels"))
                per_hand["nearest_acc"].append(float(res["nearest_correct"]))
                per_hand["target_ratio"].append(res["target_ratio"])
                per_hand["chance"].append(1.0 / len(parts))
                per_hand["cd_target_cm"].append(res["cd_target_cm"])
                per_hand["min_dist_cm"].append(res["min_dist_cm"])
                obj_contact_hits.append(res["contact_correct"])
                obj_soft_hits.append(res["soft_contact_correct"])
                obj_nearest_hits.append(res["nearest_correct"])
                obj_wrists.append(np.asarray(pred_theta, dtype=np.float32)[:3])

                if args.gt_sanity_check:
                    wrong_pi = (pi + 1) % len(parts)
                    wrong_theta, _ = rec["part_grasps"][parts[wrong_pi]][0]
                    neg = score_single_grasp(
                        fk, wrong_theta, pi, parts, obj_pts, part_clouds, obj_part_ids,
                        device=args.device,
                        contact_thresh_m=args.contact_thresh_cm / 100.0,
                        max_miss_dist_m=args.max_miss_dist_cm / 100.0,
                    )
                    per_hand["neg_contact_acc"].append(float(neg["contact_correct"]))

                all_records.append({
                    "hand": hand_name,
                    "obj_code": rec["obj_code"],
                    "obj_name": rec["obj_name"],
                    "parts": parts,
                    "label_source": label_src,
                    "theta": np.asarray(pred_theta, dtype=np.float32).tolist(),
                    **res,
                })

            per_hand["all_parts_contact"].append(float(all(obj_contact_hits)))
            per_hand["all_parts_soft"].append(float(all(obj_soft_hits)))
            per_hand["all_parts_nearest"].append(float(all(obj_nearest_hits)))
            if len(obj_wrists) >= 2:
                pair_dists = [
                    float(np.linalg.norm(obj_wrists[a] - obj_wrists[b]) * 100.0)
                    for a in range(len(obj_wrists))
                    for b in range(a + 1, len(obj_wrists))
                ]
                per_hand["cf_wrist_shift_cm"].append(float(np.mean(pair_dists)))

        strict_pct = float(np.mean(per_hand["contact_acc"])) * 100.0
        soft_pct = float(np.mean(per_hand["soft_contact_acc"])) * 100.0
        neg_soft_pct = float(np.mean(per_hand["neg_swap_soft30"])) * 100.0
        dual_hit_pct = float(np.mean(per_hand["dual_hit_soft30"])) * 100.0
        chance_pct = float(np.mean(per_hand["chance"])) * 100.0
        denom_s = max(1e-6, 100.0 - chance_pct)
        denom_f = max(1e-6, 100.0 - neg_soft_pct)
        summary_by_hand[hand_name] = {
            "n_objs": len(objs),
            "n_queries": len(per_hand["contact_acc"]),
            "direct_label_frac": float(np.mean(per_hand["direct_label_used"])) * 100.0,
            "contact_func_acc": strict_pct,
            "soft_contact_acc": soft_pct,
            "neg_swap_soft30_baseline": neg_soft_pct,
            "dual_hit_soft30_rate": dual_hit_pct,
            "off_target_rate": float(np.mean(per_hand["off_target"])) * 100.0,
            "norm_lift_strict": (strict_pct - chance_pct) / denom_s * 100.0,
            "norm_lift_soft": (soft_pct - neg_soft_pct) / denom_f * 100.0,
            "nearest_part_acc": float(np.mean(per_hand["nearest_acc"])) * 100.0,
            "all_parts_acc": float(np.mean(per_hand["all_parts_contact"])) * 100.0,
            "all_parts_soft_acc": float(np.mean(per_hand["all_parts_soft"])) * 100.0,
            "cf_wrist_shift_cm": float(np.mean(per_hand["cf_wrist_shift_cm"])) if per_hand["cf_wrist_shift_cm"] else 0.0,
            "target_contact_ratio": float(np.mean(per_hand["target_ratio"])) * 100.0,
            "chance_acc": chance_pct,
            "cd_target_cm": float(np.mean(per_hand["cd_target_cm"])),
            "min_dist_cm": float(np.mean(per_hand["min_dist_cm"])),
            **(
                {"neg_swapped_acc": float(np.mean(per_hand["neg_contact_acc"])) * 100.0}
                if per_hand["neg_contact_acc"] else {}
            ),
        }

    tag = "GT SANITY CHECK" if args.gt_sanity_check else f"level={args.instruction_level}"
    print(f"\n================ Functional Part Accuracy ({tag}) ================")
    for h in args.hands:
        if h not in summary_by_hand:
            continue
        s = summary_by_hand[h]
        neg_str = f" | NegSwap={s['neg_swapped_acc']:5.1f}%" if "neg_swapped_acc" in s else ""
        print(
            f"  {h:8s} (objs={s['n_objs']:2d}, q={s['n_queries']:3d}) | "
            f"Strict={s['contact_func_acc']:5.1f}% | Soft30={s['soft_contact_acc']:5.1f}% | "
            f"OffTgt={s['off_target_rate']:4.1f}% | NearGT={s['nearest_part_acc']:5.1f}% | "
            f"AllP(S/Soft)={s['all_parts_acc']:4.1f}/{s['all_parts_soft_acc']:4.1f}% | "
            f"dShift={s['cf_wrist_shift_cm']:4.1f}cm | Chance={s['chance_acc']:4.1f}%{neg_str}"
        )
    if summary_by_hand:
        vals = list(summary_by_hand.values())
        neg_avg = ""
        if all("neg_swapped_acc" in v for v in vals):
            neg_avg = f" | NegSwap={np.mean([v['neg_swapped_acc'] for v in vals]):5.1f}%"
        print(
            f"  {'AVG':8s}                 | "
            f"Strict={np.mean([v['contact_func_acc'] for v in vals]):5.1f}% | "
            f"Soft30={np.mean([v['soft_contact_acc'] for v in vals]):5.1f}% | "
            f"OffTgt={np.mean([v['off_target_rate'] for v in vals]):4.1f}% | "
            f"NearGT={np.mean([v['nearest_part_acc'] for v in vals]):5.1f}% | "
            f"AllP(S/Soft)={np.mean([v['all_parts_acc'] for v in vals]):4.1f}/{np.mean([v['all_parts_soft_acc'] for v in vals]):4.1f}% | "
            f"dShift={np.mean([v['cf_wrist_shift_cm'] for v in vals]):4.1f}cm | "
            f"Chance={np.mean([v['chance_acc'] for v in vals]):4.1f}%{neg_avg}"
        )

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary_by_hand, "records": all_records}, f, indent=2)
        print(f"[FuncAcc] Saved detailed results to {args.save_json}")


if __name__ == "__main__":
    main()
