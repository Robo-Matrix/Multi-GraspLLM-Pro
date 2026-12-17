"""Zero-cost post-hoc Joint Physical-Semantic Evaluator for Multi-GraspLLM.

Combines Isaac Sim 6.2 physics results (`*_isaac.json`) with per-part GT contact
geometry (`build_part_geometry` + `score_single_grasp`) on the EXACT same grasps:
  - Phys SR                 : Isaac Sim 6.2 paper_3dir stability rate
  - Clean-Pen Rate (<0.5cm) : fraction of grasps with low mesh penetration
  - Pass Slip (cm)          : mean max_slip_cm among physically stable grasps
  - Joint Phys+Sem (Strict) : P(Isaac stable AND strict argmax part hit) on multi-part objs
  - Joint Phys+Sem (Soft30) : P(Isaac stable AND target_ratio >= 30% & min_dist <= 2cm)
  - Sem|Phys (Soft30)       : P(Soft30 part hit | Isaac stable)
  - Off-Target (<10%)       : P(target_ratio < 10% or min_dist > 5cm)

Usage:
    python graspllm/eval/eval_joint_phys_sem.py \
        --isaac_json .../seen_sota_isaac.json \
        --data_root ./data/Multi-GraspSet-16M-pro/eval_seen \
        --output_json .../seen_sota_joint.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from graspllm.data.grasp_dataset import (
    _extract_part_name,
    _theta_from_dex_angle,
    _theta_from_panda_pose,
    resolve_hand_model_root,
)
from graspllm.eval.eval_functional_acc import build_part_geometry, score_single_grasp
from graspllm.model.physics_guidance import DifferentiableHandFK


def _norm_part(s: str) -> str:
    return " ".join(str(s or "").lower().replace("_", " ").split())


def _load_hand_part_grasps(
    data_root: str,
    hand_name: str,
    needed_objs: set,
    max_gt_per_part: int = 32,
) -> Dict[str, Dict[str, List[Tuple[np.ndarray, Optional[str]]]]]:
    meta_path = os.path.join(data_root, "mid-level-data", f"{hand_name}.pkl")
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    out: Dict[str, Dict[str, List[Tuple[np.ndarray, Optional[str]]]]] = {}
    for obj_code in needed_objs:
        entries = meta.get(obj_code)
        if entries is None:
            continue
        p2g: Dict[str, List[Tuple[np.ndarray, Optional[str]]]] = defaultdict(list)
        if hand_name == "panda":
            if not isinstance(entries, dict):
                continue
            for part_raw, poses in entries.items():
                pname = str(part_raw).replace("_", " ").strip()
                if not pname:
                    continue
                plist = list(poses.values()) if isinstance(poses, dict) else list(poses)
                for pose in plist:
                    try:
                        p2g[pname].append((_theta_from_panda_pose(pose), None))
                    except Exception:
                        continue
        else:
            elist = list(entries.values()) if isinstance(entries, dict) else list(entries)
            for entry in elist:
                if not isinstance(entry, dict) or "angle" not in entry:
                    continue
                ci = entry.get("contact_info")
                if isinstance(ci, (list, tuple)):
                    ci = ci[0] if len(ci) else None
                pname = _extract_part_name(entry, ci)
                if not pname:
                    continue
                try:
                    p2g[pname].append((_theta_from_dex_angle(entry["angle"]), ci))
                except Exception:
                    continue
        valid = {p: gs for p, gs in p2g.items() if len(gs) >= 2}
        if len(valid) < 2:
            continue
        trimmed = {}
        for p, gs in sorted(valid.items()):
            if len(gs) > max_gt_per_part:
                idx = np.linspace(0, len(gs) - 1, max_gt_per_part, dtype=int)
                gs = [gs[i] for i in idx]
            trimmed[p] = gs
        out[obj_code] = trimmed
    return out


def evaluate_joint(
    isaac_json: str,
    data_root: str,
    device: str = "cuda",
    contact_thresh_cm: float = 2.0,
    max_miss_dist_cm: float = 2.0,
) -> Dict:
    data = json.loads(open(isaac_json, "r", encoding="utf-8").read())
    records = data.get("results", [])
    if not records:
        return {"overall": {}, "per_hand": {}, "n_total": 0}

    hand_model_root = resolve_hand_model_root(data_root)
    pc_dir = os.path.join(data_root, "pc_8192")

    by_hand: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        by_hand[r["hand"]].append(r)

    per_hand_summary = {}
    all_phys, all_clean_pen, all_pass_slip = [], [], []
    all_mp_phys, all_mp_strict, all_mp_soft, all_mp_off = [], [], [], []
    all_mp_neg_soft, all_mp_dual, all_direct_lbl = [], [], []
    all_joint_strict, all_joint_soft = [], []
    excl_reasons = defaultdict(int)

    for hand_name, hrecs in sorted(by_hand.items()):
        needed = {r["obj_code"] for r in hrecs}
        part_map = _load_hand_part_grasps(data_root, hand_name, needed)
        fk = DifferentiableHandFK(hand_name, hand_model_root, device=device)
        geom_cache: Dict[str, Tuple] = {}

        h_phys, h_clean_pen, h_pass_slip = [], [], []
        h_mp_phys, h_mp_strict, h_mp_soft, h_mp_off = [], [], [], []
        h_mp_neg_soft, h_mp_dual, h_direct_lbl = [], [], []
        h_joint_strict, h_joint_soft = [], []

        for r in hrecs:
            sim = r.get("isaac_sim") or {}
            succ = bool(sim.get("success", False))
            h_phys.append(float(succ))
            pen = r.get("pen_cm")
            if isinstance(pen, (int, float)):
                h_clean_pen.append(float(pen < 0.5))
            if succ and isinstance(sim.get("max_slip_cm"), (int, float)):
                h_pass_slip.append(float(sim["max_slip_cm"]))

            # Never grade LOW-level open-intent prompts against an undisclosed target part!
            if r.get("instruction_level") == "low" or r.get("target_part_specified") is False:
                excl_reasons["low_level_no_target_part"] += 1
                continue

            obj_code = r["obj_code"]
            if obj_code not in part_map:
                excl_reasons["single_or_unmapped_obj"] += 1
                continue
            pc_path = os.path.join(pc_dir, f"{obj_code}.npy")
            if not os.path.exists(pc_path):
                excl_reasons["missing_pc"] += 1
                continue

            parts = sorted(part_map[obj_code].keys())
            tgt_norm = _norm_part(r.get("part_name", ""))
            if not tgt_norm:
                excl_reasons["empty_target_part"] += 1
                continue
            # Strictly exact normalized match (rejects empty / ambiguous substring collisions!)
            matches = [idx for idx, p in enumerate(parts) if _norm_part(p) == tgt_norm]
            if len(matches) != 1:
                excl_reasons["unmatched_or_ambiguous_part"] += 1
                continue
            pi = matches[0]

            if obj_code not in geom_cache:
                pc = np.load(pc_path)
                obj_xyz = torch.tensor(pc[:, :3], dtype=torch.float32, device=device)
                geom_cache[obj_code] = build_part_geometry(
                    fk, obj_xyz, part_map[obj_code], parts, device=device, holdout_first=False,
                    data_root=data_root, obj_code=obj_code,
                )
            obj_pts, part_clouds, obj_part_ids, label_src = geom_cache[obj_code]
            theta = np.asarray(r["theta"], dtype=np.float32)
            res = score_single_grasp(
                fk, theta, pi, parts, obj_pts, part_clouds, obj_part_ids,
                device=device,
                contact_thresh_m=contact_thresh_cm / 100.0,
                max_miss_dist_m=max_miss_dist_cm / 100.0,
            )
            h_mp_phys.append(float(succ))
            h_mp_strict.append(float(res["contact_correct"]))
            h_mp_soft.append(float(res["soft_contact_correct"]))
            h_mp_off.append(float(res["off_target"]))
            h_mp_neg_soft.append(float(res["neg_swap_soft30"]))
            h_mp_dual.append(float(res["dual_hit_soft30"]))
            h_direct_lbl.append(float(label_src == "direct_pc_labels"))
            h_joint_strict.append(float(succ and res["contact_correct"]))
            h_joint_soft.append(float(succ and res["soft_contact_correct"]))

        n_mp_pass = sum(h_mp_phys)
        per_hand_summary[hand_name] = {
            "n_total": len(hrecs),
            "n_multipart": len(h_mp_phys),
            "direct_label_frac": float(np.mean(h_direct_lbl)) * 100.0 if h_direct_lbl else None,
            "phys_sr": float(np.mean(h_phys)) * 100.0 if h_phys else 0.0,
            "clean_pen_rate": float(np.mean(h_clean_pen)) * 100.0 if h_clean_pen else 0.0,
            "mean_pass_slip_cm": float(np.mean(h_pass_slip)) if h_pass_slip else 0.0,
            "mp_phys_sr": float(np.mean(h_mp_phys)) * 100.0 if h_mp_phys else None,
            "sem_strict": float(np.mean(h_mp_strict)) * 100.0 if h_mp_strict else None,
            "sem_soft30": float(np.mean(h_mp_soft)) * 100.0 if h_mp_soft else None,
            "neg_swap_soft30_baseline": float(np.mean(h_mp_neg_soft)) * 100.0 if h_mp_neg_soft else None,
            "dual_hit_soft30_rate": float(np.mean(h_mp_dual)) * 100.0 if h_mp_dual else None,
            "off_target_rate": float(np.mean(h_mp_off)) * 100.0 if h_mp_off else None,
            "joint_phys_sem_strict": float(np.mean(h_joint_strict)) * 100.0 if h_joint_strict else None,
            "joint_phys_sem_soft30": float(np.mean(h_joint_soft)) * 100.0 if h_joint_soft else None,
            "sem_given_phys_soft30": (sum(h_joint_soft) / n_mp_pass * 100.0) if n_mp_pass > 0 else None,
        }

        all_phys.extend(h_phys)
        all_clean_pen.extend(h_clean_pen)
        all_pass_slip.extend(h_pass_slip)
        all_mp_phys.extend(h_mp_phys)
        all_mp_strict.extend(h_mp_strict)
        all_mp_soft.extend(h_mp_soft)
        all_mp_off.extend(h_mp_off)
        all_mp_neg_soft.extend(h_mp_neg_soft)
        all_mp_dual.extend(h_mp_dual)
        all_direct_lbl.extend(h_direct_lbl)
        all_joint_strict.extend(h_joint_strict)
        all_joint_soft.extend(h_joint_soft)

    n_mp_pass_all = sum(all_mp_phys)
    overall = {
        "n_total": len(all_phys),
        "n_multipart": len(all_mp_phys),
        "direct_label_frac": float(np.mean(all_direct_lbl)) * 100.0 if all_direct_lbl else None,
        "excluded_breakdown": dict(excl_reasons),
        "phys_sr": float(np.mean(all_phys)) * 100.0 if all_phys else 0.0,
        "clean_pen_rate": float(np.mean(all_clean_pen)) * 100.0 if all_clean_pen else 0.0,
        "mean_pass_slip_cm": float(np.mean(all_pass_slip)) if all_pass_slip else 0.0,
        "mp_phys_sr": float(np.mean(all_mp_phys)) * 100.0 if all_mp_phys else None,
        "sem_strict": float(np.mean(all_mp_strict)) * 100.0 if all_mp_strict else None,
        "sem_soft30": float(np.mean(all_mp_soft)) * 100.0 if all_mp_soft else None,
        "neg_swap_soft30_baseline": float(np.mean(all_mp_neg_soft)) * 100.0 if all_mp_neg_soft else None,
        "dual_hit_soft30_rate": float(np.mean(all_mp_dual)) * 100.0 if all_mp_dual else None,
        "off_target_rate": float(np.mean(all_mp_off)) * 100.0 if all_mp_off else None,
        "joint_phys_sem_strict": float(np.mean(all_joint_strict)) * 100.0 if all_joint_strict else None,
        "joint_phys_sem_soft30": float(np.mean(all_joint_soft)) * 100.0 if all_joint_soft else None,
        "sem_given_phys_soft30": (sum(all_joint_soft) / n_mp_pass_all * 100.0) if n_mp_pass_all > 0 else None,
    }
    return {"overall": overall, "per_hand": per_hand_summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac_json", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    res = evaluate_joint(args.isaac_json, args.data_root, device=args.device)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    ov = res["overall"]
    print(
        f"[JointEval] {os.path.basename(args.isaac_json)} | "
        f"PhysSR={ov.get('phys_sr', 0):.1f}% | CleanPen(<0.5cm)={ov.get('clean_pen_rate', 0):.1f}% | "
        f"PassSlip={ov.get('mean_pass_slip_cm', 0):.2f}cm | "
        f"MultiPart(n={ov.get('n_multipart', 0)}): "
        f"Joint(Strict/Soft30)={ov.get('joint_phys_sem_strict') or 0:.1f}%/{ov.get('joint_phys_sem_soft30') or 0:.1f}% | "
        f"Sem|Phys(Soft30)={ov.get('sem_given_phys_soft30') or 0:.1f}% | "
        f"OffTgt={ov.get('off_target_rate') or 0:.1f}%"
    )


if __name__ == "__main__":
    main()
