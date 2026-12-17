"""Quantitative grasp evaluation for Multi-GraspLLM (CoRL 2026 Sec. 5.1).

Evaluates:
  - Chamfer Distance (CD, cm): generated hand surface points vs nearest
    ground-truth grasp on the same object & hand.
  - Penetration (Pen, cm): maximum interpenetration depth into object mesh.
  - Grasp Diversity (Table 3): std of translation (delta_t, cm), rotation
    geodesic angle (delta_r, rad), and joint angles (delta_a, rad) across K
    samples per instruction.
  - Inference Time (s/sample, Table 5).

Usage:
    python graspllm/eval/eval_grasp.py \
        --model_path outputs/graspllm_qwen3_5 \
        --data_root ./data/Multi-GraspSet-16M-pro/eval_seen \
        --hands allegro barrett jaco panda \
        --max_eval 50 --num_samples_diversity 5 --guidance_scale 0.0
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from graspllm.data.grasp_dataset import GraspDataset, resolve_hand_model_root
from graspllm.eval.grasp_inference import (
    VECTOR_GUIDANCE_DEFAULTS,
    generate_for_pointcloud,
    load_model_and_tokenizer,
)
from graspllm.model.grasp_modules import HAND_NAMES, rot6d_to_matrix
from graspllm.model.physics_guidance import DifferentiableHandFK, PhysicsGuidance


def chamfer_distance_cm(pts_a: torch.Tensor, pts_b: torch.Tensor) -> float:
    """Symmetric Chamfer distance (mean L2, in cm) between two (N, 3) point clouds."""
    d = torch.cdist(pts_a.float(), pts_b.float())  # (Na, Nb)
    cd = 0.5 * (d.min(dim=1).values.mean() + d.min(dim=0).values.mean())
    return float(cd.item()) * 100.0


def rotation_geodesic_rad(r1: np.ndarray, r2: np.ndarray) -> float:
    tr = np.trace(r1.T @ r2)
    cos_val = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    return float(np.arccos(cos_val))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_root", default=os.environ.get("GRASPLLM_DATA_ROOT", "./data/Multi-GraspSet-16M-pro/eval_seen"))
    ap.add_argument("--split", default="val", choices=["val", "train", "all"],
                    help="Dataset split ('val' for Multi-GraspSet; 'all' for dedicated releases/eval_* dirs)")
    ap.add_argument("--hands", nargs="+", default=["allegro", "barrett", "jaco", "panda"])
    ap.add_argument("--instruction_level", default="high")
    ap.add_argument("--max_eval", type=int, default=50)
    ap.add_argument("--per_hand_eval", type=int, default=0, help="If >0, sample balanced N grasps per hand (overrides max_eval)")
    ap.add_argument("--max_gt_cd", type=int, default=32, help="Number of GT grasps on same (obj,hand) for nearest-GT CD")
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
    ap.add_argument("--num_samples_diversity", type=int, default=1, help="K>1 to compute Table 3 diversity")
    ap.add_argument("--best_of_k", type=int, default=None, help="If >1, sample K grasps and select lowest L_phy")
    ap.add_argument("--pc_only_guidance", action="store_true",
                    help="100%% pure point-cloud guidance (pass object_mesh_path=None to PhysicsGuidance; GT mesh used only for offline Pen metric logging)")
    ap.add_argument("--guidance_pc_noise_mm", type=float, default=0.0,
                    help="End-to-end Gaussian sensor jitter (mm) + 1%% flying outliers applied to BOTH encoder & guidance point cloud")
    ap.add_argument("--guidance_pc_num_pts", type=int, default=4096,
                    help="Number of object points fed to pure point-cloud guidance (and subsampled observation when noise>0)")
    ap.add_argument("--clean_manifest_json", default=None,
                    help="Optional eval_decontaminated_manifest.json to strictly exclude cross-split/VQA-overlapping assets")
    ap.add_argument("--clean_manifest_split", default=None,
                    choices=["seen", "unseen", "unseen_strict14", "mgs"],
                    help="Which allowlist/excludelist inside --clean_manifest_json to enforce")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducible Flow-Matching sampling")
    ap.add_argument("--save_preds", default=None, help="Optional path (.json) to save predictions for headless Isaac Sim eval")
    ap.add_argument("--save_metrics_json", default=None, help="Optional path (.json) to save aggregated CD/Pen/Time summary")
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
        args.lambda_pen = args.lambda_pen if args.lambda_pen is not None else 10.0
        args.w_contact = args.w_contact if args.w_contact is not None else 1.0
        args.w_fc = args.w_fc if args.w_fc is not None else 0.015
        args.w_prior = args.w_prior if args.w_prior is not None else 2.0
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)
    pbc = model.get_model().point_backbone_config
    conv_template = getattr(model.config, "conv_template", "vicuna_v1_1")

    val_ds = GraspDataset(
        data_root=args.data_root,
        tokenizer=tokenizer,
        point_backbone_config=pbc,
        hands=args.hands,
        instruction_level=args.instruction_level,
        use_color=getattr(model.config, "use_color", False),
        normalize_pc=getattr(model.config, "normalize_pc", True),
        pc_scale_mode=getattr(model.config, "pc_scale_mode", "unit" if getattr(model.config, "normalize_pc", True) else "none"),
        pc_fixed_scale=float(getattr(model.config, "pc_fixed_scale", 0.20)),
        include_object_size=getattr(model.config, "include_object_size", False),
        compute_stats=False,
        conv_template=conv_template,
        split=args.split,
        max_samples=None if args.per_hand_eval > 0 else args.max_eval,
    )

    # Optional strict decontamination filter (removes geometric, source-UID, and VQA-exposed assets)
    if args.clean_manifest_json and args.clean_manifest_split and os.path.exists(args.clean_manifest_json):
        cm = json.loads(open(args.clean_manifest_json, "r", encoding="utf-8").read())
        n_before = len(val_ds.index)
        if args.clean_manifest_split == "seen":
            allow = set(cm["seen"]["clean_objects"])
            val_ds.index = [it for it in val_ds.index if it["obj_code"] in allow]
        elif args.clean_manifest_split == "unseen":
            allow = set(cm["unseen"]["clean_objects"])
            val_ds.index = [it for it in val_ds.index if it["obj_code"] in allow]
        elif args.clean_manifest_split == "unseen_strict14":
            allow = set(cm["unseen"]["strict_non_synonym_clean_objects"])
            val_ds.index = [it for it in val_ds.index if it["obj_code"] in allow]
        elif args.clean_manifest_split == "mgs":
            ban = set(cm.get("mgs_val_excluded_near_dupes_of_pro", []))
            val_ds.index = [it for it in val_ds.index if it["obj_code"] not in ban]
        print(
            f"[eval_grasp] Decontaminated ({args.clean_manifest_split}): "
            f"{n_before:,d} -> {len(val_ds.index):,d} grasps "
            f"({len({it['obj_code'] for it in val_ds.index})} unique clean objs)"
        )

    # Build lookup of all GT items per (hand, obj_code) for exact nearest-GT Chamfer Distance (Sec. 5.1)
    by_hand_obj = defaultdict(list)
    by_hand_items = defaultdict(list)
    for item in val_ds.index:
        by_hand_obj[(item["hand"], item["obj_code"])].append(item)
        by_hand_items[item["hand"]].append(item)

    if args.per_hand_eval > 0:
        eval_items = []
        hand_order = ["allegro", "shadow", "barrett", "jaco", "panda"]
        for h in args.hands:
            # Per-hand independent deterministic RNG (changing N keeps exact prefix pairing!)
            h_idx = hand_order.index(h) if h in hand_order else 99
            rng = np.random.RandomState(args.seed + h_idx * 1009)
            obj_codes = sorted({it["obj_code"] for it in by_hand_items[h]})
            if not obj_codes:
                continue
            # Class-stratified round-robin across ALL object categories (prevents 1-2 giant classes dominating!)
            by_cls = defaultdict(list)
            for oc in obj_codes:
                cls_name = str(val_ds.obj_prov.get(oc, {}).get("object_class") or oc.split("_")[0]).lower().strip()
                by_cls[cls_name].append(oc)
            cls_keys = sorted(by_cls.keys())
            rng.shuffle(cls_keys)
            for ck in cls_keys:
                rng.shuffle(by_cls[ck])
            ordered_objs = []
            r_idx = 0
            while len(ordered_objs) < len(obj_codes):
                added = False
                for ck in cls_keys:
                    if r_idx < len(by_cls[ck]):
                        ordered_objs.append(by_cls[ck][r_idx])
                        added = True
                if not added:
                    break
                r_idx += 1

            chosen = []
            for oc in ordered_objs[:args.per_hand_eval]:
                cands = by_hand_obj[(h, oc)]
                chosen.append(cands[int(rng.randint(len(cands)))])
            eval_items.extend(chosen)
    else:
        eval_items = list(val_ds.index)

    hand_model_root = resolve_hand_model_root(args.data_root)
    mesh_dir = os.path.join(args.data_root, "Mesh_nor")
    fk_cache = {}
    metrics = defaultdict(lambda: {"cd": [], "cd_near": [], "pen": [], "time": [], "dt": [], "dr": [], "da": []})
    saved_records = []

    for item in eval_items:
        hand_name = item["hand"]
        obj_code = item["obj_code"]
        theta_gt, obj_name, part_name, contact = val_ds._get_raw(item)
        pc = np.load(val_ds._pc_path(obj_code))
        mesh_path = os.path.join(mesh_dir, f"{obj_code}.obj")
        if not os.path.exists(mesh_path):
            mesh_path = None

        if hand_name not in fk_cache:
            fk_cache[hand_name] = DifferentiableHandFK(hand_name, hand_model_root, device=args.device)
        fk = fk_cache[hand_name]

        gt_t = torch.tensor(theta_gt, dtype=torch.float32, device=args.device)
        with torch.no_grad():
            v_gt, _ = fk.forward(gt_t)

        # Offline metric evaluator (uses GT mesh for apples-to-apples Pen reporting)
        pg_metric = PhysicsGuidance(
            hand_name=hand_name,
            hand_model_root=hand_model_root,
            object_mesh_path=mesh_path,
            object_points=pc[:, :3],
            lambda_pen=args.lambda_pen,
            device=args.device,
            fk=fk,
            guidance_mode=args.guidance_mode,
            w_contact=args.w_contact,
            w_fc=args.w_fc,
            w_prior=args.w_prior,
        )
        # End-to-end sensor observation: when noise > 0, corrupt obs_pc ONCE and pass the
        # EXACT SAME noisy & subsampled observation to BOTH Utonia encoder and Pure-PC guidance!
        # (Offline pg_metric still uses clean GT mesh for apples-to-apples Pen scoring.)
        obs_pc = pc.astype(np.float32).copy()
        if args.guidance_pc_noise_mm > 0.0:
            n_rng = np.random.RandomState(args.seed + len(saved_records) * 31)
            if args.guidance_pc_num_pts > 0 and args.guidance_pc_num_pts < len(obs_pc):
                sub_idx = n_rng.choice(len(obs_pc), size=args.guidance_pc_num_pts, replace=False)
                # Keep full array shape for encoder by resampling from the sparse observed subset
                obs_sparse = obs_pc[sub_idx].copy()
                rep_idx = n_rng.choice(len(obs_sparse), size=len(obs_pc), replace=True)
                obs_pc = obs_sparse[rep_idx].copy()
            obs_pc[:, :3] = obs_pc[:, :3] + n_rng.normal(
                0.0, args.guidance_pc_noise_mm / 1000.0, size=(len(obs_pc), 3)
            ).astype(np.float32)
            # Inject 1% stray depth-sensor flying outlier points inside object bbox
            n_out = max(1, int(0.01 * len(obs_pc)))
            lo_b, hi_b = obs_pc[:, :3].min(axis=0), obs_pc[:, :3].max(axis=0)
            out_idx = n_rng.choice(len(obs_pc), size=n_out, replace=False)
            obs_pc[out_idx, :3] = n_rng.uniform(lo_b, hi_b, size=(n_out, 3)).astype(np.float32)

        # Guidance engine: when --pc_only_guidance is set, receives ONLY obs_pc[:, :3] (ZERO mesh!)
        if args.pc_only_guidance:
            pg = PhysicsGuidance(
                hand_name=hand_name,
                hand_model_root=hand_model_root,
                object_mesh_path=None,
                object_points=obs_pc[:, :3],
                lambda_pen=args.lambda_pen,
                num_obj_samples=args.guidance_pc_num_pts,
                device=args.device,
                fk=fk,
                guidance_mode=args.guidance_mode,
                w_contact=args.w_contact,
                w_fc=args.w_fc,
                w_prior=args.w_prior,
            )
        else:
            pg = pg_metric

        # Fast batched Best-of-K inside generate_grasp (1 LLM forward pass + K parallel ODEs)
        # when diversity sampling is not requested; otherwise run explicit diversity loop.
        if args.num_samples_diversity <= 1 and args.best_of_k > 1:
            t0 = time.time()
            out = generate_for_pointcloud(
                model, tokenizer, obs_pc, hand_name, obj_name,
                part=part_name if args.instruction_level in ("mid", "stage2_mix") else None,
                contact=contact if args.instruction_level == "high" else None,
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
            elapsed = time.time() - t0
            metrics[hand_name]["time"].append(elapsed)
            preds = [out]
            chosen_pred = out
            pred_t = torch.tensor(chosen_pred["theta"], dtype=torch.float32, device=args.device)
            best_info = None
        else:
            k_samples = max(1, args.num_samples_diversity, args.best_of_k)
            preds = []
            for _ in range(k_samples):
                t0 = time.time()
                out = generate_for_pointcloud(
                    model, tokenizer, obs_pc, hand_name, obj_name,
                    part=part_name if args.instruction_level in ("mid", "stage2_mix") else None,
                    contact=contact if args.instruction_level == "high" else None,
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
                    guidance_obj=pg if (args.guidance_scale > 0.0 or args.guidance_refine_steps > 0) else None,
                )
                elapsed = time.time() - t0
                metrics[hand_name]["time"].append(elapsed)
                preds.append(out)

            # Select prediction: first sample if best_of_k == 1, else lowest physics energy L_phy
            chosen_pred = preds[0]
            if args.best_of_k > 1:
                best_score = float("inf")
                best_info = None
                with torch.no_grad():
                    for cand in preds[: args.best_of_k]:
                        cand_t = torch.tensor(cand["theta"], dtype=torch.float32, device=args.device)
                        _, c_info = pg.compute_loss(cand_t)
                        if c_info["l_phy"] < best_score:
                            best_score = c_info["l_phy"]
                            chosen_pred = cand
                            best_info = c_info
                pred_t = torch.tensor(chosen_pred["theta"], dtype=torch.float32, device=args.device)
            else:
                pred_t = torch.tensor(chosen_pred["theta"], dtype=torch.float32, device=args.device)
                best_info = None

        with torch.no_grad():
            v_pred, _ = fk.forward(pred_t)
            cd = chamfer_distance_cm(v_pred, v_gt)
            # Nearest-GT CD over GT grasps on same (hand, obj_code)
            cd_near = cd
            gt_cands = by_hand_obj.get((hand_name, obj_code), [])
            if len(gt_cands) > 1 and args.max_gt_cd > 1:
                step_g = max(1, len(gt_cands) // args.max_gt_cd)
                for g_it in gt_cands[::step_g][: args.max_gt_cd]:
                    th_g2, _, _, _ = val_ds._get_raw(g_it)
                    vg2, _ = fk.forward(torch.tensor(th_g2, dtype=torch.float32, device=args.device))
                    cd2 = chamfer_distance_cm(v_pred, vg2)
                    if cd2 < cd_near:
                        cd_near = cd2
            if best_info is not None and not args.pc_only_guidance:
                phy_info = best_info
            else:
                _, phy_info = pg_metric.compute_loss(pred_t)
        metrics[hand_name]["cd"].append(cd)
        metrics[hand_name]["cd_near"].append(cd_near)
        metrics[hand_name]["pen"].append(phy_info["max_pen_cm"])
        if args.save_preds:
            saved_records.append({
                "hand": hand_name,
                "obj_code": obj_code,
                "obj_name": obj_name,
                "part_name": part_name if args.instruction_level != "low" else "",
                "instruction_level": args.instruction_level,
                "target_part_specified": args.instruction_level != "low",
                "contact": contact if args.instruction_level == "high" else "",
                "theta": chosen_pred["theta"].tolist(),
                "translation": chosen_pred["translation"].tolist(),
                "rotation": chosen_pred["rotation"].tolist(),
                "joints": chosen_pred["joints"].tolist(),
                "gt_theta": theta_gt.tolist(),
                "cd_cm": cd,
                "cd_near_cm": cd_near,
                "pen_cm": phy_info["max_pen_cm"],
            })

        # Evaluate diversity if multiple samples were generated
        if len(preds) > 1:
            trans = np.stack([p["translation"] for p in preds], axis=0)  # (K, 3)
            metrics[hand_name]["dt"].append(float(np.linalg.norm(trans - trans.mean(0), axis=-1).mean()) * 100.0)
            rots = [p["rotation"] for p in preds]
            r_dists = [
                rotation_geodesic_rad(rots[a], rots[b])
                for a in range(len(rots)) for b in range(a + 1, len(rots))
            ]
            metrics[hand_name]["dr"].append(float(np.mean(r_dists)))
            if preds[0]["joints"].size > 0:
                jnts = np.stack([p["joints"] for p in preds], axis=0)
                metrics[hand_name]["da"].append(float(jnts.std(axis=0).mean()))

    summary_json = {"per_hand": {}, "avg": {}}
    print("\n================ Multi-GraspLLM Evaluation ================")
    all_cd, all_cdn, all_pen, all_t = [], [], [], []
    for h in args.hands:
        m = metrics[h]
        if not m["cd"]:
            continue
        cd_m, cdn_m, pen_m, t_m = float(np.mean(m["cd"])), float(np.mean(m["cd_near"])), float(np.mean(m["pen"])), float(np.mean(m["time"]))
        all_cd.append(cd_m)
        all_cdn.append(cdn_m)
        all_pen.append(pen_m)
        all_t.append(t_m)
        h_rec = {"n": len(m["cd"]), "cd_near_cm": cdn_m, "cd_1_cm": cd_m, "pen_cm": pen_m, "time_s": t_m}
        extra = ""
        if m["dt"]:
            h_rec["dt_cm"] = float(np.mean(m["dt"]))
            h_rec["dr_rad"] = float(np.mean(m["dr"]))
            if m["da"]:
                h_rec["da_rad"] = float(np.mean(m["da"]))
            da_str = f" da={np.mean(m['da']):.3f}rad" if m["da"] else ""
            extra = f" | div: dt={np.mean(m['dt']):.2f}cm dr={np.mean(m['dr']):.3f}rad{da_str}"
        summary_json["per_hand"][h] = h_rec
        print(f"  {h:8s} (n={len(m['cd']):3d}) | CD_near={cdn_m:.3f} cm | CD_1={cd_m:.3f} cm | Pen={pen_m:.3f} cm | Time={t_m:.3f}s{extra}")
    if all_cd:
        summary_json["avg"] = {
            "cd_near_cm": float(np.mean(all_cdn)),
            "cd_1_cm": float(np.mean(all_cd)),
            "pen_cm": float(np.mean(all_pen)),
            "time_s": float(np.mean(all_t)),
        }
        print(f"  {'AVG':8s}          | CD_near={np.mean(all_cdn):.3f} cm | CD_1={np.mean(all_cd):.3f} cm | Pen={np.mean(all_pen):.3f} cm | Time={np.mean(all_t):.3f}s")

    if args.save_metrics_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_metrics_json)), exist_ok=True)
        with open(args.save_metrics_json, "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=2)
        print(f"[eval_grasp] Saved geometry metrics summary to {args.save_metrics_json}")

    if args.save_preds:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_preds)), exist_ok=True)
        with open(args.save_preds, "w", encoding="utf-8") as f:
            json.dump(saved_records, f, indent=2)
        print(f"[eval_grasp] Saved {len(saved_records)} predictions to {args.save_preds}")


if __name__ == "__main__":
    main()
