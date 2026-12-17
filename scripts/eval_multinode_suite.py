#!/usr/bin/env python3
"""32/64-GPU Multi-Node Parallel 5-Dimensional Evaluation Suite for Multi-GraspLLM-Pro.

Uses ALL available nodes (e.g. 4 nodes = 32xH200 on a single cluster, or 8 nodes = 64xH200
across both Pool 1 clusters!) with zero idle GPUs:
  - Stage 1 (~3 min): Distributes all inference + geometry + 4-tier FuncAcc jobs across
    all (N * 8) GPUs simultaneously (1 dedicated GPU per benchmark, zero stragglers).
  - Stage 2 (~5-8 min): Distributes Isaac Sim 6.2 (paper_3dir, 16 workers/node) in parallel
    across all N nodes simultaneously (4 nodes = 64 Isaac workers; 8 nodes = 128 workers!).
  - Stage 3 (~15 sec): Runs Joint Physical-Semantic evaluation (`eval_joint_phys_sem.py`)
    in parallel on every Isaac result and compiles a 5-dimensional EVAL_SUMMARY.md +
    eval_summary.json (100% compatible with route_a_overnight_runner.py).

Resume-safe by default (--skip_existing): skips any completed preds / isaac / func JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GRASP_DIR = os.environ.get("GRASPLLM_REPO_DIR", str(Path(__file__).resolve().parent.parent))
VENV_TRAIN = os.environ.get("GRASPLLM_VENV", sys.prefix)
VENV_ISAAC = os.environ.get("GRASPLLM_ISAAC_VENV", os.path.join(GRASP_DIR, ".venv-isaac"))
REL_ROOT = os.environ.get("GRASPLLM_DATA_DIR", os.path.join(GRASP_DIR, "data", "Multi-GraspSet-16M-pro"))
MGS_ROOT = os.environ.get("GRASPLLM_MGS_ROOT", os.path.join(GRASP_DIR, "data", "Multi-GraspSet"))
CLEAN_MANIFEST = os.environ.get(
    "GRASPLLM_CLEAN_MANIFEST",
    os.path.join(REL_ROOT, "metadata", "eval_decontaminated_manifest.json"),
)
SEEN_DIR = os.environ.get("GRASPLLM_SEEN_DIR", os.path.join(REL_ROOT, "eval_seen"))
UNSEEN_DIR = os.environ.get("GRASPLLM_UNSEEN_DIR", os.path.join(REL_ROOT, "eval_unseen"))

SSH_PORT = os.environ.get("GRASPLLM_SSH_PORT", "22")
SSH_BASE = [
    "ssh",
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=6",
    "-p", SSH_PORT,
]

ENV_SANITIZE = (
    'if [ -n "${LD_LIBRARY_PATH:-}" ]; then '
    '_CL=""; IFS=":" read -r -a _LP <<< "${LD_LIBRARY_PATH}"; '
    'for _p in "${_LP[@]}"; do case "${_p}" in ""|*/dist-packages/torch/lib|*/dist-packages/torch_tensorrt/lib) ;; '
    '*) _CL="${_CL:+${_CL}:}${_p}" ;; esac; done; export LD_LIBRARY_PATH="${_CL}"; fi; '
    'export USE_TF=0 PYTHONFAULTHANDLER=1 '
    'TRITON_CACHE_DIR=/tmp/triton_cache_eval TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_eval '
    'XDG_CACHE_HOME=/tmp/.cache_eval; '
    'mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"; '
    f'cd {shlex.quote(GRASP_DIR)}; '
)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [MultiNodeEval] {msg}", flush=True)


def ssh_exec(ip: str, remote_cmd: str, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_cmd = ENV_SANITIZE + remote_cmd
    with open(log_path, "w", encoding="utf-8") as lf:
        if ip in ("local", "localhost", "127.0.0.1"):
            cmd = ["bash", "-lc", full_cmd]
        else:
            cmd = SSH_BASE + [f"root@{ip}", f"bash -lc {shlex.quote(full_cmd)}"]
        proc = subprocess.run(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    return proc.returncode


def file_nonempty(p: Path) -> bool:
    try:
        return p.exists() and p.stat().st_size > 20
    except OSError:
        return False


def run_pool(workers: List, tasks: List[Dict], fn, stage_name: str) -> Dict[str, int]:
    """Execute `tasks` dynamically across `workers` in parallel threads."""
    if not tasks:
        return {}
    q: queue.Queue = queue.Queue()
    for t in tasks:
        q.put(t)
    results: Dict[str, int] = {}
    lock = threading.Lock()

    def worker_loop(worker_spec):
        while True:
            try:
                task = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            tag = task["tag"]
            log(f"[{stage_name}] START {tag} on {worker_spec}")
            rc = fn(worker_spec, task)
            dt = time.time() - t0
            with lock:
                results[tag] = rc
            status = "OK" if rc == 0 else f"FAIL(rc={rc})"
            log(f"[{stage_name}] END   {tag} on {worker_spec} -> {status} ({dt:.1f}s)")
            q.task_done()

    threads = []
    for w in workers[:len(tasks)]:
        th = threading.Thread(target=worker_loop, args=(w,), daemon=False)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    return results


def build_summary(out_dir: Path, ckpt: str) -> None:
    def load_j(name: str):
        p = out_dir / name
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def fmt_pct(v, decimals=1):
        return f"{v:.{decimals}f}%" if isinstance(v, (int, float)) else "-"

    def fmt_sr(v):
        return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "-"

    def fmt_num(v, decimals=2):
        return f"{v:.{decimals}f}" if isinstance(v, (int, float)) else "-"

    summary: Dict = {"checkpoint": ckpt, "benchmarks": {}}
    lines: List[str] = [
        "# Multi-GraspLLM-Pro 5-Dimensional Evaluation Summary",
        "",
        f"- **Checkpoint**: `{ckpt}`",
        f"- **Eval Dir**: `{out_dir}`",
        "",
        "## 1. Physics SR (`Isaac Sim 6.2 paper_3dir`), Joint Phys+Sem SR & Geometry",
        "",
        "| Benchmark | Mode | Phys SR | Shadow | Allegro | Barrett | Jaco | Panda | Joint P+S (Strict/Soft30) [n_mp/N] | Sem\\|Phys (Soft30) | DirectLbl | CD_near (cm) | Pen (cm) | CleanPen (<0.5cm) | PassSlip (cm) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    rows = [
        ("Seen-Class Unseen-Obj", "Pure-PC SOTA",   "seen_sota"),
        ("Seen-Class Unseen-Obj", "Raw",            "seen_raw"),
        ("Seen-Class Unseen-Obj", "Noisy-2mm E2E",  "seen_noisy_sota"),
        ("Unseen-Class",          "Pure-PC SOTA",   "unseen_sota"),
        ("Unseen-Class",          "Raw",            "unseen_raw"),
        ("Unseen-Class",          "Noisy-2mm E2E",  "unseen_noisy_sota"),
        ("Multi-GraspSet (val)",  "Pure-PC SOTA",   "mgs_sota"),
        ("Multi-GraspSet (val)",  "Raw",            "mgs_raw"),
    ]

    for bname, mode, tag in rows:
        isj = load_j(f"{tag}_isaac.json")
        gmj = load_j(f"{tag}_geom.json")
        jnj = load_j(f"{tag}_joint.json")
        if isj is None and gmj is None:
            continue
        s = (isj or {}).get("summary", {})
        ph = s.get("per_hand", {})
        avg_sr = s.get("avg_sr")
        g_avg = (gmj or {}).get("avg", {})
        jov = (jnj or {}).get("overall", {})
        n_mp = jov.get("n_multipart")
        n_tot = jov.get("n_total")
        j_str = (
            f"{fmt_pct(jov.get('joint_phys_sem_strict'))} / **{fmt_pct(jov.get('joint_phys_sem_soft30'))}** [{n_mp}/{n_tot}]"
            if jov.get("joint_phys_sem_soft30") is not None else "-"
        )
        lines.append(
            f"| {bname} | {mode} | **{fmt_sr(avg_sr)}** | "
            f"{fmt_sr(ph.get('shadow', {}).get('sr'))} | "
            f"{fmt_sr(ph.get('allegro', {}).get('sr'))} | "
            f"{fmt_sr(ph.get('barrett', {}).get('sr'))} | "
            f"{fmt_sr(ph.get('jaco', {}).get('sr'))} | "
            f"{fmt_sr(ph.get('panda', {}).get('sr'))} | "
            f"{j_str} | {fmt_pct(jov.get('sem_given_phys_soft30'))} | "
            f"{fmt_pct(jov.get('direct_label_frac'), 0)} | "
            f"{fmt_num(g_avg.get('cd_near_cm'))} | {fmt_num(g_avg.get('pen_cm'))} | "
            f"{fmt_pct(jov.get('clean_pen_rate'))} | {fmt_num(jov.get('mean_pass_slip_cm'))} |"
        )
        summary["benchmarks"][tag] = {"isaac": s, "geom": gmj, "joint": jov}

    # Table 2: Instruction Granularity Generalization (HIGH vs MID vs LOW)
    gran_rows = [
        ("HIGH (Fine Contact + Part)", "seen_sota",     False),
        ("MID  (Part Name Only)",      "seen_mid_sota", False),
        ("LOW  (Open Intent / Obj)",   "seen_low_sota", True),
    ]
    has_gran = any(load_j(f"{t}_isaac.json") or load_j(f"{t}_geom.json") for _, t, _ in gran_rows[1:])
    if has_gran:
        lines.extend([
            "",
            "## 2. Instruction Granularity Generalization (`Seen-Class Unseen-Obj`, Pure-PC SOTA, Paired)",
            "",
            "| Instruction Level | Phys SR | Joint P+S (Soft30) | Sem\\|Phys (Soft30) | Off-Target (<10%) | CD_near (cm) | Pen (cm) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for lbl, tag, is_low in gran_rows:
            isj = load_j(f"{tag}_isaac.json")
            gmj = load_j(f"{tag}_geom.json")
            jnj = None if is_low else load_j(f"{tag}_joint.json")
            if isj is None and gmj is None:
                continue
            s = (isj or {}).get("summary", {})
            g_avg = (gmj or {}).get("avg", {})
            jov = (jnj or {}).get("overall", {})
            if is_low:
                j_col, sp_col, off_col = "N/A", "N/A", "N/A"
            else:
                j_col = f"**{fmt_pct(jov.get('joint_phys_sem_soft30'))}**"
                sp_col = fmt_pct(jov.get("sem_given_phys_soft30"))
                off_col = fmt_pct(jov.get("off_target_rate"))
            lines.append(
                f"| {lbl} | **{fmt_sr(s.get('avg_sr'))}** | {j_col} | {sp_col} | {off_col} | "
                f"{fmt_num(g_avg.get('cd_near_cm'))} | {fmt_num(g_avg.get('pen_cm'))} |"
            )
            if tag not in summary["benchmarks"]:
                summary["benchmarks"][tag] = {"isaac": s, "geom": gmj, "joint": {} if is_low else jov}

    # Table 3: 4-Tier Semantic Grounding Spectrum (Counterfactual Multi-Part, Direct pc_part_labels on Pro)
    lines.extend([
        "",
        "## 3. 4-Tier Semantic Grounding Spectrum (`mid` Counterfactual Multi-Part, 2cm Strict/Soft30)",
        "",
        "| Benchmark | Mode | DirectLbl | Strict (≤2cm) | Soft30 (tgt≤2cm) | NegSwapSoft30 | DualHit | OffTgt | NormLift (S/Soft) | NearGT | AllParts (S/Soft) | Δ-Shift (cm) | Chance |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for bname, pfx in [("Seen-Class Unseen-Obj", "seen"), ("Unseen-Class", "unseen"), ("Multi-GraspSet (val)", "mgs")]:
        for mode, suf in [("Pure-PC SOTA", "func_sota"), ("Raw", "func_raw")]:
            fj = load_j(f"{pfx}_{suf}.json")
            if not fj:
                continue
            by_h = fj.get("summary", {})
            vals = [v for v in by_h.values() if isinstance(v, dict)]
            if not vals:
                continue
            def avg_k(k):
                xs = [v[k] for v in vals if isinstance(v.get(k), (int, float))]
                return sum(xs) / len(xs) if xs else None
            dlbl = avg_k("direct_label_frac")
            c_strict = avg_k("contact_func_acc")
            c_soft = avg_k("soft_contact_acc")
            neg_s = avg_k("neg_swap_soft30_baseline")
            dual_h = avg_k("dual_hit_soft30_rate")
            c_off = avg_k("off_target_rate")
            nl_s = avg_k("norm_lift_strict")
            nl_f = avg_k("norm_lift_soft")
            near = avg_k("nearest_part_acc")
            all_s = avg_k("all_parts_acc")
            all_f = avg_k("all_parts_soft_acc")
            dshift = avg_k("cf_wrist_shift_cm")
            chance = avg_k("chance_acc")
            nl_str = f"{fmt_pct(nl_s)}/{fmt_pct(nl_f)}" if nl_f is not None else "-"
            ap_str = f"{fmt_pct(all_s)}/{fmt_pct(all_f)}" if all_f is not None else fmt_pct(all_s)
            lines.append(
                f"| {bname} | {mode} | {fmt_pct(dlbl, 0)} | **{fmt_pct(c_strict)}** | **{fmt_pct(c_soft)}** | "
                f"{fmt_pct(neg_s)} | {fmt_pct(dual_h)} | {fmt_pct(c_off)} | {nl_str} | {fmt_pct(near)} | {ap_str} | "
                f"{fmt_num(dshift, 1)} | {fmt_pct(chance)} |"
            )
            summary["benchmarks"][f"{pfx}_{suf}"] = {
                "avg": {
                    "direct_label_frac": dlbl,
                    "contact_func_acc": c_strict,
                    "soft_contact_acc": c_soft,
                    "neg_swap_soft30_baseline": neg_s,
                    "dual_hit_soft30_rate": dual_h,
                    "off_target_rate": c_off,
                    "norm_lift_strict": nl_s,
                    "norm_lift_soft": nl_f,
                    "nearest_part_acc": near,
                    "all_parts_acc": all_s,
                    "all_parts_soft_acc": all_f,
                    "cf_wrist_shift_cm": dshift,
                    "chance_acc": chance,
                }
            }

    (out_dir / "EVAL_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Wrote {out_dir / 'EVAL_SUMMARY.md'} & eval_summary.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="32/64-GPU Multi-Node Parallel 5-Dim Eval Suite")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--ips", required=True, help="Comma-separated list of node IPs (or 'local' for local machine)")
    ap.add_argument("--gpus_per_node", type=int, default=8, help="GPUs per node for Stage 1 parallel inference (default 8)")
    ap.add_argument("--per_hand", type=int, default=100, help="Grasps per hand (100x5=500 -> ±4.4pp 95%% CI)")
    ap.add_argument("--probe_per_hand", type=int, default=50, help="Paired prefix grasps per hand for MID/LOW/Noisy")
    ap.add_argument("--func_objs", type=int, default=25)
    ap.add_argument("--noisy_per_hand", type=int, default=50)
    ap.add_argument("--isaac_workers", type=int, default=16)
    ap.add_argument("--isaac_batch_envs", type=int, default=16)
    ap.add_argument("--isaac_gpus", default="0 1 2 3 4 5 6 7",
                    help="Explicit GPU IDs per node for multi-GPU Isaac Sim (fixes GPU-0 bottleneck!)")
    ap.add_argument("--protocol", default="paper_3dir")
    ap.add_argument("--hands", default="allegro shadow barrett jaco panda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean_manifest", default=CLEAN_MANIFEST,
                    help="Decontaminated blind eval manifest JSON (auto-used if file exists)")
    ap.add_argument("--no_decontaminate", action="store_true")
    ap.add_argument("--full_ablation", action="store_true",
                    help="Also include seen_noisy_sota and Raw FuncAcc across all 3 benchmarks")
    ap.add_argument("--no_skip_existing", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    ips = [x.strip() for x in args.ips.split(",") if x.strip()]
    if not ips:
        raise ValueError("No node IPs provided.")
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.ckpt) / "eval_suite"
    out_dir.mkdir(parents=True, exist_ok=True)
    skip_existing = not args.no_skip_existing

    log("=" * 78)
    log(f"Checkpoint : {args.ckpt}")
    log(f"Output Dir : {out_dir}")
    log(f"Nodes      : {len(ips)} nodes ({len(ips)*args.gpus_per_node} GPUs) -> {ips}")
    log(f"Config     : per_hand={args.per_hand}, probe={args.probe_per_hand}, func_objs={args.func_objs}, full_ablation={args.full_ablation}")
    log("=" * 78)

    # ---- Stage 1: Build ALL GPU inference + FuncAcc tasks ----
    s1_tasks: List[Dict] = []

    use_clean = (not args.no_decontaminate) and bool(args.clean_manifest) and os.path.exists(args.clean_manifest)

    def clean_flag(split_key: str) -> str:
        if not use_clean:
            return ""
        return f"--clean_manifest_json {shlex.quote(args.clean_manifest)} --clean_manifest_split {split_key}"

    def add_infer(tag: str, droot: str, split: str, level: str, nph: int, ckey: str, extra: str = ""):
        if not os.path.isdir(os.path.join(droot, "mid-level-data")):
            return
        preds = out_dir / f"{tag}_preds.json"
        geom = out_dir / f"{tag}_geom.json"
        if skip_existing and file_nonempty(preds) and file_nonempty(geom):
            log(f"[Stage1] SKIP existing {tag}")
            return
        cmd = (
            f"{VENV_TRAIN}/bin/python -u graspllm/eval/eval_grasp.py "
            f"--model_path {shlex.quote(args.ckpt)} "
            f"--data_root {shlex.quote(droot)} --split {split} "
            f"--hands {args.hands} --instruction_level {level} "
            f"--per_hand_eval {nph} --seed {args.seed} "
            f"{clean_flag(ckey)} "
            f"--save_preds {shlex.quote(str(preds))} "
            f"--save_metrics_json {shlex.quote(str(geom))} {extra}"
        )
        s1_tasks.append({"tag": tag, "cmd": cmd, "log": out_dir / f"{tag}_infer.log"})

    def add_func(tag: str, droot: str, split: str, ckey: str, extra: str = ""):
        if not os.path.isdir(os.path.join(droot, "mid-level-data")):
            return
        out_j = out_dir / f"{tag}.json"
        if skip_existing and file_nonempty(out_j):
            log(f"[Stage1] SKIP existing {tag}")
            return
        cmd = (
            f"{VENV_TRAIN}/bin/python -u graspllm/eval/eval_functional_acc.py "
            f"--model_path {shlex.quote(args.ckpt)} "
            f"--data_root {shlex.quote(droot)} --split {split} "
            f"--hands {args.hands} --instruction_level mid "
            f"--max_objs_per_hand {args.func_objs} "
            f"{clean_flag(ckey)} "
            f"--save_json {shlex.quote(str(out_j))} {extra}"
        )
        s1_tasks.append({"tag": tag, "cmd": cmd, "log": out_dir / f"{tag}.log"})

    # Core 5-dim suite (12 jobs -> runs 100% simultaneously on >=16 GPUs in ~4 min!)
    add_infer("seen_sota",   SEEN_DIR,   "all", "high", args.per_hand, "seen", "--vector_guidance")
    add_infer("seen_raw",    SEEN_DIR,   "all", "high", args.per_hand, "seen", "")
    add_infer("seen_mid_sota", SEEN_DIR, "all", "mid",  args.probe_per_hand, "seen", "--vector_guidance")
    add_infer("seen_low_sota", SEEN_DIR, "all", "low",  args.probe_per_hand, "seen", "--vector_guidance")
    add_infer("unseen_sota", UNSEEN_DIR, "all", "high", args.per_hand, "unseen", "--vector_guidance")
    add_infer("unseen_raw",  UNSEEN_DIR, "all", "high", args.per_hand, "unseen", "")
    add_infer("unseen_noisy_sota", UNSEEN_DIR, "all", "high", args.noisy_per_hand, "unseen",
              "--vector_guidance --guidance_pc_noise_mm 2.0 --guidance_pc_num_pts 2048")
    add_infer("mgs_sota",    MGS_ROOT,   "val", "high", args.per_hand, "mgs", "--vector_guidance")
    add_infer("mgs_raw",     MGS_ROOT,   "val", "high", args.per_hand, "mgs", "")

    add_func("seen_func_sota",   SEEN_DIR,   "all", "seen", "--vector_guidance")
    add_func("unseen_func_sota", UNSEEN_DIR, "all", "unseen", "--vector_guidance")
    add_func("mgs_func_sota",    MGS_ROOT,   "val", "mgs", "--vector_guidance")

    if args.full_ablation:
        add_infer("seen_noisy_sota", SEEN_DIR, "all", "high", args.noisy_per_hand, "seen",
                  "--vector_guidance --guidance_pc_noise_mm 2.0 --guidance_pc_num_pts 2048")
        add_func("seen_func_raw",   SEEN_DIR,   "all", "seen", "")
        add_func("unseen_func_raw", UNSEEN_DIR, "all", "unseen", "")
        add_func("mgs_func_raw",    MGS_ROOT,   "val", "mgs", "")

    # Round-robin GPU slots across all nodes so load is evenly spread across hosts
    gpu_slots = [(ip, g) for g in range(args.gpus_per_node) for ip in ips]

    def run_s1(slot: Tuple[str, int], task: Dict) -> int:
        ip, g = slot
        return ssh_exec(ip, f"CUDA_VISIBLE_DEVICES={g} {task['cmd']}", task["log"])

    s1_rcs = run_pool(gpu_slots, s1_tasks, run_s1, "Stage1-Infer+Func")
    s1_fail = {k: v for k, v in s1_rcs.items() if v != 0}
    if s1_fail:
        log(f"[ERR] Stage 1 failures: {s1_fail}")
        sys.exit(1)

    # ---- Stage 2: Parallel Multi-Node Isaac Sim 6.2 (1 full 8-GPU 16-worker job per node!) ----
    isaac_specs = [
        ("seen_sota",         SEEN_DIR),
        ("unseen_sota",       UNSEEN_DIR),
        ("mgs_sota",          MGS_ROOT),
        ("unseen_noisy_sota", UNSEEN_DIR),
        ("seen_raw",          SEEN_DIR),
        ("seen_mid_sota",     SEEN_DIR),
        ("seen_low_sota",     SEEN_DIR),
        ("unseen_raw",        UNSEEN_DIR),
        ("mgs_raw",           MGS_ROOT),
    ]
    if args.full_ablation:
        isaac_specs.append(("seen_noisy_sota", SEEN_DIR))

    s2_tasks: List[Dict] = []
    for tag, droot in isaac_specs:
        preds = out_dir / f"{tag}_preds.json"
        sim_out = out_dir / f"{tag}_isaac.json"
        if not file_nonempty(preds):
            continue
        if skip_existing and file_nonempty(sim_out):
            log(f"[Stage2] SKIP existing {tag}_isaac.json")
            continue
        cmd = (
            f"OMNI_KIT_ACCEPT_EULA=YES {VENV_ISAAC}/bin/python -u graspllm/eval/isaac_sim_eval.py "
            f"--data_root {shlex.quote(droot)} --preds {shlex.quote(str(preds))} "
            f"--hands {args.hands} --protocol {args.protocol} "
            f"--num_workers {args.isaac_workers} --batch_envs {args.isaac_batch_envs} "
            f"--gpus {args.isaac_gpus} "
            f"--cache_dir /tmp/isaac_eval_cache "
            f"--output_json {shlex.quote(str(sim_out))}"
        )
        s2_tasks.append({"tag": f"{tag}_isaac", "cmd": cmd, "log": out_dir / f"{tag}_isaac.log"})

    def run_s2(ip: str, task: Dict) -> int:
        return ssh_exec(ip, task["cmd"], task["log"])

    s2_rcs = run_pool(ips, s2_tasks, run_s2, "Stage2-Isaac6.2")
    s2_fail = {k: v for k, v in s2_rcs.items() if v != 0}
    if s2_fail:
        log(f"[WARN] Some Stage 2 Isaac jobs returned non-zero: {s2_fail}")

    # ---- Stage 3: Parallel Joint Phys+Sem Post-Hoc Eval (SKIP seen_low_sota -> N/A!) + Summary ----
    s3_tasks: List[Dict] = []
    for tag, droot in isaac_specs:
        if tag == "seen_low_sota":
            continue
        sim_out = out_dir / f"{tag}_isaac.json"
        j_out = out_dir / f"{tag}_joint.json"
        if not file_nonempty(sim_out):
            continue
        if skip_existing and file_nonempty(j_out):
            continue
        cmd = (
            f"{VENV_TRAIN}/bin/python -u graspllm/eval/eval_joint_phys_sem.py "
            f"--isaac_json {shlex.quote(str(sim_out))} "
            f"--data_root {shlex.quote(droot)} "
            f"--output_json {shlex.quote(str(j_out))}"
        )
        s3_tasks.append({"tag": f"{tag}_joint", "cmd": cmd, "log": out_dir / f"{tag}_joint.log"})

    s3_rcs = run_pool(gpu_slots, s3_tasks, run_s1, "Stage3-JointPhysSem")
    s3_fail = {k: v for k, v in s3_rcs.items() if v != 0}
    if s3_fail:
        log(f"[WARN] Some Stage 3 Joint jobs returned non-zero: {s3_fail}")

    build_summary(out_dir, args.ckpt)
    log(f"ALL DONE in {(time.time() - t_start)/60.0:.1f} min!")


if __name__ == "__main__":
    main()
