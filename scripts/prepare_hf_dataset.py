#!/usr/bin/env python3
"""Download and unpack Multi-GraspSet-16M-pro from HuggingFace into a ready-to-train layout.

Examples:
    # Download lightweight mini split (~565 MiB: 1.37M grasps + eval splits + point clouds)
    python scripts/prepare_hf_dataset.py --split mini --out_dir ./data/Multi-GraspSet-16M-pro

    # Download full 16M pro split (~4.56 GiB: 16.03M grasps + 59.5K point clouds + part labels)
    python scripts/prepare_hf_dataset.py --split pro --out_dir ./data/Multi-GraspSet-16M-pro
"""

import argparse
import os
import shutil
import tarfile
from pathlib import Path

from huggingface_hub import snapshot_download


def _extract_tar_gz(tar_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {tar_path.name} -> {dst_dir}", flush=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dst_dir)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="Prepare Multi-GraspSet-16M-pro from HuggingFace")
    ap.add_argument("--repo_id", default="lhslhslhs/Multi-GraspSet-16M-pro")
    ap.add_argument("--split", default="mini", choices=["mini", "pro", "all"])
    ap.add_argument("--include_eval", action="store_true", default=True)
    ap.add_argument("--include_part_labels", action="store_true", default=True)
    ap.add_argument("--out_dir", default="./data/Multi-GraspSet-16M-pro")
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    raw = out / "_hf_download"
    raw.mkdir(parents=True, exist_ok=True)

    patterns = ["metadata/*"]
    splits = ["mini", "pro"] if args.split == "all" else [args.split]
    if "mini" in splits:
        patterns += ["data/mini/*.parquet", "point_clouds/mini_pc8192_fp16.tar.gz"]
    if "pro" in splits:
        patterns += ["data/pro/*.parquet", "point_clouds/pro_pc8192_fp16_part*.tar.gz"]
        if args.include_part_labels:
            patterns += ["part_labels/pro_part_labels_part*.tar.gz"]
    if args.include_eval:
        patterns += [
            "data/eval_seen/*.parquet",
            "data/eval_unseen/*.parquet",
            "point_clouds/eval_pc8192_fp16.tar.gz",
            "part_labels/eval_part_labels.tar.gz",
        ]

    print(f"[download] {args.repo_id} (patterns={patterns}) -> {raw}", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(raw),
        allow_patterns=patterns,
    )

    pc_dir = out / "pc_8192"
    part_dir = out / "part_meshes"

    for tar_path in sorted((raw / "point_clouds").glob("*.tar.gz")):
        _extract_tar_gz(tar_path, pc_dir)
    if args.include_part_labels and (raw / "part_labels").is_dir():
        for tar_path in sorted((raw / "part_labels").glob("*.tar.gz")):
            _extract_tar_gz(tar_path, part_dir)

    meta_dst = out / "metadata"
    if (raw / "metadata").is_dir():
        meta_dst.mkdir(parents=True, exist_ok=True)
        for jf in (raw / "metadata").glob("*.json"):
            _link_or_copy(jf, meta_dst / jf.name)

    prov_src = (
        meta_dst / "pro_object_provenance.json"
        if (meta_dst / "pro_object_provenance.json").exists()
        else meta_dst / "mini_object_provenance.json"
    )

    ready_splits = list(splits) + (["eval_seen", "eval_unseen"] if args.include_eval else [])
    for sp in ready_splits:
        src_pq_dir = raw / "data" / sp
        if not src_pq_dir.is_dir():
            continue
        sp_dir = out / sp
        (sp_dir / "parquet").mkdir(parents=True, exist_ok=True)
        for pqf in sorted(src_pq_dir.glob("*.parquet")):
            _link_or_copy(pqf, sp_dir / "parquet" / pqf.name)
        _link_or_copy(pc_dir, sp_dir / "pc_8192")
        if part_dir.is_dir():
            _link_or_copy(part_dir, sp_dir / "part_meshes")
        if prov_src.exists():
            _link_or_copy(prov_src, sp_dir / "object_provenance_index.json")
        print(f"[ready] Split `{sp}` ready at: {sp_dir}", flush=True)

    print("\nDone! You can now train directly with:", flush=True)
    print(f"  DATA_ROOT={out / splits[0]} bash scripts/train_qwen3_5.sh Qwen/Qwen3.5-2B", flush=True)


if __name__ == "__main__":
    main()
