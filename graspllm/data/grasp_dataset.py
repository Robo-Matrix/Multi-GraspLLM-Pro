"""Multi-GraspSet dataset and mixed caption+grasp co-training utilities.

Supports:
  1) Three-granularity instructions (Sec. 3.3 & Appendix F):
       - ``low``       : object-level (no contact / part info)
       - ``mid``       : part-level (specifies object part)
       - ``high``      : contact-level (full per-finger contact description)
       - ``stage2_mix``: mixes ``low`` + ``mid`` (Appendix G Stage II)
       - ``all``       : mixes ``low`` + ``mid`` + ``high``
     Each instruction prepends the hand-specific special token ``<hand>``
     following Sec. 4.1 (``[Hand_Token; T]``).
  2) Optional verbal grasp response ``labels`` (``include_text_labels=True``)
     for autoregressive text regularization (Sec. 4.4 / Fig. 5).
  3) ``MixedGraspCaptionDataset`` for joint Stage II co-training with
     PointLLM / Gemini point-cloud caption datasets (Sec. 4.4 & App. F-G).
  4) Both ``left`` padding (recommended for Qwen3.5 GatedDeltaNet so no pad
     tokens sit between the prompt and appended query tokens) and ``right``
     padding in ``DataCollatorForGraspDataset``.
"""

import hashlib
import json
import multiprocessing as mp
import os
import pickle
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import transformers
from torch.utils.data import Dataset

from graspllm import conversation as conversation_lib
from graspllm.model.grasp_modules import (
    HAND_NAMES,
    HAND_SPECS,
    HAND_NAME_TO_ID,
    hand_dof,
)

IGNORE_INDEX = -100

HAND_DISPLAY = {
    "allegro": "Allegro Hand",
    "shadow": "Shadow Hand",
    "barrett": "Barrett Hand",
    "jaco": "Jaco Hand",
    "panda": "Panda gripper",
}

LOW_TEMPLATES = [
    "{tok} How can the {hand} securely grasp the {obj}?",
    "{tok} What is the optimal grasp pose for the {hand} to grasp the {obj}?",
    "{tok} Demonstrate how the {hand} grasps the {obj}.",
    "{tok} Grasp the {obj} using the {hand}.",
]

MID_TEMPLATES = [
    "{tok} How do you grasp the {part} of the {obj} using the {hand}?",
    "{tok} What is the optimal grasp pose for the {hand} to grasp the {part} of the {obj}?",
    "{tok} Grasp the {part} of the {obj} securely using the {hand}.",
    "{tok} Demonstrate a stable grasp of the {hand} on the {part} of the {obj}.",
]

HIGH_TEMPLATES = [
    "{tok} Demonstrate the ideal pose of the {hand} to grasp the {obj}: {contact}",
    "{tok} How can the {hand} securely grasp the {obj} when {contact}?",
    "{tok} Generate a grasp pose for the {hand} on the {obj} satisfying: {contact}",
]


DEFAULT_HAND_MODEL_ROOT = os.environ.get(
    "GRASPLLM_HAND_MODEL_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "hand_model"),
)


def resolve_hand_model_root(data_root: str) -> str:
    cand = os.path.join(data_root, "hand_model")
    if os.path.isdir(cand):
        return cand
    return DEFAULT_HAND_MODEL_ROOT


def load_object_provenance_index(data_root: str) -> Dict[str, Dict]:
    """Load optional object_provenance_index.json (from data_root or parent dirs)."""
    candidates = [
        os.path.join(data_root, "object_provenance_index.json"),
        os.path.join(os.path.dirname(os.path.abspath(data_root)), "object_provenance_index.json"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(data_root))), "clean_final", "object_provenance_index.json"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def _format_pose_bins_text(pose_bins: Optional[Sequence[int]]) -> str:
    if not pose_bins:
        return ""
    toks = "".join(f"<b{int(b):03d}>" for b in pose_bins)
    return f"The pose is <pose>{toks}</pose>"


def _stable_variant_idx(key: str, n: int) -> int:
    if n <= 1:
        return 0
    h = hashlib.md5(key.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % n


def _clean_object_name(obj_code: str, object_class: str = None, obj_prov: Optional[Dict[str, Dict]] = None) -> str:
    if object_class:
        return str(object_class).replace("_", " ").strip()
    if obj_prov and obj_code in obj_prov:
        cls = obj_prov[obj_code].get("object_class")
        if cls:
            return str(cls).replace("_", " ").strip()
    parts = obj_code.split("_")
    while len(parts) > 1 and (
        (parts[-1][:1] in ("s",) and parts[-1][1:].isdigit()) or len(parts[-1]) >= 16
    ):
        parts = parts[:-1]
    return " ".join(parts)


def _extract_part_name(entry: dict, contact_info: Optional[str]) -> Optional[str]:
    """Extract part name for mid-level (part-level) instructions."""
    for key in ("part", "contact_part"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().replace("_", " ")
        if isinstance(val, (list, tuple)) and val:
            first = str(val[0]).strip()
            if first:
                return first.replace("_", " ")
    if contact_info:
        # e.g. "... touch the brim of cap" -> "brim"
        m = re.search(r"the\s+([a-zA-Z0-9_\- ]+?)\s+of\b", contact_info)
        if m:
            return m.group(1).strip().replace("_", " ")
    return None


def _theta_from_dex_angle(angle) -> np.ndarray:
    trans = np.asarray(angle[0], dtype=np.float64)            # (3,)
    rot = np.asarray(angle[1], dtype=np.float64)              # (3,3)
    rot6d = rot[:, :2].T.ravel()                              # (6,)
    joints = np.asarray(angle[2], dtype=np.float64)           # (n,)
    return np.concatenate([trans, rot6d, joints], axis=0)


def _theta_from_panda_pose(pose) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)                 # (4,4)
    trans = pose[:3, 3]
    rot6d = pose[:3, :2].T.ravel()
    return np.concatenate([trans, rot6d], axis=0)


def scale_pointcloud(
    pc_xyz: np.ndarray,
    scale_mode: str = "fixed",
    fixed_scale: float = 0.20,
):
    """Transform raw object xyz (meters) according to ``scale_mode``.

    Modes:
      - ``"fixed"`` (recommended): center at centroid and divide by a global
        physical constant ``fixed_scale`` (default 0.20 m). Preserves exact
        metric size ratios while keeping ~99% of Multi-GraspSet objects in
        radius [0.22, 1.10], matching Point-BERT's pretraining range.
      - ``"unit"``: center at centroid and divide by per-object max radius.
      - ``"none"``: keep raw object frame unchanged (centroid=0, scale=1).

    Returns:
        (xyz_scaled, centroid, scale) so wrist translation transforms identically
        via ``(t - centroid) / scale`` and inverts via ``t_scaled * scale + centroid``.
    """
    xyz = np.asarray(pc_xyz[:, :3], dtype=np.float64)
    if scale_mode == "none":
        return xyz, np.zeros(3, dtype=np.float64), 1.0
    centroid = np.mean(xyz, axis=0)
    centered = xyz - centroid
    if scale_mode == "fixed":
        s = float(fixed_scale) if fixed_scale > 1e-6 else 0.20
    elif scale_mode == "unit":
        m = float(np.max(np.sqrt(np.sum(centered ** 2, axis=1))))
        s = m if m > 1e-6 else 1.0
    else:
        raise ValueError(f"Unknown pc_scale_mode: {scale_mode!r}")
    return centered / s, centroid, s


def format_object_size_tag(pc_xyz: np.ndarray) -> str:
    """Return physical object size & radius tag (in cm) from raw xyz in meters.

    Preserves true physical scale for the LLM + grasp head even when the point
    cloud fed to Point-BERT is unit-sphere normalized (normalize_pc=True).
    """
    xyz = np.asarray(pc_xyz[:, :3], dtype=np.float64)
    extents_cm = (xyz.max(axis=0) - xyz.min(axis=0)) * 100.0
    centroid = xyz.mean(axis=0)
    radius_cm = float(np.max(np.linalg.norm(xyz - centroid, axis=1))) * 100.0
    return (
        f"[Object size: {extents_cm[0]:.1f}x{extents_cm[1]:.1f}x{extents_cm[2]:.1f} cm, "
        f"radius: {radius_cm:.1f} cm]"
    )


def format_point_tokens(text: str, point_backbone_config: Dict, point_indicator: str = "<point>") -> str:
    patch_len = point_backbone_config["point_token_len"]
    replace = point_backbone_config["default_point_patch_token"] * patch_len
    if point_backbone_config.get("mm_use_point_start_end", False):
        replace = (
            point_backbone_config["default_point_start_token"]
            + replace
            + point_backbone_config["default_point_end_token"]
        )
    return text.replace(point_indicator, replace)


class GraspDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        tokenizer: transformers.PreTrainedTokenizer = None,
        point_backbone_config: Dict = None,
        hands: Sequence[str] = HAND_NAMES,
        pointnum: int = 8192,
        max_samples: int = None,
        use_contact: bool = False,
        instruction_level: Optional[str] = None,
        include_text_labels: bool = False,
        augmented_prompts_path: Optional[str] = None,
        use_color: bool = False,
        normalize_pc: bool = True,
        pc_scale_mode: Optional[str] = "fixed",
        pc_fixed_scale: float = 0.20,
        include_object_size: bool = True,
        compute_stats: bool = True,
        max_stat_samples: int = 2000,
        conv_template: str = "vicuna_v1_1",
        split: str = "train",
        split_ratio: float = 0.95,
        split_by_object: bool = False,
        hand_balance_alpha: float = 0.0,
        use_bound_prompt: bool = True,
        use_ar_pose_bins: bool = False,
        pc_cache_max: int = 12000,
    ):
        super().__init__()
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.point_backbone_config = point_backbone_config
        self.hands = list(hands)
        self.pointnum = pointnum
        self.use_contact = use_contact
        if instruction_level is None:
            self.instruction_level = "high" if use_contact else "low"
        else:
            self.instruction_level = instruction_level
        self.include_text_labels = include_text_labels
        self.use_bound_prompt = bool(use_bound_prompt)
        self.use_ar_pose_bins = bool(use_ar_pose_bins)
        self.pc_cache_max = int(pc_cache_max)
        # Shared-memory epoch counter so set_epoch() propagates to persistent DataLoader workers!
        self._shared_epoch = mp.RawValue("i", 0)
        self.obj_prov: Dict[str, Dict] = load_object_provenance_index(data_root)
        self._meta_cache: Dict[str, Dict] = {}
        self._panda_prov: Dict = {}
        panda_prov_path = os.path.join(data_root, "mid-level-data", "panda_provenance.pkl")
        if os.path.isfile(panda_prov_path):
            try:
                with open(panda_prov_path, "rb") as _pf:
                    self._panda_prov = pickle.load(_pf)
            except Exception:
                self._panda_prov = {}
        self.aug_dialogues: Dict[str, List[Dict[str, str]]] = {}
        if augmented_prompts_path and os.path.exists(augmented_prompts_path):
            with open(augmented_prompts_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("key") and rec.get("dialogues"):
                            self.aug_dialogues[rec["key"]] = rec["dialogues"]
                    except Exception:
                        pass
            print(
                f"[GraspDataset] Loaded {len(self.aug_dialogues)} Qwen-augmented "
                f"prompt keys from {augmented_prompts_path}"
            )
        self.use_color = use_color
        self.normalize_pc = normalize_pc
        if not normalize_pc:
            self.pc_scale_mode = "none"
        else:
            self.pc_scale_mode = pc_scale_mode or "fixed"
        self.pc_fixed_scale = float(pc_fixed_scale)
        self.include_object_size = include_object_size
        self.point_indicator = "<point>"
        self.split = split
        self.conv = conversation_lib.conv_templates[conv_template]

        self.pc_dir = os.path.join(data_root, "pc_8192")
        self.meta_dir = os.path.join(data_root, "mid-level-data")
        # Single readdir instead of thousands of per-object stat() calls on distributed filesystems
        self._available_pcs = set(os.listdir(self.pc_dir)) if os.path.isdir(self.pc_dir) else set()

        self._parquet_tables: Dict[str, Dict[str, List]] = {}
        self.index: List[Dict] = []
        for name in self.hands:
            self._build_index_for_hand(name)

        rng = np.random.RandomState(0)
        if split == "all":
            rng.shuffle(self.index)
        elif split_by_object:
            obj_codes = sorted({it["obj_code"] for it in self.index})
            rng.shuffle(obj_codes)
            cut = int(split_ratio * len(obj_codes))
            if split == "train":
                keep = set(obj_codes if split_ratio >= 1.0 else obj_codes[:cut])
            else:
                keep = set(obj_codes[cut:])
            self.index = [it for it in self.index if it["obj_code"] in keep]
            rng.shuffle(self.index)
        else:
            rng.shuffle(self.index)
            n = len(self.index)
            cut = int(split_ratio * n)
            if split == "train":
                self.index = self.index if split_ratio >= 1.0 else self.index[:cut]
            elif split == "val":
                self.index = self.index[cut:]

        if split == "train" and float(hand_balance_alpha) > 0.0 and len(self.index) > 0:
            alpha = float(hand_balance_alpha)
            by_hand: Dict[str, List[Dict]] = {}
            for it in self.index:
                by_hand.setdefault(it["hand"], []).append(it)
            if len(by_hand) > 1:
                total = len(self.index)
                weights = {h: (len(items) ** (1.0 - alpha)) for h, items in by_hand.items()}
                w_sum = sum(weights.values())
                balanced: List[Dict] = []
                counts_str = []
                for h, items in by_hand.items():
                    target = max(1, int(round(total * weights[h] / w_sum)))
                    n_h = len(items)
                    if target <= n_h:
                        chosen = items[:target]
                    else:
                        reps = target // n_h
                        rem = target % n_h
                        chosen = items * reps + items[:rem]
                    balanced.extend(chosen)
                    counts_str.append(f"{h}:{len(chosen)}({100.0*len(chosen)/total:.1f}%)")
                rng.shuffle(balanced)
                self.index = balanced
                print(f"[GraspDataset] Hand-balanced (alpha={alpha:.2f}): " + ", ".join(counts_str))

        if max_samples is not None:
            self.index = self.index[:max_samples]

        print(
            f"[GraspDataset] split={split} ratio={split_ratio} hands={self.hands} "
            f"level={self.instruction_level} size={len(self.index)} "
            f"bound_prompt={self.use_bound_prompt} ar_pose_bins={self.use_ar_pose_bins} "
            f"obj_prov={len(self.obj_prov)}"
        )

        self.hand_stats: Dict[str, Dict[str, np.ndarray]] = {}
        self._pc_cache: Dict[str, np.ndarray] = {}
        if compute_stats:
            self._compute_stats(max_stat_samples)

    @property
    def current_epoch(self) -> int:
        return int(self._shared_epoch.value)

    @current_epoch.setter
    def current_epoch(self, value: int) -> None:
        self._shared_epoch.value = max(0, int(value))

    def set_epoch(self, epoch: int) -> None:
        """Rotate deterministic 3-variant prompt phrasings [v0, v1, v2] across epochs (worker-safe)."""
        self._shared_epoch.value = max(0, int(epoch))

    def _pc_path(self, obj_code: str) -> str:
        return os.path.join(self.pc_dir, f"{obj_code}.npy")

    def _load_pc(self, obj_code: str) -> np.ndarray:
        """Load and cache object xyz point cloud (bounded FIFO cache for 60k+ objects)."""
        pc = self._pc_cache.get(obj_code)
        if pc is None:
            pc = np.load(self._pc_path(obj_code))[:, :3].astype(np.float32)
            if self.pc_cache_max > 0:
                if len(self._pc_cache) >= self.pc_cache_max:
                    self._pc_cache.pop(next(iter(self._pc_cache)))
                self._pc_cache[obj_code] = pc
        return pc

    def _find_parquet_shards(self, name: str) -> List[str]:
        """Auto-detect HuggingFace Multi-GraspSet-16M-pro Parquet shards for ``name``."""
        import glob as _glob
        candidates = []
        for sub in (
            os.path.join(self.data_root, "parquet"),
            os.path.join(self.data_root, "data"),
            self.data_root,
        ):
            if not os.path.isdir(sub):
                continue
            for pat in (f"{name}.parquet", f"{name}-*.parquet"):
                candidates.extend(sorted(_glob.glob(os.path.join(sub, pat))))
            if candidates:
                return candidates
        return []

    def _build_index_for_hand_parquet(self, name: str, pq_files: List[str]):
        import pyarrow.parquet as pq
        hid = HAND_NAME_TO_ID[name]
        cols_store = {
            "obj_code": [],
            "object_class": [],
            "level": [],
            "part": [],
            "contact_info": [],
            "prompt_v0": [],
            "prompt_v1": [],
            "prompt_v2": [],
            "pose": [],
        }
        want_cols = list(cols_store.keys())
        row_idx = 0
        count = 0
        for pqf in pq_files:
            tbl = pq.read_table(pqf, columns=want_cols)
            d = tbl.to_pydict()
            n_rows = tbl.num_rows
            for i in range(n_rows):
                oc = d["obj_code"][i]
                if f"{oc}.npy" not in self._available_pcs:
                    continue
                for k in want_cols:
                    cols_store[k].append(d[k][i])
                self.index.append(dict(
                    hand=name, hand_id=hid, obj_code=oc,
                    gi=row_idx, panda=(name == "panda"), parquet=True,
                ))
                row_idx += 1
                count += 1
        self._parquet_tables[name] = cols_store
        print(f"[GraspDataset]   {name}: {count} grasps (Parquet: {len(pq_files)} shard(s))")

    def _build_index_for_hand(self, name: str):
        path = os.path.join(self.meta_dir, f"{name}.pkl")
        if not os.path.exists(path):
            pq_files = self._find_parquet_shards(name)
            if pq_files:
                self._build_index_for_hand_parquet(name, pq_files)
                return
            print(f"[GraspDataset] WARNING: missing {path} and no Parquet shards, skip {name}")
            return
        with open(path, "rb") as f:
            meta = pickle.load(f)
        # Keep in _meta_cache before DataLoader fork() so workers share read-only memory via CoW
        self._meta_cache[name] = meta

        hid = HAND_NAME_TO_ID[name]
        count = 0
        for obj_code, entries in meta.items():
            if f"{obj_code}.npy" not in self._available_pcs:
                continue
            if name == "panda":
                if not isinstance(entries, dict):
                    continue
                for part, poses in entries.items():
                    for gi in self._iter_grasp_ids(poses):
                        self.index.append(dict(
                            hand=name, hand_id=hid, obj_code=obj_code,
                            part=part, gi=gi, panda=True,
                        ))
                        count += 1
            else:
                for gi in self._iter_grasp_ids(entries):
                    self.index.append(dict(
                        hand=name, hand_id=hid, obj_code=obj_code,
                        gi=gi, panda=False,
                    ))
                    count += 1
        print(f"[GraspDataset]   {name}: {count} grasps")

    @staticmethod
    def _iter_grasp_ids(entries):
        if isinstance(entries, dict):
            keys = list(entries.keys())
            try:
                return sorted(keys)
            except TypeError:
                return keys
        return range(len(entries))

    def _load_meta(self, name: str):
        if not hasattr(self, "_meta_cache"):
            self._meta_cache = {}
        if name not in self._meta_cache:
            with open(os.path.join(self.meta_dir, f"{name}.pkl"), "rb") as f:
                self._meta_cache[name] = pickle.load(f)
        return self._meta_cache[name]

    def _get_raw_with_meta(self, item):
        """Return (theta_raw, object_name, part_name, contact_info, bound_prompt)."""
        name = item["hand"]
        if item.get("parquet"):
            tbl = self._parquet_tables[name]
            gi = item["gi"]
            theta = np.asarray(tbl["pose"][gi], dtype=np.float64)
            obj_name = _clean_object_name(item["obj_code"], tbl["object_class"][gi], self.obj_prov)
            part_name = (tbl["part"][gi] or "").strip() or None
            contact = (tbl["contact_info"][gi] or "").strip() or None
            lvl = (tbl["level"][gi] or "mid").strip().lower()
            hand_disp = HAND_DISPLAY[name]
            def _reply(u: str) -> str:
                if part_name:
                    return f"Grasping the {part_name} of the {obj_name} with the {hand_disp}."
                return f"Grasping the {obj_name} with the {hand_disp}."
            variants = [
                {"user": tbl["prompt_v0"][gi], "assistant": _reply(tbl["prompt_v0"][gi])},
                {"user": tbl["prompt_v1"][gi], "assistant": _reply(tbl["prompt_v1"][gi])},
                {"user": tbl["prompt_v2"][gi], "assistant": _reply(tbl["prompt_v2"][gi])},
            ]
            bound_prompt = {
                "prompt_key": f"{name}|{lvl}|{obj_name}|{contact or part_name or ''}",
                "user": variants[0]["user"],
                "assistant": variants[0]["assistant"],
                "variants": variants,
            }
            return theta, obj_name, part_name, contact, bound_prompt

        meta = self._load_meta(name)
        bound_prompt = None
        if item["panda"]:
            oc = item["obj_code"]
            pt = item["part"]
            gi = item["gi"]
            pose = meta[oc][pt][gi]
            theta = _theta_from_panda_pose(pose)
            obj_name = _clean_object_name(oc, obj_prov=self.obj_prov)
            part_name = str(pt).replace("_", " ").strip()
            contact = f"the gripper fingers touch the {part_name} of {obj_name}"
            if self._panda_prov:
                p_list = self._panda_prov.get(oc, {}).get(pt)
                if isinstance(p_list, (list, tuple)) and isinstance(gi, int) and 0 <= gi < len(p_list):
                    pe = p_list[gi]
                    if isinstance(pe, dict):
                        bound_prompt = pe.get("bound_prompt")
                        if pe.get("object_class"):
                            obj_name = _clean_object_name(oc, pe.get("object_class"), self.obj_prov)
        else:
            entry = meta[item["obj_code"]][item["gi"]]
            theta = _theta_from_dex_angle(entry["angle"])
            obj_name = _clean_object_name(item["obj_code"], entry.get("object_class"), self.obj_prov)
            ci = entry.get("contact_info")
            if isinstance(ci, (list, tuple)):
                ci = ci[0] if len(ci) else None
            contact = ci
            part_name = _extract_part_name(entry, contact)
            bound_prompt = entry.get("bound_prompt")
        return theta, obj_name, part_name, contact, bound_prompt

    def _get_raw(self, item):
        """Return (theta_raw, object_name, part_name, contact_info)."""
        theta, obj_name, part_name, contact, _ = self._get_raw_with_meta(item)
        return theta, obj_name, part_name, contact

    @staticmethod
    def _pc_norm(pc):
        centroid = np.mean(pc[:, :3], axis=0)
        xyz = pc[:, :3] - centroid
        m = np.max(np.sqrt(np.sum(xyz ** 2, axis=1)))
        m = m if m > 1e-6 else 1.0
        xyz = xyz / m
        return xyz, centroid, m

    def _transform_theta(self, theta, centroid, m):
        theta = theta.copy()
        theta[:3] = (theta[:3] - centroid) / m
        return theta

    def _compute_stats(self, max_stat_samples):
        per_hand = {n: [] for n in self.hands}
        budget = {n: max(1, max_stat_samples // max(1, len(self.hands))) for n in self.hands}
        for item in self.index:
            name = item["hand"]
            if len(per_hand[name]) >= budget[name]:
                continue
            try:
                theta, _, _, _ = self._get_raw(item)
            except (KeyError, IndexError, TypeError):
                continue
            if self.pc_scale_mode != "none":
                try:
                    pc = self._load_pc(item["obj_code"])
                except Exception:
                    continue
                _, centroid, s = scale_pointcloud(pc, self.pc_scale_mode, self.pc_fixed_scale)
                theta = self._transform_theta(theta, centroid, s)
            per_hand[name].append(theta)
            if all(len(per_hand[n]) >= budget[n] for n in self.hands):
                break
        for name, lst in per_hand.items():
            if not lst:
                continue
            arr = np.stack(lst, axis=0)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            std[std < 1e-4] = 1.0
            self.hand_stats[name] = dict(mean=mean, std=std)
            print(f"[GraspDataset]   stats[{name}] n={len(lst)} dof={arr.shape[1]}")

    def apply_stats_to_model(self, model):
        for name, st in self.hand_stats.items():
            model.normalizer.set_stats(
                name,
                torch.tensor(st["mean"], dtype=torch.float32),
                torch.tensor(st["std"], dtype=torch.float32),
            )

    def _sample_instruction_and_reply(self, idx: int, hand_name: str, obj_name: str,
                                      part_name: Optional[str], contact: Optional[str],
                                      bound_prompt: Optional[Dict] = None,
                                      obj_code: str = ""):
        tok = HAND_SPECS[hand_name]["token"]
        hand_disp = HAND_DISPLAY[hand_name]
        pose_suffix = ""
        if self.use_ar_pose_bins and isinstance(bound_prompt, dict):
            pose_suffix = _format_pose_bins_text(bound_prompt.get("pose_bins"))

        level = self.instruction_level
        if level == "bound" and self.use_bound_prompt and isinstance(bound_prompt, dict):
            variants = bound_prompt.get("variants") or [bound_prompt]
            vi = (self.current_epoch % len(variants)) if self.split == "train" else 0
            chosen = variants[vi]
            user_text = str(chosen.get("user", "")).strip()
            if tok not in user_text:
                user_text = f"{tok} {user_text}"
            if self.use_ar_pose_bins:
                reply_text = str(chosen.get("assistant_with_pose") or chosen.get("assistant", "")).strip()
                if pose_suffix and "<pose>" not in reply_text:
                    reply_text = f"{reply_text} {pose_suffix}".strip()
            else:
                reply_text = str(chosen.get("assistant", "")).strip()
            return user_text, reply_text

        if level == "stage2_mix":
            level = "mid" if (part_name and (idx % 2 == 1)) else "low"
        elif level == "all":
            # Deterministic 2 : 1 : 1 (HIGH : MID : LOW) ratio per grasp (zero duplication)
            r = idx % 4
            if r in (0, 1) and contact:
                level = "high"
            elif r in (0, 1, 2) and part_name:
                level = "mid"
            else:
                level = "low"

        if level == "high" and contact:
            detail = str(contact).strip()
            eff_level = "high"
        elif level == "mid" and part_name:
            detail = str(part_name).strip()
            eff_level = "mid"
        else:
            detail = ""
            eff_level = "low"

        # 1. If pre-bound deterministic 3-variant prompt matches eff_level, rotate [v0, v1, v2] by epoch!
        if self.use_bound_prompt and isinstance(bound_prompt, dict):
            bp_parts = str(bound_prompt.get("prompt_key", "")).split("|")
            bp_level = bp_parts[1] if len(bp_parts) >= 2 else ""
            if bp_level == eff_level:
                variants = bound_prompt.get("variants") or [bound_prompt]
                vi = (self.current_epoch % len(variants)) if self.split == "train" else 0
                chosen = variants[vi]
                user_text = str(chosen.get("user", "")).strip()
                if tok not in user_text:
                    user_text = f"{tok} {user_text}"
                if self.use_ar_pose_bins:
                    reply_text = str(chosen.get("assistant_with_pose") or chosen.get("assistant", "")).strip()
                    if pose_suffix and "<pose>" not in reply_text:
                        reply_text = f"{reply_text} {pose_suffix}".strip()
                else:
                    reply_text = str(chosen.get("assistant", "")).strip()
                return user_text, reply_text

        # 2. Prefer Qwen3.5 augmented natural dialogues with deterministic 3-variant epoch rotation
        aug_key = f"{hand_name}|{eff_level}|{obj_name}|{detail}"
        if aug_key in self.aug_dialogues:
            variants = self.aug_dialogues[aug_key]
            n_v = len(variants)
            v0 = _stable_variant_idx(f"{hand_name}::{obj_code}::{idx}::{eff_level}", n_v)
            stride = 2 if n_v >= 5 else 1
            ep_slot = (self.current_epoch % 3) if self.split == "train" else 0
            chosen = variants[(v0 + ep_slot * stride) % n_v]
            user_text = chosen["user"].strip()
            if tok not in user_text:
                user_text = f"{tok} {user_text}"
            reply_text = chosen["assistant"].strip()
            if pose_suffix and "<pose>" not in reply_text:
                reply_text = f"{reply_text} {pose_suffix}".strip()
            return user_text, reply_text

        if eff_level == "high":
            tmpl = HIGH_TEMPLATES[(idx + self.current_epoch) % len(HIGH_TEMPLATES)]
            instr = tmpl.format(tok=tok, hand=hand_disp, obj=obj_name, contact=detail)
            reply = f"To grasp the {obj_name} with the {hand_disp}, {detail}."
        elif eff_level == "mid":
            tmpl = MID_TEMPLATES[(idx + self.current_epoch) % len(MID_TEMPLATES)]
            instr = tmpl.format(tok=tok, hand=hand_disp, obj=obj_name, part=detail)
            reply = f"The {hand_disp} grasps the {detail} of the {obj_name} stably."
        else:
            tmpl = LOW_TEMPLATES[(idx + self.current_epoch) % len(LOW_TEMPLATES)]
            instr = tmpl.format(tok=tok, hand=hand_disp, obj=obj_name)
            reply = f"The {hand_disp} forms a stable grasp pose on the {obj_name}."
        if pose_suffix:
            reply = f"{reply} {pose_suffix}".strip()
        return instr, reply

    def _build_tokens(self, idx: int, hand_name: str, obj_name: str,
                      part_name: Optional[str], contact: Optional[str],
                      size_tag: Optional[str] = None,
                      bound_prompt: Optional[Dict] = None,
                      obj_code: str = ""):
        instr, reply = self._sample_instruction_and_reply(
            idx, hand_name, obj_name, part_name, contact,
            bound_prompt=bound_prompt, obj_code=obj_code,
        )
        prefix = f"{self.point_indicator}\n{size_tag}\n{instr}" if size_tag else f"{self.point_indicator}\n{instr}"
        value = format_point_tokens(prefix, self.point_backbone_config, self.point_indicator)

        conv = self.conv.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], value)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0]

        if not self.include_text_labels:
            return prompt_ids, prompt_ids, None

        eos = self.tokenizer.eos_token or ""
        reply_ids = self.tokenizer(reply + eos, add_special_tokens=False, return_tensors="pt").input_ids[0]
        full_ids = torch.cat([prompt_ids, reply_ids], dim=0)
        labels = torch.full_like(full_ids, IGNORE_INDEX)
        labels[prompt_ids.shape[0]:] = reply_ids
        return full_ids, prompt_ids, labels

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        item = self.index[idx]
        name = item["hand"]
        theta, obj_name, part_name, contact, bound_prompt = self._get_raw_with_meta(item)

        pc = self._load_pc(item["obj_code"]).astype(np.float64)
        size_tag = format_object_size_tag(pc) if self.include_object_size else None
        xyz, centroid, s = scale_pointcloud(pc, self.pc_scale_mode, self.pc_fixed_scale)
        if self.pc_scale_mode != "none":
            theta = self._transform_theta(theta, centroid, s)

        points = xyz.astype(np.float32)
        if self.use_color:
            color = np.zeros((points.shape[0], 3), dtype=np.float32)
            points = np.concatenate([points, color], axis=1)

        if name in self.hand_stats:
            st = self.hand_stats[name]
            theta = (theta - st["mean"]) / st["std"]

        input_ids, prompt_ids, labels = self._build_tokens(
            idx, name, obj_name, part_name, contact,
            size_tag=size_tag, bound_prompt=bound_prompt, obj_code=item["obj_code"],
        )
        data = dict(
            input_ids=input_ids,
            grasp_input_ids=prompt_ids,
            point_clouds=torch.from_numpy(points),
            hand_id=item["hand_id"],
            grasp_pose=torch.from_numpy(theta.astype(np.float32)),
        )
        if labels is not None:
            data["labels"] = labels
        return data


class PointCaptionDataset(Dataset):
    """Point-cloud caption / dialogue dataset compatible with PointLLM & Gemini JSONs.

    Expected JSON entry format (PointLLM / Gemini):
        {"object_id": "...", "conversations": [{"from": "human", "value": "..."},
                                               {"from": "gpt",   "value": "..."}]}
    Point cloud files are resolved as either ``{object_id}_{pointnum}.npy``
    (PointLLM Objaverse layout) or ``{object_id}.npy`` (Multi-GraspSet layout).
    """

    def __init__(
        self,
        data_path: str,
        anno_path: str,
        tokenizer: transformers.PreTrainedTokenizer,
        point_backbone_config: Dict,
        pointnum: int = 8192,
        use_color: bool = False,
        normalize_pc: bool = True,
        conv_template: str = "vicuna_v1_1",
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.point_backbone_config = point_backbone_config
        self.pointnum = pointnum
        self.use_color = use_color
        self.normalize_pc = normalize_pc
        self.conv = conversation_lib.conv_templates[conv_template]
        self.point_indicator = "<point>"

        self.samples = []
        max_caption_chars = int(os.environ.get("CAPTION_MAX_CHARS", "0") or 0)
        n_skipped_long = 0
        if anno_path.endswith(".jsonl"):
            # Fast unified JSONL format: {"pc_path": "/abs/path.npy", "conversations": [...]}
            with open(anno_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    pc_p = entry.get("pc_path")
                    convs = entry.get("conversations", [])
                    if not pc_p or len(convs) < 2:
                        continue
                    if max_caption_chars > 0:
                        n_chars = sum(len(str(c.get("value", ""))) for c in convs)
                        if n_chars > max_caption_chars:
                            n_skipped_long += 1
                            continue
                    self.samples.append((pc_p, convs))
                    if max_samples is not None and len(self.samples) >= max_samples:
                        break
            skip_msg = f" (filtered {n_skipped_long:,d} > {max_caption_chars} chars)" if max_caption_chars > 0 else ""
            print(f"[PointCaptionDataset] loaded {len(self.samples):,d} unified VQA samples from {anno_path}{skip_msg}")
        else:
            with open(anno_path, "r") as f:
                raw = json.load(f)

            # Auto-detect PointLLM Objaverse layout (data_path/8192_npy/{oid}_8192.npy)
            pc_dir = data_path
            sub_dir = os.path.join(data_path, f"{pointnum}_npy")
            if os.path.isdir(sub_dir):
                pc_dir = sub_dir
            self.pc_dir = pc_dir

            # Detect filename pattern once from first matching entry (avoids excessive stat() calls)
            suffix = None
            for entry in raw[:200]:
                oid = entry.get("object_id")
                if not oid:
                    continue
                if os.path.exists(os.path.join(pc_dir, f"{oid}_{pointnum}.npy")):
                    suffix = f"_{pointnum}.npy"
                    break
                if os.path.exists(os.path.join(pc_dir, f"{oid}.npy")):
                    suffix = ".npy"
                    break

            if suffix is not None:
                for entry in raw:
                    oid = entry.get("object_id")
                    if not oid:
                        continue
                    convs = entry.get("conversations", [])
                    if len(convs) < 2:
                        continue
                    self.samples.append((os.path.join(pc_dir, f"{oid}{suffix}"), convs))
                    if max_samples is not None and len(self.samples) >= max_samples:
                        break

            print(f"[PointCaptionDataset] loaded {len(self.samples):,d} caption samples from {anno_path} (pc_dir={pc_dir}, suffix={suffix})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Retry neighbor on rare missing file (since we avoided 70k stat() calls at init)
        for attempt in range(5):
            pc_path, convs = self.samples[(idx + attempt) % len(self.samples)]
            if os.path.exists(pc_path):
                break
        pc = np.load(pc_path).astype(np.float64)
        # Ensure exact self.pointnum points (handles GAPartNet / non-8192 point clouds cleanly!)
        if pc.shape[0] != self.pointnum:
            if pc.shape[0] > self.pointnum:
                p_idx = np.linspace(0, pc.shape[0] - 1, self.pointnum, dtype=np.int64)
            else:
                p_idx = np.resize(np.arange(pc.shape[0], dtype=np.int64), self.pointnum)
            pc = pc[p_idx]
        xyz = pc[:, :3]
        if self.normalize_pc:
            xyz, _, _ = GraspDataset._pc_norm(xyz)
        points = xyz.astype(np.float32)
        if self.use_color:
            if pc.shape[1] >= 6:
                color = pc[:, 3:6].astype(np.float32)
            else:
                color = np.zeros((points.shape[0], 3), dtype=np.float32)
            points = np.concatenate([points, color], axis=1)

        user_msg = convs[0]["value"]
        if self.point_indicator not in user_msg:
            user_msg = f"{self.point_indicator}\n{user_msg}"
        user_msg = format_point_tokens(user_msg, self.point_backbone_config, self.point_indicator)
        asst_msg = convs[1]["value"]

        conv = self.conv.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], user_msg)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0]

        eos = self.tokenizer.eos_token or ""
        reply_ids = self.tokenizer(asst_msg + eos, add_special_tokens=False, return_tensors="pt").input_ids[0]
        full_ids = torch.cat([prompt_ids, reply_ids], dim=0)[:self.tokenizer.model_max_length]
        labels = torch.full_like(full_ids, IGNORE_INDEX)
        labels[prompt_ids.shape[0]:] = full_ids[prompt_ids.shape[0]:]

        return dict(
            input_ids=full_ids,
            labels=labels,
            point_clouds=torch.from_numpy(points),
            hand_id=-1,
            grasp_pose=None,
        )


class MixedGraspCaptionDataset(Dataset):
    """Mixes GraspDataset with PointCaptionDataset for Stage II joint training (Sec. 4.4 / App. G).

    Supports EITHER:
      - ``caption_target_epochs`` (e.g. 0.5): sets per-epoch VQA slots so total VQA samples
        seen over ``total_train_epochs`` equals EXACTLY ``caption_target_epochs * len(caption_ds)``,
        advancing non-overlapping VQA slices across epochs via ``set_epoch(ep)``!
      - ``caption_ratio`` (legacy fallback when ``caption_target_epochs`` is None/<=0).
    """

    def __init__(
        self,
        grasp_ds: GraspDataset,
        caption_ds: PointCaptionDataset,
        caption_ratio: float = 0.2,
        caption_target_epochs: Optional[float] = None,
        total_train_epochs: float = 1.0,
    ):
        super().__init__()
        self.grasp_ds = grasp_ds
        self.caption_ds = caption_ds
        self.n_grasp = len(grasp_ds)
        self._shared_epoch = mp.RawValue("i", 0)
        if len(caption_ds) == 0:
            self.n_caption = 0
        elif caption_target_epochs is not None and float(caption_target_epochs) > 0.0:
            eff_ep = max(1e-6, float(total_train_epochs))
            self.n_caption = max(1, int(round(len(caption_ds) * float(caption_target_epochs) / eff_ep)))
        elif caption_ratio <= 0.0:
            self.n_caption = 0
        else:
            self.n_caption = max(1, int(self.n_grasp * caption_ratio / max(1e-6, 1.0 - caption_ratio)))
        eff_ratio = self.n_caption / max(1, self.n_grasp + self.n_caption)
        print(
            f"[MixedGraspCaptionDataset] grasp={self.n_grasp:,d}, caption_slots/ep={self.n_caption:,d} "
            f"(vqa_share={eff_ratio*100:.1f}%, pool={len(caption_ds):,d}, "
            f"target_vqa_epochs={caption_target_epochs}, train_epochs={total_train_epochs})"
        )

    @property
    def current_epoch(self) -> int:
        return int(self._shared_epoch.value)

    @current_epoch.setter
    def current_epoch(self, value: int) -> None:
        self._shared_epoch.value = max(0, int(value))

    def set_epoch(self, epoch: int) -> None:
        ep = max(0, int(epoch))
        self._shared_epoch.value = ep
        if hasattr(self.grasp_ds, "set_epoch"):
            self.grasp_ds.set_epoch(ep)

    def __len__(self):
        return self.n_grasp + self.n_caption

    def __getitem__(self, idx):
        if idx < self.n_grasp:
            return self.grasp_ds[idx]
        # Advance VQA window cleanly per epoch so multi-epoch Stage 2 sees zero duplicate VQA slices!
        cap_idx = (idx - self.n_grasp + self.current_epoch * self.n_caption) % len(self.caption_ds)
        return self.caption_ds[cap_idx]


def _pad_1d(tensors: List[torch.Tensor], pad_value: int, padding_side: str = "right") -> torch.Tensor:
    max_len = max(t.shape[0] for t in tensors)
    out = tensors[0].new_full((len(tensors), max_len), pad_value)
    for i, t in enumerate(tensors):
        L = t.shape[0]
        if padding_side == "left":
            out[i, max_len - L:] = t
        else:
            out[i, :L] = t
    return out


@dataclass
class DataCollatorForGraspDataset(object):
    tokenizer: transformers.PreTrainedTokenizer
    padding_side: str = "right"

    def __call__(self, instances: Sequence[Dict]) -> Dict:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        raw_ids = [ins["input_ids"] for ins in instances]
        input_ids = _pad_1d(raw_ids, pad_value=pad_id, padding_side=self.padding_side)

        # Build exact attention mask (handles cases where pad_token_id == eos_token_id)
        max_len = input_ids.shape[1]
        attention_mask = torch.zeros((len(instances), max_len), dtype=torch.long)
        for i, t in enumerate(raw_ids):
            L = t.shape[0]
            if self.padding_side == "left":
                attention_mask[i, max_len - L:] = 1
            else:
                attention_mask[i, :L] = 1

        batch = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            point_clouds=torch.stack([ins["point_clouds"] for ins in instances]),
            hand_ids=[ins.get("hand_id", -1) for ins in instances],
            grasp_poses=[ins.get("grasp_pose", None) for ins in instances],
        )

        if any("grasp_input_ids" in ins and ins["grasp_input_ids"] is not None for ins in instances):
            raw_gids = [
                ins["grasp_input_ids"] if ("grasp_input_ids" in ins and ins["grasp_input_ids"] is not None) else ins["input_ids"]
                for ins in instances
            ]
            g_input_ids = _pad_1d(raw_gids, pad_value=pad_id, padding_side=self.padding_side)
            g_max_len = g_input_ids.shape[1]
            g_mask = torch.zeros((len(instances), g_max_len), dtype=torch.long)
            for i, t in enumerate(raw_gids):
                L = t.shape[0]
                if self.padding_side == "left":
                    g_mask[i, g_max_len - L:] = 1
                else:
                    g_mask[i, :L] = 1
            batch["grasp_input_ids"] = g_input_ids
            batch["grasp_attention_mask"] = g_mask

        if any("labels" in ins and ins["labels"] is not None for ins in instances):
            raw_labels = []
            for ins in instances:
                if "labels" in ins and ins["labels"] is not None:
                    raw_labels.append(ins["labels"])
                else:
                    raw_labels.append(torch.full_like(ins["input_ids"], IGNORE_INDEX))
            batch["labels"] = _pad_1d(raw_labels, pad_value=IGNORE_INDEX, padding_side=self.padding_side)

        return batch


def make_grasp_data_module(tokenizer, data_args):
    conv_template = getattr(data_args, "conv_template", "vicuna_v1_1")
    padding_side = getattr(data_args, "padding_side", getattr(tokenizer, "padding_side", "right"))

    train_ds = GraspDataset(
        data_root=data_args.data_root,
        tokenizer=tokenizer,
        point_backbone_config=data_args.point_backbone_config,
        hands=data_args.hands,
        pointnum=data_args.pointnum,
        max_samples=getattr(data_args, "max_samples", None),
        use_contact=getattr(data_args, "use_contact", False),
        instruction_level=getattr(data_args, "instruction_level", None),
        include_text_labels=getattr(data_args, "include_text_labels", False),
        augmented_prompts_path=getattr(data_args, "augmented_prompts_path", None),
        use_color=getattr(data_args, "use_color", False),
        normalize_pc=getattr(data_args, "normalize_pc", True),
        pc_scale_mode=getattr(data_args, "pc_scale_mode", "fixed"),
        pc_fixed_scale=getattr(data_args, "pc_fixed_scale", 0.20),
        include_object_size=getattr(data_args, "include_object_size", True),
        compute_stats=True,
        max_stat_samples=getattr(data_args, "max_stat_samples", 2000),
        conv_template=conv_template,
        split="train",
        split_ratio=getattr(data_args, "split_ratio", 0.95),
        split_by_object=getattr(data_args, "split_by_object", False),
        hand_balance_alpha=getattr(data_args, "hand_balance_alpha", 0.0),
        use_bound_prompt=getattr(data_args, "use_bound_prompt", True),
        use_ar_pose_bins=getattr(data_args, "use_ar_pose_bins", False),
        pc_cache_max=getattr(data_args, "pc_cache_max", 12000),
    )

    caption_data_path = getattr(data_args, "caption_data_path", None)
    caption_anno_path = getattr(data_args, "caption_anno_path", None)
    caption_mix_ratio = float(getattr(data_args, "caption_mix_ratio", 0.2))
    caption_target_epochs = getattr(data_args, "caption_target_epochs", None)
    total_train_epochs = float(getattr(data_args, "total_train_epochs", 1.0))

    final_ds = train_ds
    if caption_anno_path and os.path.exists(caption_anno_path) and (caption_anno_path.endswith(".jsonl") or caption_data_path):
        cap_ds = PointCaptionDataset(
            data_path=caption_data_path or "",
            anno_path=caption_anno_path,
            tokenizer=tokenizer,
            point_backbone_config=data_args.point_backbone_config,
            pointnum=data_args.pointnum,
            use_color=getattr(data_args, "use_color", False),
            normalize_pc=getattr(data_args, "normalize_pc", True),
            conv_template=conv_template,
            max_samples=getattr(data_args, "max_caption_samples", None),
        )
        if len(cap_ds) > 0:
            if getattr(data_args, "caption_only", False):
                final_ds = cap_ds
            else:
                final_ds = MixedGraspCaptionDataset(
                    train_ds,
                    cap_ds,
                    caption_ratio=caption_mix_ratio,
                    caption_target_epochs=caption_target_epochs,
                    total_train_epochs=total_train_epochs,
                )

    collator = DataCollatorForGraspDataset(tokenizer=tokenizer, padding_side=padding_side)
    return dict(
        train_dataset=final_ds,
        grasp_dataset=train_ds,
        eval_dataset=None,
        data_collator=collator,
    )
