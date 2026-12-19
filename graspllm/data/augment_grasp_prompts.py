"""Prompt Augmentation Pipeline using local Qwen3.5-4B.

Refines Multi-GraspSet's rigid templates / contact annotations into natural,
diverse (user, assistant) grasping dialogues across all three granularities:
  - ``low``  : object-level (hand + object)
  - ``mid``  : part-level (hand + object + target part)
  - ``high`` : contact-level (hand + object + exact per-finger contact info)

Because ~900k grasp poses share only ~5,000 unique (hand, level, object, detail)
tuples, deduplicating by key lets Qwen3.5-4B generate 3 diverse dialogues per
unique key (~15,000 dialogues covering 100% of Multi-GraspSet) efficiently on
a multi-GPU node.

Usage (single GPU or multi-GPU sharded):
    python graspllm/data/augment_grasp_prompts.py \
        --model_path Qwen/Qwen3.5-4B \
        --data_root  ./data/Multi-GraspSet-16M-pro/mini \
        --output_jsonl ./data/Multi-GraspSet-16M-pro/mini/augmented_prompts.jsonl \
        --num_variants 3 --batch_size 64
"""

import argparse
import json
import os
import pickle
import re
import time
from typing import Dict, List, Set, Tuple

import torch
import transformers
from tqdm import tqdm

from graspllm.data.grasp_dataset import (
    HAND_DISPLAY,
    _clean_object_name,
    _extract_part_name,
)
from graspllm.model.grasp_modules import HAND_NAMES

SYSTEM_PROMPT = (
    "You are a robotics dataset annotator creating natural, diverse English "
    "user-assistant conversations for language-guided robotic grasping.\n"
    "Rules:\n"
    "1. Strictly preserve ALL semantic details: exact robotic hand name, exact "
    "object name, exact part name (if given), and exact finger-to-part contact "
    "constraints (if given). Never add, drop, or swap fingers or parts.\n"
    "2. Vary sentence structure and phrasing naturally across variants.\n"
    "3. Each 'user' message is a natural grasping instruction or question.\n"
    "4. Each 'assistant' message is a concise 1-sentence verbal response "
    "acknowledging the grasp intent (do NOT output numbers or coordinates).\n"
    "5. Output ONLY a valid JSON array of objects with keys 'user' and 'assistant'. "
    "No markdown fences, no explanations."
)


def make_key(hand: str, level: str, obj_name: str, detail: str) -> str:
    return f"{hand}|{level}|{obj_name}|{detail}"


def collect_unique_specs(data_root: str, hands: List[str]) -> List[Dict]:
    """Collect all unique (hand, level, object, detail) tuples from Multi-GraspSet."""
    meta_dir = os.path.join(data_root, "mid-level-data")
    seen: Set[str] = set()
    specs: List[Dict] = []

    def _add(hand: str, level: str, obj_name: str, detail: str):
        k = make_key(hand, level, obj_name, detail)
        if k not in seen:
            seen.add(k)
            specs.append(dict(key=k, hand=hand, level=level, object=obj_name, detail=detail))

    for hand in hands:
        pkl_path = os.path.join(meta_dir, f"{hand}.pkl")
        if not os.path.exists(pkl_path):
            print(f"[collect] WARNING: missing {pkl_path}, skip {hand}")
            continue
        with open(pkl_path, "rb") as f:
            meta = pickle.load(f)
        for obj_code, entries in meta.items():
            if hand == "panda":
                if not isinstance(entries, dict):
                    continue
                obj_name = _clean_object_name(obj_code)
                _add(hand, "low", obj_name, "")
                for part in entries.keys():
                    part_clean = str(part).replace("_", " ").strip()
                    if part_clean:
                        _add(hand, "mid", obj_name, part_clean)
                        contact = f"the gripper fingers touch the {part_clean} of {obj_name}"
                        _add(hand, "high", obj_name, contact)
            else:
                it = entries.values() if isinstance(entries, dict) else entries
                for entry in it:
                    if not isinstance(entry, dict):
                        continue
                    obj_name = _clean_object_name(obj_code, entry.get("object_class"))
                    ci = entry.get("contact_info")
                    if isinstance(ci, (list, tuple)):
                        ci = ci[0] if len(ci) else None
                    ci_str = str(ci).strip() if ci else ""
                    part_name = _extract_part_name(entry, ci_str)
                    _add(hand, "low", obj_name, "")
                    if part_name:
                        _add(hand, "mid", obj_name, part_name)
                    if ci_str:
                        _add(hand, "high", obj_name, ci_str)

    specs.sort(key=lambda x: x["key"])
    return specs


def build_user_prompt(spec: Dict, num_variants: int, style_hint: str = "") -> str:
    hand_disp = HAND_DISPLAY[spec["hand"]]
    obj = spec["object"]
    lvl = spec["level"]
    detail = spec["detail"]
    style_line = f"- Style focus: {style_hint}\n" if style_hint else ""

    if lvl == "low":
        return (
            f"Generate {num_variants} diverse user-assistant grasping dialogues.\n"
            f"- Robotic hand: {hand_disp}\n"
            f"- Object: {obj}\n"
            f"- Granularity: object-level (do NOT mention specific parts or individual fingers).\n"
            f"{style_line}"
            f"Return a JSON array of {num_variants} objects: "
            f'[{{"user": "...", "assistant": "..."}}, ...]'
        )
    elif lvl == "mid":
        return (
            f"Generate {num_variants} diverse user-assistant grasping dialogues.\n"
            f"- Robotic hand: {hand_disp}\n"
            f"- Object: {obj}\n"
            f"- Target part to grasp: {detail}\n"
            f"- Granularity: part-level (specify grasping the {detail} of the {obj}, "
            f"do NOT invent individual finger assignments).\n"
            f"{style_line}"
            f"Return a JSON array of {num_variants} objects: "
            f'[{{"user": "...", "assistant": "..."}}, ...]'
        )
    else:
        return (
            f"Generate {num_variants} diverse user-assistant grasping dialogues.\n"
            f"- Robotic hand: {hand_disp}\n"
            f"- Object: {obj}\n"
            f"- Required finger-contact specification: {detail}\n"
            f"- Granularity: fine-grained contact-level (preserve EVERY finger and object part "
            f"mentioned in the contact specification accurately, phrased naturally).\n"
            f"{style_line}"
            f"Return a JSON array of {num_variants} objects: "
            f'[{{"user": "...", "assistant": "..."}}, ...]'
        )


def parse_dialogues_json(text: str) -> List[Dict[str, str]]:
    """Extract and validate a JSON list of {'user': ..., 'assistant': ...} dicts."""
    text = text.strip()
    # Strip any residual <think>...</think> block if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    candidate = text[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    valid = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        u = str(item.get("user", "")).strip()
        a = str(item.get("assistant", "")).strip()
        if len(u) >= 8 and len(a) >= 8:
            valid.append({"user": u, "assistant": a})
    return valid


def load_qwen3_5_text_generator(model_path: str, device: str):
    """Load Qwen3.5-4B text LM cleanly in bf16 for fast batched generation."""
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from graspllm.model.graspllm_qwen3_5 import _load_qwen3_5_vlm_weights_into_model

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with open(os.path.join(model_path, "config.json"), "r") as f:
        raw_cfg = json.load(f)

    if raw_cfg.get("model_type") == "qwen3_5":
        text_cfg_dict = dict(raw_cfg.get("text_config", raw_cfg))
        if "tie_word_embeddings" in raw_cfg and "tie_word_embeddings" not in text_cfg_dict:
            text_cfg_dict["tie_word_embeddings"] = raw_cfg["tie_word_embeddings"]
        cfg = Qwen3_5TextConfig(**text_cfg_dict)
        model = Qwen3_5ForCausalLM(cfg)
        _load_qwen3_5_vlm_weights_into_model(model, model_path)
        model = model.to(device=device, dtype=torch.bfloat16).eval()
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16
        ).to(device).eval()

    return model, tokenizer


def wait_until_model_ready(model_path: str, poll_sec: int = 30):
    """Optionally wait until all safetensors shards in model_path finish downloading."""
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    while True:
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                shards = sorted(set(json.load(f)["weight_map"].values()))
            missing = [s for s in shards if not os.path.exists(os.path.join(model_path, s))]
            if not missing:
                print(f"[wait] All {len(shards)} shards ready in {model_path}!", flush=True)
                return
            print(f"[wait] Waiting for shards: {missing} (checking again in {poll_sec}s)...", flush=True)
        else:
            print(f"[wait] Waiting for {idx_path}...", flush=True)
        time.sleep(poll_sec)


STYLE_HINTS = [
    "direct imperative commands and concise robot confirmations",
    "polite conversational questions (e.g., How can..., Could you..., What is the best way...)",
    "task-oriented phrasing from a human operator instructing a robot",
    "demonstration-style requests (e.g., Demonstrate..., Show the pose..., Execute a grasp...)",
    "casual everyday phrasing with varied verbs (hold, grip, pick up, secure, grab)",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data_root", default=os.environ.get("GRASPLLM_DATA_ROOT", "./data/Multi-GraspSet-16M-pro/mini"))
    ap.add_argument("--output_jsonl", default="./data/augmented_prompts.jsonl")
    ap.add_argument("--existing_jsonl", default=None, help="Optional existing JSONL to count already-generated variants")
    ap.add_argument("--hands", nargs="+", default=list(HAND_NAMES))
    ap.add_argument("--num_variants", type=int, default=3)
    ap.add_argument("--target_low", type=int, default=None, help="Target variants for low-level keys")
    ap.add_argument("--target_mid", type=int, default=None, help="Target variants for mid-level keys")
    ap.add_argument("--target_high", type=int, default=None, help="Target variants for high-level keys")
    ap.add_argument("--variants_per_call", type=int, default=7, help="Max variants generated per LLM call")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_keys", type=int, default=None, help="Optional cap for quick testing")
    ap.add_argument("--wait_for_model", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.wait_for_model:
        wait_until_model_ready(args.model_path)

    all_specs = collect_unique_specs(args.data_root, args.hands)
    print(f"[augment] Total unique (hand, level, obj, detail) keys: {len(all_specs)}", flush=True)

    # Shard for multi-GPU parallelism
    shard_specs = [s for i, s in enumerate(all_specs) if i % args.num_shards == args.shard_id]
    if args.max_keys is not None:
        shard_specs = shard_specs[: args.max_keys]

    # Count existing variants per key from existing_jsonl and output_jsonl
    existing_counts: Dict[str, int] = {}
    for p in (args.existing_jsonl, args.output_jsonl):
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("key") and rec.get("dialogues"):
                            existing_counts[rec["key"]] = existing_counts.get(rec["key"], 0) + len(rec["dialogues"])
                    except Exception:
                        pass

    target_by_lvl = {
        "low": args.target_low or args.num_variants,
        "mid": args.target_mid or args.num_variants,
        "high": args.target_high or args.num_variants,
    }

    # Build generation tasks: each task asks for up to variants_per_call fresh dialogues with a style hint
    tasks = []
    for sp in shard_specs:
        need = target_by_lvl[sp["level"]] - existing_counts.get(sp["key"], 0)
        round_idx = 0
        while need > 0:
            ask = min(args.variants_per_call, need)
            tasks.append((sp, ask, STYLE_HINTS[round_idx % len(STYLE_HINTS)]))
            need -= ask
            round_idx += 1

    print(
        f"[augment] shard {args.shard_id}/{args.num_shards}: "
        f"keys={len(shard_specs)}, generation_tasks={len(tasks)}, targets={target_by_lvl}",
        flush=True,
    )
    if not tasks:
        print("[augment] All keys already meet target variant counts, exiting.")
        return

    model, tokenizer = load_qwen3_5_text_generator(args.model_path, args.device)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)

    ok_count = 0
    fail_count = 0
    with open(args.output_jsonl, "a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(tasks), args.batch_size), desc=f"shard-{args.shard_id}"):
            batch_tasks = tasks[start : start + args.batch_size]
            prompts = []
            for sp, ask, style in batch_tasks:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(sp, ask, style_hint=style)},
                ]
                try:
                    text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                prompts.append(text)

            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(args.device)
            in_len = enc.input_ids.shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=(args.temperature > 0),
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=0.92 if args.temperature > 0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)

            for (sp, _, _), raw_out in zip(batch_tasks, decoded):
                dialogues = parse_dialogues_json(raw_out)
                if dialogues:
                    rec = dict(sp, dialogues=dialogues)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ok_count += 1
                else:
                    fail_count += 1
            fout.flush()

    print(
        f"[augment] shard {args.shard_id} finished: ok_tasks={ok_count}, failed_parse={fail_count}, "
        f"saved -> {args.output_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
