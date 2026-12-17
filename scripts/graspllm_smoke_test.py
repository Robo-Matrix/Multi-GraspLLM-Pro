"""End-to-end smoke test for GraspLLM on CPU with a tiny config.

Builds a small LLM + tiny Point-BERT + grasp head, loads a few real
Multi-GraspSet samples (all 5 hands), and verifies:
  1) forward produces a scalar flow-matching loss,
  2) backward populates grads on the grasp head,
  3) generate_grasp returns correct-dim grasp poses per hand.

Run:
    python scripts/graspllm_smoke_test.py
"""

import os
import sys

import torch
import transformers

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(THIS_DIR)
sys.path.insert(0, REPO)

from graspllm import conversation as conversation_lib
from graspllm.model import GraspLLMLlamaForCausalLM, GraspLLMConfig
from graspllm.model.grasp_modules import HAND_NAMES, hand_dof
from graspllm.data import make_grasp_data_module, GraspDataset, DataCollatorForGraspDataset

DATA_ROOT = os.environ.get("GRASPLLM_DATA_ROOT", os.path.join(REPO, "data", "Multi-GraspSet-16M-pro", "mini"))
TOKENIZER_PATH = os.environ.get("GRASPLLM_TOKENIZER_PATH", "Qwen/Qwen3.5-0.8B")

DEFAULT_POINT_PATCH_TOKEN = "<point_patch>"
DEFAULT_POINT_START_TOKEN = "<point_start>"
DEFAULT_POINT_END_TOKEN = "<point_end>"


def build_tiny_model_and_tokenizer():
    config = GraspLLMConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=32000,
        max_position_embeddings=2048,
    )
    # point modality config
    config.point_backbone = "PointBERT"
    config.point_backbone_config_name = "PointTransformer_smoke"
    config.mm_use_point_start_end = False
    config.use_color = False
    config.DEFAULT_POINT_PATCH_TOKEN = DEFAULT_POINT_PATCH_TOKEN
    config.DEFAULT_POINT_START_TOKEN = DEFAULT_POINT_START_TOKEN
    config.DEFAULT_POINT_END_TOKEN = DEFAULT_POINT_END_TOKEN
    config.point_backbone_ckpt = None
    # grasp head (tiny)
    config.grasp_hidden = 64
    config.grasp_num_layers = 2
    config.grasp_num_heads = 4
    config.grasp_num_query = 16
    config.grasp_num_tokens = 10
    config.point_proj_type = "linear_ln"
    config.grasp_hands = HAND_NAMES

    model = GraspLLMLlamaForCausalLM._from_config(config)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        TOKENIZER_PATH, use_fast=False, model_max_length=2048, padding_side="right")
    tokenizer.pad_token = tokenizer.unk_token
    conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1_1"]

    model.initialize_tokenizer_point_backbone_config(
        tokenizer=tokenizer, device="cpu", fix_llm=False)
    model.initialize_hand_tokens(tokenizer)
    return model, tokenizer


def main():
    torch.manual_seed(0)
    print("== building tiny GraspLLM ==")
    model, tokenizer = build_tiny_model_and_tokenizer()
    model.train()
    pbc = model.get_model().point_backbone_config
    print("point_token_len:", pbc["point_token_len"])

    print("== building dataset (few samples, all hands) ==")
    ds = GraspDataset(
        data_root=DATA_ROOT,
        tokenizer=tokenizer,
        point_backbone_config=pbc,
        hands=HAND_NAMES,
        max_samples=10,
        compute_stats=True,
        max_stat_samples=20,
        split="train",
    )
    ds.apply_stats_to_model(model)
    collator = DataCollatorForGraspDataset(tokenizer=tokenizer)

    # take 5 samples spanning hands if possible
    batch = collator([ds[i] for i in range(min(5, len(ds)))])
    print("batch input_ids:", batch["input_ids"].shape,
          "point_clouds:", batch["point_clouds"].shape,
          "hand_ids:", batch["hand_ids"])

    print("== forward ==")
    out = model(**batch)
    loss = out.loss
    print("loss:", float(loss))
    assert torch.isfinite(loss), "loss is not finite"

    print("== backward ==")
    loss.backward()
    g = model.hand_decoders[HAND_NAMES[batch["hand_ids"][0]]].proj.weight.grad
    print("decoder grad norm:", None if g is None else float(g.norm()))
    fmg = model.fm_backbone.blocks[0].q_proj.weight.grad
    print("fm_backbone grad norm:", None if fmg is None else float(fmg.norm()))
    qg = model.query_proj.weight.grad
    print("query_proj grad norm:", None if qg is None else float(qg.norm()))
    assert g is not None and fmg is not None and qg is not None, "grasp head got no grad"

    print("== generate (sampling) ==")
    model.eval()
    thetas = model.generate_grasp(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        point_clouds=batch["point_clouds"],
        hand_ids=batch["hand_ids"],
        num_steps=5,
        denormalize=True,
    )
    for i, th in enumerate(thetas):
        name = HAND_NAMES[batch["hand_ids"][i]]
        ok = th.shape[0] == hand_dof(name)
        print(f"  sample {i} hand={name} dof={th.shape[0]} expect={hand_dof(name)} {'OK' if ok else 'MISMATCH'}")
        assert ok

    # ----------------------------------------------------------------------
    # caption / dialogue (text LM) training path
    # ----------------------------------------------------------------------
    print("== caption text-loss path ==")
    model.train()
    patch_id = pbc["point_patch_token"]
    text_ids = batch["input_ids"]
    labels = text_ids.clone()
    labels[text_ids == patch_id] = -100          # don't supervise point tokens
    labels[text_ids == tokenizer.pad_token_id] = -100
    text_out = model(
        input_ids=text_ids,
        attention_mask=batch["attention_mask"],
        point_clouds=batch["point_clouds"],
        labels=labels,                            # -> text branch only
    )
    print("text loss:", float(text_out.loss))
    assert torch.isfinite(text_out.loss)
    text_out.loss.backward()
    lm_g = model.lm_head.weight.grad
    print("lm_head grad norm:", None if lm_g is None else float(lm_g.norm()))
    assert lm_g is not None, "text path produced no grad on lm_head"

    print("== joint (text + grasp) path ==")
    model.zero_grad()
    joint = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        point_clouds=batch["point_clouds"],
        hand_ids=batch["hand_ids"],
        grasp_poses=batch["grasp_poses"],
        labels=labels,
    )
    print("joint loss:", float(joint.loss))
    assert torch.isfinite(joint.loss)

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
