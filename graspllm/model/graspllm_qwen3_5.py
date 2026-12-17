"""Multi-GraspLLM with Qwen3.5 backbone (e.g. Qwen/Qwen3.5-4B).

Supports loading directly from:
  1) A HuggingFace Qwen3.5 VLM checkpoint (``model_type == "qwen3_5"``),
     automatically extracting ``text_config`` and remapping
     ``model.language_model.*`` weights into ``model.*`` (ignoring
     ``model.visual.*`` and ``mtp.*``);
  2) A saved ``graspllm_qwen3_5`` checkpoint produced by this codebase.

Note on padding: Qwen3.5 uses hybrid GatedDeltaNet linear attention + full
attention (3:1). Use **left-padding** (handled automatically in
``train_grasp.py`` / ``DataCollatorForGraspDataset``) so that appended tail
query tokens ``[PAD...; Point; Hand; Text; Q_1..Q_K]`` follow the real
sequence with zero padding gap.
"""

import json
import logging
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from .grasp_pc_llm import build_point_backbone_and_proj
from .graspllm import GraspHeadMixin, GraspLLMConfig, GraspLLMLlamaForCausalLM

logger = logging.getLogger(__name__)

try:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5TextModel,
    )
    HAS_QWEN3_5 = True
except ImportError:
    HAS_QWEN3_5 = False


if HAS_QWEN3_5:

    class GraspLLMQwen3_5Config(Qwen3_5TextConfig):
        model_type = "graspllm_qwen3_5"

    class GraspLLMQwen3_5Model(Qwen3_5TextModel):
        config_class = GraspLLMQwen3_5Config

        def __init__(self, config: GraspLLMQwen3_5Config):
            super().__init__(config)
            self.point_backbone_type = getattr(config, "point_backbone", "PointBERT")
            self.point_backbone, self.point_proj, self.point_backbone_config = (
                build_point_backbone_and_proj(config, config.hidden_size)
            )
            self.fix_pointnet = False
            self.fix_llm = False

        def load_point_backbone_checkpoint(self, checkpoint_path=None):
            path = self.config.point_backbone_ckpt if checkpoint_path is None else checkpoint_path
            self.point_backbone.load_checkpoint(path)

        def embed_multimodal(
            self, input_ids: torch.LongTensor, point_clouds, return_point_features: bool = False
        ):
            inputs_embeds = self.embed_tokens(input_ids)
            cfg = self.point_backbone_config

            if point_clouds is None:
                return (inputs_embeds, None) if return_point_features else inputs_embeds

            if getattr(self.config, "blind_no_3d", False):
                n_tok = int(cfg.get("point_token_len", 256))
                point_features = torch.zeros(
                    (input_ids.size(0), n_tok, inputs_embeds.size(-1)),
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                )
                raw_point_features = None
            else:
                pb_dtype = next(self.point_backbone.parameters()).dtype
                in_dtype = torch.float32 if getattr(self.point_backbone, "expects_fp32_input", False) else pb_dtype
                with torch.no_grad() if self.fix_pointnet else torch.enable_grad():
                    if self.fix_pointnet:
                        self.point_backbone.eval()
                    if isinstance(point_clouds, list):
                        raw_point_features = [self.point_backbone(pc.to(dtype=in_dtype).unsqueeze(0))[0] for pc in point_clouds]
                    else:
                        raw_point_features = self.point_backbone(point_clouds.to(dtype=in_dtype))

                proj_dtype = next(self.point_proj.parameters()).dtype
                if isinstance(point_clouds, list):
                    point_features = [self.point_proj(pf.to(dtype=proj_dtype)) for pf in raw_point_features]
                else:
                    point_features = self.point_proj(raw_point_features.to(dtype=proj_dtype))

            if isinstance(point_features, torch.Tensor) and not cfg.get("mm_use_point_start_end", False):
                # Match the original first-patch contiguous replacement, including left padding.
                patch = input_ids.eq(cfg["point_patch_token"])
                start = patch.int().argmax(dim=1, keepdim=True)
                positions = start + torch.arange(point_features.size(1), device=input_ids.device)
                # Rows without a point placeholder must pass through unmodified.
                has_patch = patch.any(dim=1)[:, None, None]
                if point_features.size(1) <= input_ids.size(1):
                    merged = inputs_embeds.scatter(
                        1, positions.unsqueeze(-1).expand_as(point_features),
                        point_features.to(inputs_embeds),
                    )
                    stacked = torch.where(has_patch, merged, inputs_embeds)
                    return (stacked, raw_point_features) if return_point_features else stacked

            new_embeds = []
            for i, (cur_ids, cur_embeds) in enumerate(zip(input_ids, inputs_embeds)):
                if (cur_ids == cfg["point_patch_token"]).sum() == 0:
                    new_embeds.append(cur_embeds)
                    continue
                cur_pf = point_features[i].to(cur_embeds.device, cur_embeds.dtype)
                num_patches = cur_pf.shape[0]
                if cfg.get("mm_use_point_start_end", False):
                    start_positions = torch.where(cur_ids == cfg["point_start_token"])[0]
                    cur_new = cur_embeds
                    for sp in start_positions:
                        cur_new = torch.cat(
                            (cur_new[: sp + 1], cur_pf, cur_new[sp + 1 + num_patches:]), dim=0
                        )
                    new_embeds.append(cur_new)
                else:
                    masked = torch.where(cur_ids == cfg["point_patch_token"])[0]
                    start = masked[0]
                    cur_new = torch.cat(
                        (cur_embeds[:start], cur_pf, cur_embeds[start + num_patches:]), dim=0
                    )
                    new_embeds.append(cur_new)
            stacked = torch.stack(new_embeds, dim=0)
            return (stacked, raw_point_features) if return_point_features else stacked

    class GraspLLMQwen3_5ForCausalLM(GraspHeadMixin, Qwen3_5ForCausalLM):
        config_class = GraspLLMQwen3_5Config
        _keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model\.visual.*"]

        def __init__(self, config: GraspLLMQwen3_5Config):
            # Disable cuDNN SDPA backend: its backward kernel produces NaN gradients on
            # fully-masked left-padded causal rows (e.g. Qwen3.5 head_dim=256).
            if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
            # Bypass Qwen3_5ForCausalLM.__init__ to avoid double-building Qwen3_5TextModel
            super(Qwen3_5ForCausalLM, self).__init__(config)
            self.model = GraspLLMQwen3_5Model(config)
            self.vocab_size = config.vocab_size
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self._init_grasp_head(config, config.hidden_size)
            self.post_init()
            self._reset_grasp_head_init()

        def get_model(self):
            return self.model

        def _backbone_embed_multimodal(self, input_ids, point_clouds, return_point_features: bool = False):
            return self.model.embed_multimodal(
                input_ids, point_clouds, return_point_features=return_point_features
            )

        def _backbone_forward_embeds(self, inputs_embeds, attention_mask):
            outputs = Qwen3_5TextModel.forward(
                self.model,
                input_ids=None,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                use_cache=False,
            )
            return outputs.last_hidden_state

        def _text_lm_forward(self, input_ids, attention_mask, point_clouds, labels):
            inputs_embeds = self.model.embed_multimodal(input_ids, point_clouds)
            outputs = Qwen3_5TextModel.forward(
                self.model,
                input_ids=None,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                use_cache=False,
            )
            hidden_states = outputs.last_hidden_state
            logits = self.lm_head(hidden_states)
            loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = nn.CrossEntropyLoss()(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1).to(shift_logits.device),
                )
            return CausalLMOutputWithPast(loss=loss, logits=logits)

        def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            point_clouds=None,
            hand_ids: Optional[List[Optional[int]]] = None,
            grasp_poses=None,
            labels: Optional[torch.LongTensor] = None,
            grasp_input_ids: Optional[torch.LongTensor] = None,
            grasp_attention_mask: Optional[torch.Tensor] = None,
            return_dict: Optional[bool] = None,
            **kwargs,
        ):
            return self._unified_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                point_clouds=point_clouds,
                hand_ids=hand_ids,
                grasp_poses=grasp_poses,
                labels=labels,
                grasp_input_ids=grasp_input_ids,
                grasp_attention_mask=grasp_attention_mask,
            )

        def initialize_tokenizer_point_backbone_config_wo_embedding(self, tokenizer):
            config = self.config
            pbc = self.get_model().point_backbone_config
            mm_use_point_start_end = pbc["mm_use_point_start_end"] = getattr(
                config, "mm_use_point_start_end", False
            )
            default_point_patch_token = getattr(config, "DEFAULT_POINT_PATCH_TOKEN", "<point_patch>")
            tokenizer.add_tokens([default_point_patch_token], special_tokens=True)
            pbc["default_point_patch_token"] = default_point_patch_token
            pbc["point_patch_token"] = tokenizer.convert_tokens_to_ids([default_point_patch_token])[0]

            if mm_use_point_start_end:
                st = getattr(config, "DEFAULT_POINT_START_TOKEN", "<point_start>")
                et = getattr(config, "DEFAULT_POINT_END_TOKEN", "<point_end>")
                tokenizer.add_tokens([st, et], special_tokens=True)
                pbc["default_point_start_token"] = st
                pbc["default_point_end_token"] = et
                pbc["point_start_token"] = tokenizer.convert_tokens_to_ids([st])[0]
                pbc["point_end_token"] = tokenizer.convert_tokens_to_ids([et])[0]

        def initialize_tokenizer_point_backbone_config(self, tokenizer, device=None, fix_llm=True):
            config = self.config
            pbc = self.get_model().point_backbone_config
            mm_use_point_start_end = pbc["mm_use_point_start_end"] = getattr(
                config, "mm_use_point_start_end", False
            )
            default_point_patch_token = getattr(config, "DEFAULT_POINT_PATCH_TOKEN", "<point_patch>")
            pbc["default_point_patch_token"] = default_point_patch_token
            num_added = tokenizer.add_tokens([default_point_patch_token], special_tokens=True)
            if num_added > 0:
                self.resize_token_embeddings(len(tokenizer))
            pbc["point_patch_token"] = tokenizer.convert_tokens_to_ids([default_point_patch_token])[0]

            if mm_use_point_start_end:
                st = getattr(config, "DEFAULT_POINT_START_TOKEN", "<point_start>")
                et = getattr(config, "DEFAULT_POINT_END_TOKEN", "<point_end>")
                pbc["default_point_start_token"] = st
                pbc["default_point_end_token"] = et
                num_new = tokenizer.add_tokens([st, et], special_tokens=True)
                if num_new > 0:
                    self.resize_token_embeddings(len(tokenizer))
                    inp = self.get_input_embeddings().weight.data
                    inp[-num_new:] = inp[:-num_new].mean(dim=0, keepdim=True)
                    out_emb = self.get_output_embeddings()
                    if out_emb is not None and out_emb.weight.data.data_ptr() != inp.data_ptr():
                        out_emb.weight.data[-num_new:] = out_emb.weight.data[:-num_new].mean(dim=0, keepdim=True)
                pbc["point_start_token"] = tokenizer.convert_tokens_to_ids([st])[0]
                pbc["point_end_token"] = tokenizer.convert_tokens_to_ids([et])[0]

    AutoConfig.register("graspllm_qwen3_5", GraspLLMQwen3_5Config)
    AutoModelForCausalLM.register(GraspLLMQwen3_5Config, GraspLLMQwen3_5ForCausalLM)


def _load_qwen3_5_vlm_weights_into_model(model: nn.Module, model_dir: str):
    """Load safetensors weights from a HuggingFace Qwen3.5 VLM checkpoint.

    Remaps ``model.language_model.*`` -> ``model.*`` and drops visual/MTP keys.
    """
    from safetensors.torch import load_file

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r") as f:
            weight_map = json.load(f)["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        single = os.path.join(model_dir, "model.safetensors")
        if not os.path.exists(single):
            raise FileNotFoundError(f"No safetensors weights found in {model_dir}")
        shard_files = ["model.safetensors"]

    remapped = {}
    for sf in shard_files:
        sd = load_file(os.path.join(model_dir, sf), device="cpu")
        for k, v in sd.items():
            if k.startswith("model.visual.") or k.startswith("mtp."):
                continue
            if k.startswith("model.language_model."):
                nk = "model." + k[len("model.language_model."):]
                remapped[nk] = v
            else:
                remapped[k] = v

    res = model.load_state_dict(remapped, strict=False)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    logger.info(
        f"Loaded Qwen3.5 language_model weights from {model_dir}: "
        f"{len(remapped)} tensors loaded, {len(res.missing_keys)} new/missing keys "
        f"(grasp head + point backbone), {len(res.unexpected_keys)} unexpected keys."
    )
    return res


def detect_backbone_type(model_name_or_path: str) -> str:
    """Return 'qwen3_5' or 'llama' based on config.json."""
    cfg_path = os.path.join(model_name_or_path, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            raw = json.load(f)
        mt = raw.get("model_type", "").lower()
        if "qwen3_5" in mt:
            return "qwen3_5"
        return "llama"
    cfg = AutoConfig.from_pretrained(model_name_or_path)
    mt = getattr(cfg, "model_type", "").lower()
    return "qwen3_5" if "qwen3_5" in mt else "llama"


def load_graspllm_model(
    model_name_or_path: str,
    config_overrides: Optional[Dict] = None,
    cache_dir: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
    model_debug: bool = False,
):
    """Unified loader for both LLaMA/Vicuna/PointLLM and Qwen3.5-4B backbones."""
    config_overrides = dict(config_overrides or {})
    backbone_type = detect_backbone_type(model_name_or_path)

    cfg_path = os.path.join(model_name_or_path, "config.json")
    raw_cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            raw_cfg = json.load(f)

    attn_impl = os.environ.get("ATTN_IMPLEMENTATION", "").strip() or None

    if backbone_type == "qwen3_5":
        if not HAS_QWEN3_5:
            raise ImportError(
                "Qwen3.5 support requires transformers with qwen3_5 (e.g. transformers>=5.x)."
            )
        raw_mt = raw_cfg.get("model_type", "")
        if raw_mt == "graspllm_qwen3_5":
            config = GraspLLMQwen3_5Config.from_pretrained(model_name_or_path, cache_dir=cache_dir)
            for k, v in config_overrides.items():
                setattr(config, k, v)
            if attn_impl:
                config._attn_implementation = attn_impl
            if model_debug:
                return GraspLLMQwen3_5ForCausalLM(config)
            load_kw = {"config": config, "cache_dir": cache_dir, "dtype": torch_dtype}
            if attn_impl:
                load_kw["attn_implementation"] = attn_impl
            return GraspLLMQwen3_5ForCausalLM.from_pretrained(model_name_or_path, **load_kw)
        else:
            # Raw HuggingFace Qwen/Qwen3.5-4B (model_type == "qwen3_5" or "qwen3_5_text")
            text_cfg = dict(raw_cfg.get("text_config", raw_cfg))
            # Inherit tie_word_embeddings from top-level if present
            if "tie_word_embeddings" in raw_cfg and "tie_word_embeddings" not in text_cfg:
                text_cfg["tie_word_embeddings"] = raw_cfg["tie_word_embeddings"]
            text_cfg["model_type"] = "graspllm_qwen3_5"
            text_cfg.update(config_overrides)
            config = GraspLLMQwen3_5Config(**text_cfg)
            if attn_impl:
                config._attn_implementation = attn_impl
            model = GraspLLMQwen3_5ForCausalLM(config)
            if not model_debug:
                _load_qwen3_5_vlm_weights_into_model(model, model_name_or_path)
            if torch_dtype is not None:
                model = model.to(dtype=torch_dtype)
            return model

    # LLaMA / Vicuna / PointLLM / saved GraspLLM
    raw_mt = raw_cfg.get("model_type", "")
    if raw_mt in ("pointllm", "pointcloud_llm", "llama", ""):
        base_dict = dict(raw_cfg) if raw_cfg else AutoConfig.from_pretrained(model_name_or_path, cache_dir=cache_dir).to_dict()
        base_dict["model_type"] = "graspllm"
        base_dict.update(config_overrides)
        config = GraspLLMConfig(**base_dict)
    else:
        config = GraspLLMConfig.from_pretrained(model_name_or_path, cache_dir=cache_dir)
        for k, v in config_overrides.items():
            setattr(config, k, v)

    if model_debug:
        return GraspLLMLlamaForCausalLM(config)

    kwargs = {"config": config, "cache_dir": cache_dir}
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    return GraspLLMLlamaForCausalLM.from_pretrained(model_name_or_path, **kwargs)
