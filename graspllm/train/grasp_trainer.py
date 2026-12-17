import contextlib
import inspect
import os
from collections.abc import Mapping
from typing import Optional

import torch
import torch.nn as nn
from transformers import Trainer


def unwrap_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "module"):
        return unwrap_model(model.module)
    return model


class GraspLLMTrainer(Trainer):
    def __init__(self, *args, tokenizer=None, processing_class=None, **kwargs):
        # Compatible with both transformers 4.x (tokenizer=) and 5.x (processing_class=)
        sig = inspect.signature(Trainer.__init__).parameters
        if "processing_class" in sig:
            kwargs["processing_class"] = processing_class if processing_class is not None else tokenizer
        else:
            kwargs["tokenizer"] = tokenizer if tokenizer is not None else processing_class
        super().__init__(*args, **kwargs)
        # Our forward() computes standard mean loss (not divided by global num_items_in_batch).
        # Explicitly disable transformers 5.x's automatic num_items_in_batch rescaling
        # (which otherwise multiplies loss & grad_norm by world_size * grad_accum!).
        self.model_accepts_loss_kwargs = False
        self._disable_deepspeed_no_sync()

    def _prepare_input(self, data):
        # DeepSpeed's HF integration casts floating inputs to the network dtype.
        # Keep coordinates and poses intact until voxelization and flow matching.
        if isinstance(data, Mapping) and ("point_clouds" in data or "grasp_poses" in data):
            from accelerate.utils import send_to_device

            return type(data)({
                key: send_to_device(value, self.args.device, non_blocking=True)
                if key in ("point_clouds", "grasp_poses") else self._prepare_input(value)
                for key, value in data.items()
            })
        return super()._prepare_input(data)

    def log(self, logs: dict, *args, **kwargs):
        base = unwrap_model(self.model)
        if getattr(base, "_loss_text_cnt", 0) > 0:
            logs["loss_text"] = round(float(base._loss_text_sum / base._loss_text_cnt), 4)
            base._loss_text_sum = 0.0
            base._loss_text_cnt = 0
        elif hasattr(base, "_last_loss_text"):
            logs["loss_text"] = round(float(base._last_loss_text), 4)
        if getattr(base, "_loss_fm_cnt", 0) > 0:
            logs["loss_fm"] = round(float(base._loss_fm_sum / base._loss_fm_cnt), 4)
            base._loss_fm_sum = 0.0
            base._loss_fm_cnt = 0
        elif hasattr(base, "_last_loss_fm"):
            logs["loss_fm"] = round(float(base._last_loss_fm), 4)
        return super().log(logs, *args, **kwargs)

    def create_optimizer(self):
        """Support differential LR: smaller --backbone_lr for pretrained LLM & Point-BERT,
        larger --learning_rate for randomly initialized adapter, query tokens & grasp head.
        """
        backbone_lr = getattr(self.args, "backbone_lr", None)
        if backbone_lr is None or self.optimizer is not None:
            return super().create_optimizer()

        head_keywords = (
            "point_proj", "query_tokens", "query_proj",
            "vlm_cond_proj", "pc_cond_proj",
            "hand_encoders", "hand_decoders", "time_embed", "fm_backbone",
        )
        decay_names = set(self.get_decay_parameter_names(self.model))
        groups = {
            ("head", True): [],
            ("head", False): [],
            ("backbone", True): [],
            ("backbone", False): [],
        }
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            is_head = any(k in name for k in head_keywords)
            # Exclude all 1D parameters (biases, LayerNorm, custom RMSNorm) from weight decay
            is_decay = (name in decay_names) and (param.ndim >= 2)
            groups[("head" if is_head else "backbone", is_decay)].append(param)

        opt_groups = []
        for (kind, is_decay), params in groups.items():
            if not params:
                continue
            opt_groups.append({
                "params": params,
                "lr": self.args.learning_rate if kind == "head" else float(backbone_lr),
                "weight_decay": self.args.weight_decay if is_decay else 0.0,
            })

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, self.model)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(opt_groups, **optimizer_kwargs)
        return self.optimizer

    def _disable_deepspeed_no_sync(self):
        """Avoid HF Trainer wrapping DeepSpeed steps in accelerator.no_sync()."""
        if not getattr(self.args, "deepspeed", None):
            return
        self.accelerator.no_sync = lambda model=None: contextlib.nullcontext()

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if getattr(self.args, "tune_mm_mlp_adapter", False):
            _state_dict = state_dict
            if _state_dict is None:
                model_to_save = unwrap_model(self.model)
                _state_dict = model_to_save.state_dict()

            weight_to_save = {}
            keys_to_match = ["point_proj", "embed_tokens", "embed_in", "query_tokens"]
            for k, v in _state_dict.items():
                if any(key_match in k for key_match in keys_to_match):
                    weight_to_save[k] = v

            current_folder = output_dir.split("/")[-1]
            parent_folder = os.path.dirname(output_dir)
            if current_folder.startswith("checkpoint-"):
                mm_projector_folder = os.path.join(parent_folder, "point_proj")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(weight_to_save, os.path.join(mm_projector_folder, f"{current_folder}.bin"))
            else:
                os.makedirs(output_dir, exist_ok=True)
                torch.save(weight_to_save, os.path.join(output_dir, "point_proj.bin"))

        super(GraspLLMTrainer, self)._save(output_dir, state_dict)
