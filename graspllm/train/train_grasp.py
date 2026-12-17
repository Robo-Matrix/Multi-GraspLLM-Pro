"""Training entry for Multi-GraspLLM (CoRL 2026 aligned).

Supports:
  - Both LLaMA / Vicuna / PointLLM and Qwen3.5-4B backbones (auto-detected)
  - Paper three-stage curriculum (``--train_stage {1, 2, 3}``, Appendix G):
      * Stage 1: Multimodal semantic alignment (adapter + query + new tokens, L_text)
      * Stage 2: Joint grasp learning (low+mid instructions + optional caption co-training,
                 lambda_text * L_text + lambda_grasp * L_FM, partial/full LLM unfreezing)
      * Stage 3: Fine-grained contact-level fine-tuning (high instructions only)
  - Cross-Embodiment LoRA Transfer (``--use_lora True``, Sec. 5.4 & Appendix H):
      freezes Point-BERT, adapter, and base LLM weights; trains LoRA attention
      adapters + new hand encoder/decoder (E_new, D_new) + hand token embedding.
  - Proper special-token embedding gradient hook when ``--fix_llm True`` so
    hand-specific tokens (``<allegro_hand>``, etc.) always remain learnable.
"""

import os
import pathlib
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import transformers

from graspllm import conversation as conversation_lib
from graspllm.data.grasp_dataset import make_grasp_data_module
from graspllm.model import detect_backbone_type, load_graspllm_model
from graspllm.model.grasp_modules import HAND_NAMES, HAND_SPECS
from graspllm.train.grasp_trainer import GraspLLMTrainer
from graspllm.utils import build_logger


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="")
    version: Optional[str] = field(default="v1")
    # Paper Sec. 4.2 & 4.3 defaults: K=16 query tokens, S=10 grasp latent tokens
    grasp_hidden: int = field(default=512)
    grasp_num_layers: int = field(default=6)
    grasp_num_heads: int = field(default=8)
    grasp_num_query: int = field(default=16)
    grasp_num_tokens: int = field(default=10)
    # Flow-matching denoiser architecture options:
    #   grasp_block_type: "dit" (GR00T/StarVLA interleaved AdaLN DiT, RECOMMENDED),
    #                     "adaln" (Peebles & Xie adaLN-Zero), or "llama" (paper Eq. 8-9)
    #   grasp_cond_mode:  "query" (paper K=16 queries only),
    #                     "query_pc" (queries + raw Point-BERT 3D patch cross-attn),
    #                     "full_vlm" (StarVLA/GR00T-N1.5 cross-attn to all VLM [point;<hand>;text] tokens),
    #                     "full_vlm_pc" (full VLM text+point tokens + raw Point-BERT 3D patches)
    #   grasp_hand_io_type: "linear" (paper single Linear) or "mlp" (2-layer MLP+SiLU)
    #   grasp_timestep_sampling: "uniform" (paper U[0,1]), "logit_normal" (SD3/Flux), or "beta" (GR00T/pi0)
    #   grasp_wrist_loss_weight: weight multiplier for wrist [trans(3)+rot6d(6)] vs finger joints
    grasp_block_type: str = field(default="llama")
    grasp_cond_mode: str = field(default="query")
    grasp_hand_io_type: str = field(default="linear")
    grasp_timestep_sampling: str = field(default="uniform")
    grasp_wrist_loss_weight: float = field(default=1.0)
    grasp_repeated_diffusion_steps: int = field(default=1)
    # Modality adapter type: "linear_ln" (paper App. B Eq. 6), "mlp" (PointLLM), or "auto"
    point_proj_type: str = field(default="linear_ln")
    # Joint loss weights (Sec. 4.4 / App. G)
    lambda_text: float = field(default=1.0)
    lambda_grasp: float = field(default=1.0)
    # Blind / No-3D ablation: zero all 3D point tokens & freeze 3D encoder/proj (saved in config.json for eval!)
    blind_no_3d: bool = field(default=False)


@dataclass
class DataArguments:
    data_root: str = field(default_factory=lambda: os.environ.get("GRASPLLM_DATA_ROOT", "./data/Multi-GraspSet-16M-pro/mini"))
    hands: List[str] = field(default_factory=lambda: list(HAND_NAMES))
    pointnum: int = field(default=8192)
    use_color: bool = field(default=False)
    normalize_pc: bool = field(default=True)
    # Point-cloud scaling: "fixed" (center & /pc_fixed_scale, preserves metric scale!),
    # "unit" (per-object unit sphere), or "none" (raw meters)
    pc_scale_mode: str = field(default="fixed")
    pc_fixed_scale: float = field(default=0.20)
    # Also inject physical metric object size/radius text tag into prompt
    include_object_size: bool = field(default=True)
    use_contact: bool = field(default=False)
    # Three-granularity instructions: low / mid / high / stage2_mix / all / auto
    instruction_level: str = field(default="auto")
    # Supervise autoregressive verbal grasp descriptions alongside L_FM
    include_text_labels: bool = field(default=False)
    # Optional Qwen3.5-4B augmented dialogue JSONL (from augment_grasp_prompts.py)
    augmented_prompts_path: Optional[str] = field(default=None)
    # Optional external PointLLM / Gemini caption dataset for Stage I / Stage II co-training
    caption_data_path: Optional[str] = field(default=None)
    caption_anno_path: Optional[str] = field(default=None)
    caption_mix_ratio: float = field(default=0.2)
    caption_target_epochs: Optional[float] = field(default=None)
    max_caption_samples: Optional[int] = field(default=None)
    max_samples: Optional[int] = field(default=None)
    max_stat_samples: int = field(default=2000)
    split_ratio: float = field(default=0.95)
    split_by_object: bool = field(default=False)
    hand_balance_alpha: float = field(default=0.0)
    # Use deterministic 3-variant pre-bound prompts & optional 256-bin AR pose text supervision
    use_bound_prompt: bool = field(default=True)
    use_ar_pose_bins: bool = field(default=False)
    pc_cache_max: int = field(default=12000)
    is_multimodal: bool = True


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=2048)
    model_debug: bool = field(default=False)
    # Compatibility alias for transformers 5.x (where warmup_ratio was merged into warmup_steps)
    warmup_ratio: Optional[float] = field(default=None)
    # Optional differential LR for pretrained LLM + Point-BERT (while --learning_rate
    # applies to randomly initialized adapter, query tokens, and flow-matching head)
    backbone_lr: Optional[float] = field(default=None)
    # Freezing controls
    fix_llm: bool = field(default=True)
    fix_pointnet: bool = field(default=True)
    tune_mm_mlp_adapter: bool = field(default=True)
    # Partial LLM unfreezing for Stage II/III (0 = obey fix_llm; >0 = unfreeze top N layers)
    unfreeze_llm_layers: int = field(default=0)
    remove_unused_columns: bool = field(default=False)
    # Point encoder checkpoint & config ("PointBERT" or "Utonia")
    point_backbone_ckpt: Optional[str] = field(default=None)
    point_backbone: str = field(default="PointBERT")
    point_backbone_config_name: str = field(default="PointTransformer_8192point_2layer")
    # Utonia (PTv3 + 3D RoPE) point encoder options
    utonia_variant: str = field(default="utonia")
    utonia_num_tokens: int = field(default=256)
    utonia_grid_size: float = field(default=0.01)
    utonia_coord_scale: float = field(default=1.0)
    utonia_upcast_levels: int = field(default=2)
    utonia_pool_k: int = field(default=16)
    utonia_apply_z_positive: bool = field(default=True)
    utonia_estimate_normals: bool = field(default=False)
    utonia_add_metric_pe: bool = field(default=False)
    utonia_add_normal_pe: bool = field(default=False)
    mm_use_point_start_end: bool = field(default=False)
    # Paper three-stage curriculum: 1 (alignment), 2 (joint grasp), 3 (contact-level FT)
    train_stage: int = field(default=2)
    # Cross-Embodiment LoRA Transfer (Sec. 5.4 & Appendix H)
    use_lora: bool = field(default=False)
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(default="auto")
    unseen_hand: Optional[str] = field(default=None)
    lora_train_fm_backbone: bool = field(default=False)


DEFAULT_POINT_PATCH_TOKEN = "<point_patch>"
DEFAULT_POINT_START_TOKEN = "<point_start>"
DEFAULT_POINT_END_TOKEN = "<point_end>"


def safe_save_model_for_hf_trainer(trainer, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    if trainer.args.should_save:
        # Handle PEFT/LoRA models cleanly (save adapter + custom grasp modules)
        model = trainer.model
        if hasattr(model, "module"):
            model = model.module
        if hasattr(model, "peft_config"):
            model.save_pretrained(output_dir)
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            grasp_sd = {
                k: v.cpu() for k, v in base.state_dict().items()
                if any(p in k for p in (
                    "hand_encoders", "hand_decoders", "query_tokens", "query_proj",
                    "vlm_cond_proj", "pc_cond_proj",
                    "time_embed", "fm_backbone", "normalizer", "point_proj", "embed_tokens",
                ))
            }
            torch.save(grasp_sd, os.path.join(output_dir, "grasp_head_and_tokens.bin"))
            base.config.save_pretrained(output_dir)
            return
        if getattr(trainer, "is_deepspeed_enabled", False):
            trainer.save_model(output_dir)
            return
        state_dict = model.state_dict()
        # Save compact bf16 weights when training with AMP bf16 (keeps disk size half while training ran in fp32 master!)
        save_dtype = torch.bfloat16 if getattr(trainer.args, "bf16", False) else None
        cpu_state_dict = {
            k: (v.detach().to(device="cpu", dtype=save_dtype) if (save_dtype is not None and v.is_floating_point() and "normalizer" not in k) else v.detach().cpu())
            for k, v in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)


def _build_config_overrides(training_args, model_args, data_args):
    return dict(
        point_backbone=training_args.point_backbone,
        point_backbone_config_name=training_args.point_backbone_config_name,
        utonia_variant=training_args.utonia_variant,
        utonia_num_tokens=training_args.utonia_num_tokens,
        utonia_grid_size=training_args.utonia_grid_size,
        utonia_coord_scale=training_args.utonia_coord_scale,
        utonia_upcast_levels=training_args.utonia_upcast_levels,
        utonia_pool_k=training_args.utonia_pool_k,
        utonia_apply_z_positive=training_args.utonia_apply_z_positive,
        utonia_estimate_normals=training_args.utonia_estimate_normals,
        utonia_add_metric_pe=training_args.utonia_add_metric_pe,
        utonia_add_normal_pe=training_args.utonia_add_normal_pe,
        mm_use_point_start_end=training_args.mm_use_point_start_end,
        point_proj_type=model_args.point_proj_type,
        use_color=data_args.use_color,
        normalize_pc=data_args.normalize_pc,
        pc_scale_mode="none" if not data_args.normalize_pc else data_args.pc_scale_mode,
        pc_fixed_scale=data_args.pc_fixed_scale,
        include_object_size=data_args.include_object_size,
        DEFAULT_POINT_PATCH_TOKEN=DEFAULT_POINT_PATCH_TOKEN,
        DEFAULT_POINT_START_TOKEN=DEFAULT_POINT_START_TOKEN,
        DEFAULT_POINT_END_TOKEN=DEFAULT_POINT_END_TOKEN,
        point_backbone_ckpt=training_args.point_backbone_ckpt,
        grasp_hidden=model_args.grasp_hidden,
        grasp_num_layers=model_args.grasp_num_layers,
        grasp_num_heads=model_args.grasp_num_heads,
        grasp_num_query=model_args.grasp_num_query,
        grasp_num_tokens=model_args.grasp_num_tokens,
        grasp_block_type=model_args.grasp_block_type,
        grasp_cond_mode=model_args.grasp_cond_mode,
        grasp_hand_io_type=model_args.grasp_hand_io_type,
        grasp_timestep_sampling=model_args.grasp_timestep_sampling,
        grasp_wrist_loss_weight=model_args.grasp_wrist_loss_weight,
        grasp_repeated_diffusion_steps=model_args.grasp_repeated_diffusion_steps,
        grasp_hands=list(HAND_NAMES),
        lambda_text=model_args.lambda_text,
        lambda_grasp=model_args.lambda_grasp,
        blind_no_3d=model_args.blind_no_3d,
    )


def _resolve_lora_targets(backbone_type: str, spec: str) -> List[str]:
    if spec != "auto":
        return [s.strip() for s in spec.split(",") if s.strip()]
    if backbone_type == "qwen3_5":
        # Full-attention layers (q/k/v/o_proj) + GatedDeltaNet linear-attn layers
        return ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def _configure_freezing_and_lora(model, training_args, backbone_type: str,
                                 trainable_token_ids: List[int], logger):
    """Apply paper freezing rules for Stages I-III or LoRA transfer (App. G & H)."""
    inner = model.get_model()
    inner.fix_pointnet = training_args.fix_pointnet

    # ---- Cross-Embodiment LoRA Transfer (Appendix H) ----
    if training_args.use_lora:
        import peft.import_utils as _peft_iu
        import peft.tuners.lora.torchao as _peft_torchao
        # Guard against incompatible system torchao (<0.16) when using standard bf16 LoRA
        try:
            _peft_iu.is_torchao_available()
        except ImportError:
            _peft_iu.is_torchao_available = lambda: False
            _peft_torchao.is_torchao_available = lambda: False
        from peft import LoraConfig, get_peft_model

        model.requires_grad_(False)
        inner.fix_llm = False
        inner.fix_pointnet = True

        target_modules = _resolve_lora_targets(backbone_type, training_args.lora_target_modules)
        lora_cfg = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            lora_dropout=training_args.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        base = model.get_base_model()

        # Train new hand encoder/decoder (E_new, D_new) + its hand token embedding
        if training_args.unseen_hand:
            base.ensure_hand_modules(training_args.unseen_hand)
            base.hand_encoders[training_args.unseen_hand].requires_grad_(True)
            base.hand_decoders[training_args.unseen_hand].requires_grad_(True)
            tid = base.config.hand_token_ids.get(training_args.unseen_hand)
            if tid is not None:
                base.register_partial_embedding_grad_hook([tid])
        else:
            base.hand_encoders.requires_grad_(True)
            base.hand_decoders.requires_grad_(True)
            base.register_partial_embedding_grad_hook(trainable_token_ids)

        if training_args.lora_train_fm_backbone:
            base.fm_backbone.requires_grad_(True)
            base.time_embed.requires_grad_(True)
            base.query_tokens.requires_grad_(True)
            base.query_proj.requires_grad_(True)
            if getattr(base, "vlm_cond_proj", None) is not None:
                base.vlm_cond_proj.requires_grad_(True)
            if getattr(base, "pc_cond_proj", None) is not None:
                base.pc_cond_proj.requires_grad_(True)

        logger.info(
            f"[LoRA Transfer] targets={target_modules}, r={training_args.lora_r}, "
            f"unseen_hand={training_args.unseen_hand}"
        )
        model.print_trainable_parameters()
        return model

    # ---- Stage I: Multimodal semantic alignment (Appendix G) ----
    if training_args.train_stage == 1:
        model.requires_grad_(False)
        inner.fix_llm = True
        inner.fix_pointnet = True
        inner.point_proj.requires_grad_(True)
        model.query_tokens.requires_grad_(True)
        model.query_proj.requires_grad_(True)
        model.register_partial_embedding_grad_hook(trainable_token_ids)
        logger.info("[Stage I] Frozen Point-BERT & LLM; training point_proj, query_tokens, new special tokens.")
        return model

    # ---- Stage II / Stage III ----
    if training_args.unfreeze_llm_layers > 0:
        # Partial LLM unfreezing (matches Appendix G Stage II: "Part of the LLM backbone")
        model.requires_grad_(False)
        inner.fix_llm = False
        n_unfreeze = training_args.unfreeze_llm_layers
        for layer in inner.layers[-n_unfreeze:]:
            layer.requires_grad_(True)
        inner.norm.requires_grad_(True)
        if training_args.tune_mm_mlp_adapter:
            inner.point_proj.requires_grad_(True)
        model.query_tokens.requires_grad_(True)
        model.query_proj.requires_grad_(True)
        if getattr(model, "vlm_cond_proj", None) is not None:
            model.vlm_cond_proj.requires_grad_(True)
        if getattr(model, "pc_cond_proj", None) is not None:
            model.pc_cond_proj.requires_grad_(True)
        model.hand_encoders.requires_grad_(True)
        model.hand_decoders.requires_grad_(True)
        model.time_embed.requires_grad_(True)
        model.fm_backbone.requires_grad_(True)
        model.lm_head.requires_grad_(True)
        model.register_partial_embedding_grad_hook(trainable_token_ids)
        if not training_args.fix_pointnet:
            inner.point_backbone.requires_grad_(True)
        logger.info(
            f"[Stage {training_args.train_stage}] Unfroze top {n_unfreeze}/{len(inner.layers)} LLM layers "
            f"+ adapter + grasp head + new special tokens."
        )
    elif training_args.fix_llm:
        model.requires_grad_(False)
        inner.fix_llm = True
        if training_args.tune_mm_mlp_adapter:
            inner.point_proj.requires_grad_(True)
        model.query_tokens.requires_grad_(True)
        model.query_proj.requires_grad_(True)
        if getattr(model, "vlm_cond_proj", None) is not None:
            model.vlm_cond_proj.requires_grad_(True)
        if getattr(model, "pc_cond_proj", None) is not None:
            model.pc_cond_proj.requires_grad_(True)
        model.hand_encoders.requires_grad_(True)
        model.hand_decoders.requires_grad_(True)
        model.time_embed.requires_grad_(True)
        model.fm_backbone.requires_grad_(True)
        # Critical fix: keep hand/point special token embeddings learnable even when LLM is frozen!
        model.register_partial_embedding_grad_hook(trainable_token_ids)
        if not training_args.fix_pointnet:
            inner.point_backbone.requires_grad_(True)
        logger.info(
            f"[Stage {training_args.train_stage}] LLM frozen; training adapter + grasp head + "
            f"{len(trainable_token_ids)} special token embeddings."
        )
    else:
        model.requires_grad_(True)
        inner.fix_llm = False
        if training_args.fix_pointnet:
            inner.point_backbone.requires_grad_(False)
        if not training_args.tune_mm_mlp_adapter:
            inner.point_proj.requires_grad_(False)
        logger.info(
            f"[Stage {training_args.train_stage}] Full LLM trainable "
            f"(fix_pointnet={training_args.fix_pointnet}, tune_adapter={training_args.tune_mm_mlp_adapter})."
        )
    if getattr(model.config, "blind_no_3d", False):
        inner.fix_pointnet = True
        inner.point_backbone.requires_grad_(False)
        inner.point_proj.requires_grad_(False)
        logger.info("[BlindNo3D] Zeroing all 3D point tokens & freezing point_backbone + point_proj.")
    return model


class EpochPromptRotationCallback(transformers.TrainerCallback):
    """Rotate deterministic 3-variant phrasings [v0, v1, v2] on GraspDataset each epoch."""

    def __init__(self, dataset, logger=None):
        self.dataset = dataset
        self.logger = logger

    def on_epoch_begin(self, args, state, control, **kwargs):
        ep_offset = int(os.environ.get("PROMPT_EPOCH_OFFSET", "0") or 0)
        ep = int(state.epoch or 0) + ep_offset
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(ep)
            if self.logger is not None and args.local_rank in (-1, 0):
                self.logger.info(f"[EpochPromptRotation] Set dataset prompt variant epoch={ep} (slot={ep % 3}, offset={ep_offset})")


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if training_args.warmup_ratio is not None and training_args.warmup_steps == 0:
        training_args.warmup_steps = training_args.warmup_ratio

    training_args.log_level = "info"
    os.makedirs(training_args.output_dir, exist_ok=True)
    logger = build_logger(__name__, os.path.join(training_args.output_dir, "train.log"))

    backbone_type = detect_backbone_type(model_args.model_name_or_path)
    logger.info(f"Detected backbone_type={backbone_type} from {model_args.model_name_or_path}")

    # Resolve instruction level automatically from train_stage (Appendix G)
    if data_args.instruction_level == "auto":
        if training_args.train_stage == 3 or data_args.use_contact:
            data_args.instruction_level = "high"
        elif training_args.train_stage == 2:
            data_args.instruction_level = "stage2_mix"
        else:
            data_args.instruction_level = "low"
    data_args.caption_only = (training_args.train_stage == 1 and data_args.caption_anno_path is not None)
    if training_args.train_stage == 1 and not data_args.caption_anno_path:
        data_args.include_text_labels = True
    if training_args.unseen_hand:
        data_args.hands = [training_args.unseen_hand]

    config_overrides = _build_config_overrides(training_args, model_args, data_args)
    # CRITICAL: Never store trainable parameters in raw bfloat16 under pure PyTorch DDP/AdamW!
    # In pure bf16 without FP32 master weights, AdamW updates with lr <= 1e-4 underflow half-ULP
    # and freeze LLM / RMSNorm / FM head weights.
    # - With DeepSpeed ZeRO: load bf16 (DeepSpeed BF16_Optimizer allocates sharded FP32 master weights).
    # - Without DeepSpeed (pure DDP): ALWAYS load torch.float32 so PyTorch AMP (--bf16 True) computes
    #   in bf16 while updating full FP32 master weights!
    if training_args.deepspeed:
        torch_dtype = torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else torch.float32)
        precision_mode = f"deepspeed({torch_dtype}, sharded fp32 master weights)"
    else:
        torch_dtype = torch.float32
        precision_mode = f"amp_ddp(fp32 master weights, bf16={training_args.bf16})"
    logger.info(f"[Precision] {precision_mode}")

    model = load_graspllm_model(
        model_args.model_name_or_path,
        config_overrides=config_overrides,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch_dtype,
        model_debug=training_args.model_debug,
    )
    model.config.use_cache = False

    # Padding & conversation template tailored to backbone
    if backbone_type == "qwen3_5":
        padding_side = "left"
        conv_template = "qwen3_5"
        use_fast = True
    else:
        padding_side = "right"
        conv_template = "vicuna_v1_1"
        use_fast = False

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side=padding_side,
        use_fast=use_fast,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    conversation_lib.default_conversation = conversation_lib.conv_templates[conv_template]
    model.config.conv_template = conv_template
    model.config.padding_side = padding_side

    # Check if loading from an already-initialized GraspLLM checkpoint (e.g. Stage 1 -> Stage 2)
    _is_existing_graspllm = False
    _cfg_json = os.path.join(model_args.model_name_or_path, "config.json")
    if os.path.exists(_cfg_json):
        import json as _json
        with open(_cfg_json, "r") as _f:
            _raw_mt = _json.load(_f).get("model_type", "")
        _is_existing_graspllm = _raw_mt in ("graspllm", "graspllm_qwen3_5")

    # Point + hand special tokens (+ optional 256-bin AR pose tokens)
    model.initialize_tokenizer_point_backbone_config(
        tokenizer=tokenizer, device=training_args.device, fix_llm=training_args.fix_llm
    )
    model.initialize_hand_tokens(tokenizer)
    pose_bin_token_ids = []
    if data_args.use_ar_pose_bins:
        n_pose_new, pose_bin_token_ids = model.initialize_pose_bin_tokens(tokenizer, num_bins=256)
        logger.info(
            f"[FM+AR] Enabled 256-bin AR pose tokens (added={n_pose_new}, total_pose_tokens={len(pose_bin_token_ids)})"
        )
    if training_args.point_backbone_ckpt and not _is_existing_graspllm:
        model.get_model().load_point_backbone_checkpoint(training_args.point_backbone_ckpt)
    elif _is_existing_graspllm:
        logger.info(
            f"Resuming from existing GraspLLM checkpoint ({model_args.model_name_or_path}); "
            f"keeping checkpoint point_backbone and adapter weights."
        )

    pbc = model.get_model().point_backbone_config
    data_args.point_backbone_config = pbc
    data_args.conv_template = conv_template
    data_args.padding_side = padding_side

    trainable_token_ids = list(model.config.hand_token_ids.values())
    if pose_bin_token_ids:
        trainable_token_ids.extend(pose_bin_token_ids)
    if pbc.get("mm_use_point_start_end", False):
        trainable_token_ids.extend([pbc["point_start_token"], pbc["point_end_token"]])

    model = _configure_freezing_and_lora(model, training_args, backbone_type, trainable_token_ids, logger)

    if training_args.gradient_checkpointing:
        if not training_args.gradient_checkpointing_kwargs:
            training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        logger.info(f"[GradientCheckpointing] Enabled with kwargs={training_args.gradient_checkpointing_kwargs}")

    # Sanitize legacy LLaMA/Vicuna generation_config (e.g. do_sample=False with temperature/top_p set)
    # so newer transformers does not raise ValueError during checkpoint / final save_pretrained().
    _gen_cfg = getattr(model, "generation_config", None)
    if _gen_cfg is not None and not getattr(_gen_cfg, "do_sample", False):
        if getattr(_gen_cfg, "temperature", None) is not None and _gen_cfg.temperature != 1.0:
            _gen_cfg.temperature = None
        if getattr(_gen_cfg, "top_p", None) is not None and _gen_cfg.top_p != 1.0:
            _gen_cfg.top_p = None

    # Enable find_unused_parameters in DDP when optional branches/hands may be inactive in a batch
    if training_args.ddp_find_unused_parameters is None:
        training_args.ddp_find_unused_parameters = True

    data_args.total_train_epochs = float(training_args.num_train_epochs)
    data_module = make_grasp_data_module(tokenizer=tokenizer, data_args=data_args)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    data_module["grasp_dataset"].apply_stats_to_model(base_model)

    trainer_data = {
        "train_dataset": data_module["train_dataset"],
        "eval_dataset": data_module["eval_dataset"],
        "data_collator": data_module["data_collator"],
    }
    trainer = GraspLLMTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        callbacks=[EpochPromptRotationCallback(data_module["train_dataset"], logger=logger)],
        **trainer_data,
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    if trainer.args.should_save:
        tokenizer.save_pretrained(training_args.output_dir)
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    if trainer.args.should_save:
        with open(os.path.join(training_args.output_dir, ".save_complete"), "w") as _f:
            _f.write("ok\n")
    # Synchronize all multi-node ranks so Stage 2 never reads a partially-flushed Stage 1 checkpoint
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    train()
