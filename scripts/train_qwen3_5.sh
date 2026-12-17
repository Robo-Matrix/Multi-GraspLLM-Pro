#!/bin/bash
# Plug-and-Play Two-Stage Training for Multi-GraspLLM-Pro (Qwen3.5-0.8B / 2B / 4B / 9B).
#
# Modular switches (via environment variables):
#   LLM_CKPT             : HuggingFace ID or local path (e.g. Qwen/Qwen3.5-2B, Qwen/Qwen3.5-9B)
#   POINT_BACKBONE       : utonia (default, SOTA) | PointBERT
#   BLIND_NO_3D          : False (default) | True (No-3D ablation)
#   USE_AR_POSE_BINS     : True (default, FM+AR256) | False (Pure-FM)
#   ATTN_IMPLEMENTATION  : flash_attention_2 (default, fast) | sdpa
#   GRADIENT_CHECKPOINTING: False (default for <=4B) | True (recommended for 9B)
#   STAGE                : both (default) | 1 | 2
#
# Single-node example (8 GPUs, Mini split):
#   GPUS=8 POINT_BACKBONE=utonia USE_AR_POSE_BINS=True \
#   bash scripts/train_qwen3_5.sh Qwen/Qwen3.5-2B "" ./data/Multi-GraspSet-16M-pro/mini ./outputs/qwen3_5_2b_mini
set -eo pipefail
set -x

PYTHON_BIN="${PYTHON_BIN:-python}"
LLM_CKPT="${1:-${LLM_CKPT:-Qwen/Qwen3.5-2B}}"
POINT_BACKBONE="${POINT_BACKBONE:-utonia}"
POINT_PROJ_TYPE="${POINT_PROJ_TYPE:-linear_ln}"
PC_FIXED_SCALE="${PC_FIXED_SCALE:-0.20}"
UTONIA_VARIANT="${UTONIA_VARIANT:-utonia}"
UTONIA_NUM_TOKENS="${UTONIA_NUM_TOKENS:-256}"
UTONIA_GRID_SIZE="${UTONIA_GRID_SIZE:-0.01}"
UTONIA_COORD_SCALE="${UTONIA_COORD_SCALE:-1.0}"
UTONIA_UPCAST_LEVELS="${UTONIA_UPCAST_LEVELS:-2}"
UTONIA_POOL_K="${UTONIA_POOL_K:-16}"
UTONIA_ESTIMATE_NORMALS="${UTONIA_ESTIMATE_NORMALS:-False}"
UTONIA_ADD_METRIC_PE="${UTONIA_ADD_METRIC_PE:-False}"
UTONIA_ADD_NORMAL_PE="${UTONIA_ADD_NORMAL_PE:-False}"

STAGE1_LR="${STAGE1_LR:-3e-4}"
STAGE2_LR="${STAGE2_LR:-2e-4}"
STAGE2_BACKBONE_LR="${STAGE2_BACKBONE_LR:-2e-5}"
FIX_POINTNET_STAGE2="${FIX_POINTNET_STAGE2:-False}"
HAND_BALANCE_ALPHA="${HAND_BALANCE_ALPHA:-0.0}"
INCLUDE_OBJECT_SIZE="${INCLUDE_OBJECT_SIZE:-True}"
BLIND_NO_3D="${BLIND_NO_3D:-False}"
SPLIT_RATIO="${SPLIT_RATIO:-1.0}"
USE_BOUND_PROMPT="${USE_BOUND_PROMPT:-True}"
USE_AR_POSE_BINS="${USE_AR_POSE_BINS:-True}"
PC_CACHE_MAX="${PC_CACHE_MAX:-12000}"
INSTRUCTION_LEVEL="${INSTRUCTION_LEVEL:-all}"
LAMBDA_TEXT="${LAMBDA_TEXT:-0.5}"
LAMBDA_GRASP="${LAMBDA_GRASP:-1.0}"
STAGE2_SAVE_STRATEGY="${STAGE2_SAVE_STRATEGY:-epoch}"
STAGE2_SAVE_STEPS="${STAGE2_SAVE_STEPS:-2000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
PROMPT_EPOCH_OFFSET="${PROMPT_EPOCH_OFFSET:-0}"

export ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
export CAPTION_MAX_CHARS="${CAPTION_MAX_CHARS:-850}"

if [[ "${POINT_BACKBONE,,}" == utonia* ]]; then
    export GRASP_HILBERT_TRITON="${GRASP_HILBERT_TRITON:-1}"
    export GRASP_FPS_GRAPH="${GRASP_FPS_GRAPH:-1}"
    _DEFAULT_POINT_CKPT=""
else
    _DEFAULT_POINT_CKPT="./pretrained/point_bert_v1.2.pt"
fi
POINT_CKPT="${2:-${POINT_CKPT:-${_DEFAULT_POINT_CKPT}}}"
DATA_ROOT="${3:-${DATA_ROOT:-./data/Multi-GraspSet-16M-pro/mini}}"
OUTPUT_ROOT="${4:-${OUTPUT_ROOT:-./outputs/graspllm_qwen3_5_2b}}"

STAGE="${STAGE:-both}"
STAGE1_DIR="${STAGE1_DIR:-${OUTPUT_ROOT}/stage1}"
STAGE2_DIR="${STAGE2_DIR:-${OUTPUT_ROOT}/stage2}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-0.10}"
STAGE2_EPOCHS="${STAGE2_EPOCHS:-3}"

# Flow-matching DiT head (12 interleaved Cross/Self layers, 768d/12h, R=4 repeated diffusion)
GRASP_BLOCK_TYPE="${GRASP_BLOCK_TYPE:-dit}"
GRASP_COND_MODE="${GRASP_COND_MODE:-full_vlm}"
GRASP_HAND_IO_TYPE="${GRASP_HAND_IO_TYPE:-mlp}"
GRASP_HIDDEN="${GRASP_HIDDEN:-768}"
GRASP_NUM_LAYERS="${GRASP_NUM_LAYERS:-12}"
GRASP_NUM_HEADS="${GRASP_NUM_HEADS:-12}"
GRASP_TIMESTEP_SAMPLING="${GRASP_TIMESTEP_SAMPLING:-uniform}"
GRASP_WRIST_LOSS_WEIGHT="${GRASP_WRIST_LOSS_WEIGHT:-2.0}"
GRASP_REPEATED_DIFFUSION_STEPS="${GRASP_REPEATED_DIFFUSION_STEPS:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

if [[ "${POINT_BACKBONE,,}" == utonia* ]]; then
    DEEPSPEED_CFG="${DEEPSPEED_CFG-${REPO_DIR}/configs/zero2_bf16.json}"
else
    DEEPSPEED_CFG="${DEEPSPEED_CFG-${REPO_DIR}/configs/zero2_bf16_no_overlap.json}"
fi

# Optional 3D Point-VQA co-training data
CAPTION_DATA="${CAPTION_DATA:-}"
CAPTION_ANNO="${CAPTION_ANNO:-}"
CAPTION_MIX_RATIO="${CAPTION_MIX_RATIO:-0.10}"
STAGE1_CAPTION_MIX_RATIO="${STAGE1_CAPTION_MIX_RATIO:-0.50}"
AUG_PROMPTS="${AUG_PROMPTS:-${DATA_ROOT%/}/augmented_prompts.jsonl}"

export USE_TF=0
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NNODES="${NNODES:-${WORLD_SIZE:-1}}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
if [ "${NNODES}" -gt 1 ]; then
    NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
    MASTER_ADDR="${MASTER_ADDR:?Multi-node requires MASTER_ADDR}"
    MASTER_PORT="${MASTER_PORT:-29601}"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
else
    NPROC_PER_NODE="${NPROC_PER_NODE:-${GPUS:-1}}"
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    MASTER_PORT="${MASTER_PORT:-29601}"
fi

TOTAL_GPUS=$((NNODES * NPROC_PER_NODE))
PER_DEVICE_BS="${PER_DEVICE_BS:-8}"
if [ -z "${GRAD_ACCUM:-}" ]; then
    TARGET_GBS=256
    if [ "${TOTAL_GPUS}" -le 4 ]; then
        TARGET_GBS=64
    fi
    GRAD_ACCUM=$(( (TARGET_GBS + TOTAL_GPUS * PER_DEVICE_BS - 1) / (TOTAL_GPUS * PER_DEVICE_BS) ))
    [ "${GRAD_ACCUM}" -lt 1 ] && GRAD_ACCUM=1
fi
NUM_WORKERS="${NUM_WORKERS:-8}"
OPTIM_NAME="${OPTIM_NAME:-adamw_torch_fused}"
TF32="${TF32:-True}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"

EXTRA_ARGS=()
STAGE1_EXTRA_ARGS=()
STAGE2_EXTRA_ARGS=()
if [[ -n "$CAPTION_ANNO" && -f "$CAPTION_ANNO" ]]; then
    EXTRA_ARGS+=(--caption_data_path "$CAPTION_DATA" --caption_anno_path "$CAPTION_ANNO")
    STAGE1_EXTRA_ARGS+=(--caption_mix_ratio "$STAGE1_CAPTION_MIX_RATIO")
    STAGE2_EXTRA_ARGS+=(--caption_mix_ratio "$CAPTION_MIX_RATIO")
fi
if [[ -f "$AUG_PROMPTS" ]]; then
    EXTRA_ARGS+=(--augmented_prompts_path "$AUG_PROMPTS")
fi
if [[ -n "${DEEPSPEED_CFG}" && -f "${DEEPSPEED_CFG}" ]]; then
    EXTRA_ARGS+=(--deepspeed "${DEEPSPEED_CFG}")
fi
if [[ -n "${POINT_CKPT}" ]]; then
    STAGE1_EXTRA_ARGS+=(--point_backbone_ckpt "$POINT_CKPT")
fi
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-False}"
if [[ "${GRADIENT_CHECKPOINTING}" == "True" || "${GRADIENT_CHECKPOINTING}" == "true" || "${GRADIENT_CHECKPOINTING}" == "1" ]]; then
    STAGE2_EXTRA_ARGS+=(--gradient_checkpointing True)
fi

COMMON_ARGS=(
    --data_root "$DATA_ROOT"
    --point_backbone "$POINT_BACKBONE"
    --point_backbone_config_name PointTransformer_8192point_2layer
    --utonia_variant "$UTONIA_VARIANT"
    --utonia_num_tokens "$UTONIA_NUM_TOKENS"
    --utonia_grid_size "$UTONIA_GRID_SIZE"
    --utonia_coord_scale "$UTONIA_COORD_SCALE"
    --utonia_upcast_levels "$UTONIA_UPCAST_LEVELS"
    --utonia_pool_k "$UTONIA_POOL_K"
    --utonia_estimate_normals "$UTONIA_ESTIMATE_NORMALS"
    --utonia_add_metric_pe "$UTONIA_ADD_METRIC_PE"
    --utonia_add_normal_pe "$UTONIA_ADD_NORMAL_PE"
    --point_proj_type "$POINT_PROJ_TYPE"
    --grasp_hidden "$GRASP_HIDDEN"
    --grasp_num_layers "$GRASP_NUM_LAYERS"
    --grasp_num_heads "$GRASP_NUM_HEADS"
    --grasp_num_query 16
    --grasp_num_tokens 10
    --grasp_block_type "$GRASP_BLOCK_TYPE"
    --grasp_cond_mode "$GRASP_COND_MODE"
    --grasp_hand_io_type "$GRASP_HAND_IO_TYPE"
    --grasp_timestep_sampling "$GRASP_TIMESTEP_SAMPLING"
    --grasp_wrist_loss_weight "$GRASP_WRIST_LOSS_WEIGHT"
    --grasp_repeated_diffusion_steps "$GRASP_REPEATED_DIFFUSION_STEPS"
    --use_color True
    --normalize_pc True
    --pc_scale_mode fixed
    --pc_fixed_scale "$PC_FIXED_SCALE"
    --split_ratio "$SPLIT_RATIO"
    --use_bound_prompt "$USE_BOUND_PROMPT"
    --use_ar_pose_bins "$USE_AR_POSE_BINS"
    --pc_cache_max "$PC_CACHE_MAX"
    --hand_balance_alpha "$HAND_BALANCE_ALPHA"
    --include_object_size "$INCLUDE_OBJECT_SIZE"
    --blind_no_3d "$BLIND_NO_3D"
    --prompt_epoch_offset "$PROMPT_EPOCH_OFFSET"
    --mm_use_point_start_end False
    --instruction_level "$INSTRUCTION_LEVEL"
    --include_text_labels True
    --lambda_text "$LAMBDA_TEXT"
    --lambda_grasp "$LAMBDA_GRASP"
    --bf16 True
    --tf32 "$TF32"
    --optim "$OPTIM_NAME"
    --per_device_train_batch_size "$PER_DEVICE_BS"
    --gradient_accumulation_steps "$GRAD_ACCUM"
    --weight_decay 0.01
    --lr_scheduler_type cosine
    --logging_steps 10
    --save_total_limit "$SAVE_TOTAL_LIMIT"
    --model_max_length 2048
    --dataloader_num_workers "$NUM_WORKERS"
    --dataloader_pin_memory True
    --dataloader_persistent_workers True
    --dataloader_prefetch_factor "$PREFETCH_FACTOR"
    --report_to none
    "${EXTRA_ARGS[@]}"
)

if [[ "$STAGE" == "1" || "$STAGE" == "both" ]]; then
    echo "========== STAGE 1: Adapter + Grasp Head Warmup (${STAGE1_EPOCHS} ep) =========="
    "$PYTHON_BIN" -m torch.distributed.run \
        --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" \
        --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        graspllm/train/train_grasp.py \
        --model_name_or_path "$LLM_CKPT" \
        --output_dir "$STAGE1_DIR" \
        --train_stage 2 --fix_llm True --fix_pointnet True \
        --learning_rate "$STAGE1_LR" --warmup_steps 0.05 \
        --num_train_epochs "$STAGE1_EPOCHS" \
        --save_strategy steps --save_steps 1000 \
        "${COMMON_ARGS[@]}" \
        "${STAGE1_EXTRA_ARGS[@]}"
fi

if [[ "$STAGE" == "2" || "$STAGE" == "both" ]]; then
    echo "========== STAGE 2: Full Unfreeze Co-Train (${STAGE2_EPOCHS} ep) =========="
    if [ ! -f "${STAGE1_DIR}/config.json" ]; then
        echo "[ERROR] Stage 1 checkpoint not found at ${STAGE1_DIR}" >&2
        exit 1
    fi
    STAGE2_PORT=$((MASTER_PORT + 1))
    "$PYTHON_BIN" -m torch.distributed.run \
        --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" \
        --master_addr="$MASTER_ADDR" --master_port="$STAGE2_PORT" \
        graspllm/train/train_grasp.py \
        --model_name_or_path "$STAGE1_DIR" \
        --output_dir "$STAGE2_DIR" \
        --train_stage 2 --fix_llm False --fix_pointnet "$FIX_POINTNET_STAGE2" \
        --backbone_lr "$STAGE2_BACKBONE_LR" --learning_rate "$STAGE2_LR" \
        --warmup_steps 0.03 --num_train_epochs "$STAGE2_EPOCHS" \
        --save_strategy "$STAGE2_SAVE_STRATEGY" --save_steps "$STAGE2_SAVE_STEPS" \
        "${COMMON_ARGS[@]}" \
        "${STAGE2_EXTRA_ARGS[@]}"
fi
