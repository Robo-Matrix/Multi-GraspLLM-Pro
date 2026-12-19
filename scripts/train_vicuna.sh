#!/bin/bash
# Two-stage multi-node (2 / 16 / 32 GPU) training for Multi-GraspLLM with Vicuna-7B-v1.5.
set -eo pipefail
set -x

PYTHON_BIN="${PYTHON_BIN:-python}"
LLM_CKPT="${1:-${LLM_CKPT:-lmsys/vicuna-7b-v1.5}}"
POINT_CKPT="${2:-${POINT_CKPT:-./pretrained/point_bert_v1.2.pt}}"
DATA_ROOT="${3:-${DATA_ROOT:-./data/Multi-GraspSet-16M-pro/mini}}"
OUTPUT_ROOT="${4:-${OUTPUT_ROOT:-./outputs/graspllm_vicuna7b_2stage}}"

STAGE="${STAGE:-both}"
STAGE1_DIR="${STAGE1_DIR:-${OUTPUT_ROOT}/stage1}"
STAGE2_DIR="${STAGE2_DIR:-${OUTPUT_ROOT}/stage2}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-0.10}"
STAGE2_EPOCHS="${STAGE2_EPOCHS:-3}"
STAGE1_LR="${STAGE1_LR:-2e-4}"
STAGE2_LR="${STAGE2_LR:-1e-4}"
STAGE2_BACKBONE_LR="${STAGE2_BACKBONE_LR:-2e-5}"
FIX_POINTNET_STAGE2="${FIX_POINTNET_STAGE2:-False}"

GRASP_BLOCK_TYPE="${GRASP_BLOCK_TYPE:-dit}"
GRASP_COND_MODE="${GRASP_COND_MODE:-full_vlm}"
GRASP_HAND_IO_TYPE="${GRASP_HAND_IO_TYPE:-mlp}"
GRASP_HIDDEN="${GRASP_HIDDEN:-768}"
GRASP_NUM_LAYERS="${GRASP_NUM_LAYERS:-12}"
GRASP_NUM_HEADS="${GRASP_NUM_HEADS:-12}"
GRASP_TIMESTEP_SAMPLING="${GRASP_TIMESTEP_SAMPLING:-uniform}"
GRASP_WRIST_LOSS_WEIGHT="${GRASP_WRIST_LOSS_WEIGHT:-2.0}"
GRASP_REPEATED_DIFFUSION_STEPS="${GRASP_REPEATED_DIFFUSION_STEPS:-4}"
PC_FIXED_SCALE="${PC_FIXED_SCALE:-0.25}"
HAND_BALANCE_ALPHA="${HAND_BALANCE_ALPHA:-0.0}"
SPLIT_RATIO="${SPLIT_RATIO:-0.95}"
USE_BOUND_PROMPT="${USE_BOUND_PROMPT:-True}"
USE_AR_POSE_BINS="${USE_AR_POSE_BINS:-False}"
PC_CACHE_MAX="${PC_CACHE_MAX:-12000}"
INSTRUCTION_LEVEL="${INSTRUCTION_LEVEL:-all}"
LAMBDA_TEXT="${LAMBDA_TEXT:-0.5}"
LAMBDA_GRASP="${LAMBDA_GRASP:-1.0}"
STAGE2_SAVE_STRATEGY="${STAGE2_SAVE_STRATEGY:-epoch}"
STAGE2_SAVE_STEPS="${STAGE2_SAVE_STEPS:-2000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"

SCRIPT_DIR_INIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR_INIT="$(dirname "${SCRIPT_DIR_INIT}")"
DEEPSPEED_CFG="${DEEPSPEED_CFG-${REPO_DIR_INIT}/configs/zero2_bf16_no_overlap.json}"

CAPTION_DATA="${CAPTION_DATA:-}"
CAPTION_ANNO="${CAPTION_ANNO:-}"
CAPTION_MIX_RATIO="${CAPTION_MIX_RATIO:-0.10}"
STAGE1_CAPTION_MIX_RATIO="${STAGE1_CAPTION_MIX_RATIO:-0.50}"
STAGE2_CAPTION_TARGET_EPOCHS="${STAGE2_CAPTION_TARGET_EPOCHS:-}"
AUG_PROMPTS="${AUG_PROMPTS:-${DATA_ROOT%/}/augmented_prompts.jsonl}"

# ---- Sanitize LD_LIBRARY_PATH (avoid base-image NGC torch/lib shadowing .venv torch) ----
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    _CLEAN_LD=""
    IFS=":" read -r -a _LD_PARTS <<< "${LD_LIBRARY_PATH}"
    for _p in "${_LD_PARTS[@]}"; do
        case "${_p}" in
            ""|*/dist-packages/torch/lib|*/dist-packages/torch_tensorrt/lib) ;;
            *) _CLEAN_LD="${_CLEAN_LD:+${_CLEAN_LD}:}${_p}" ;;
        esac
    done
    export LD_LIBRARY_PATH="${_CLEAN_LD}"
fi

export USE_TF=0
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/.cache}"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${XDG_CACHE_HOME}"

NNODES="${NNODES:-${WORLD_SIZE:-1}}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
if [ "${NNODES}" -gt 1 ]; then
    NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
    MASTER_ADDR="${MASTER_ADDR:?Multi-node requires MASTER_ADDR}"
    MASTER_PORT="${MASTER_PORT:-29602}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
    # Set NCCL_IB_HCA externally if your cluster uses InfiniBand RDMA
    if [ -n "${NCCL_IB_HCA:-}" ]; then export NCCL_IB_HCA; fi
    export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-5}"
    export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
    export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
    export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-4}"
    export NCCL_IB_SPLIT_DATA_ON_QPS="${NCCL_IB_SPLIT_DATA_ON_QPS:-0}"
    export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-16777216}"
    export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
    export NCCL_IB_RETRY_CNT="${NCCL_IB_RETRY_CNT:-7}"
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
else
    NPROC_PER_NODE="${NPROC_PER_NODE:-${GPUS:-2}}"
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    MASTER_PORT="${MASTER_PORT:-29602}"
fi

TOTAL_GPUS=$((NNODES * NPROC_PER_NODE))
PER_DEVICE_BS="${PER_DEVICE_BS:-8}"
if [ -z "${GRAD_ACCUM:-}" ]; then
    TARGET_GBS=256
    [ "${TOTAL_GPUS}" -le 4 ] && TARGET_GBS=64
    GRAD_ACCUM=$(( (TARGET_GBS + TOTAL_GPUS * PER_DEVICE_BS - 1) / (TOTAL_GPUS * PER_DEVICE_BS) ))
    [ "${GRAD_ACCUM}" -lt 1 ] && GRAD_ACCUM=1
fi
NUM_WORKERS="${NUM_WORKERS:-8}"
OPTIM_NAME="${OPTIM_NAME:-adamw_torch_fused}"
TF32="${TF32:-True}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

EXTRA_ARGS=()
STAGE1_EXTRA_ARGS=()
STAGE2_EXTRA_ARGS=()
if [[ -f "$CAPTION_ANNO" ]] && [[ "$CAPTION_ANNO" == *.jsonl || -f "${CAPTION_DATA%/}/.extracted_ok" ]]; then
    EXTRA_ARGS+=(--caption_data_path "$CAPTION_DATA" --caption_anno_path "$CAPTION_ANNO")
    STAGE1_EXTRA_ARGS+=(--caption_mix_ratio "$STAGE1_CAPTION_MIX_RATIO")
    STAGE2_EXTRA_ARGS+=(--caption_mix_ratio "$CAPTION_MIX_RATIO")
    if [[ -n "${STAGE2_CAPTION_TARGET_EPOCHS}" ]]; then
        STAGE2_EXTRA_ARGS+=(--caption_target_epochs "$STAGE2_CAPTION_TARGET_EPOCHS")
    fi
fi
if [[ -f "$AUG_PROMPTS" ]]; then
    EXTRA_ARGS+=(--augmented_prompts_path "$AUG_PROMPTS")
fi
if [[ -n "${DEEPSPEED_CFG}" && -f "${DEEPSPEED_CFG}" ]]; then
    EXTRA_ARGS+=(--deepspeed "${DEEPSPEED_CFG}")
fi

COMMON_ARGS=(
    --data_root "$DATA_ROOT"
    --point_backbone PointBERT
    --point_backbone_config_name PointTransformer_8192point_2layer
    --point_proj_type linear_ln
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
    --include_object_size True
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
    "$PYTHON_BIN" -m torch.distributed.run \
        --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" \
        --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        graspllm/train/train_grasp.py \
        --model_name_or_path "$LLM_CKPT" \
        --point_backbone_ckpt "$POINT_CKPT" \
        --output_dir "$STAGE1_DIR" \
        --train_stage 2 --fix_llm True --fix_pointnet True \
        --learning_rate "$STAGE1_LR" --warmup_steps 0.05 \
        --num_train_epochs "$STAGE1_EPOCHS" \
        --save_strategy steps --save_steps 1000 \
        "${COMMON_ARGS[@]}" \
        "${STAGE1_EXTRA_ARGS[@]}"
fi

if [[ "$STAGE" == "2" || "$STAGE" == "both" ]]; then
    for _w in $(seq 1 30); do
        if [ -f "${STAGE1_DIR}/config.json" ] && { [ -f "${STAGE1_DIR}/.save_complete" ] || [ -f "${STAGE1_DIR}/model.safetensors" ] || [ -f "${STAGE1_DIR}/model.safetensors.index.json" ]; }; then
            break
        fi
        sleep 2
    done
    STAGE2_PORT=$((MASTER_PORT + 1))
    "$PYTHON_BIN" -m torch.distributed.run \
        --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" \
        --master_addr="$MASTER_ADDR" --master_port="$STAGE2_PORT" \
        graspllm/train/train_grasp.py \
        --model_name_or_path "$STAGE1_DIR" \
        --output_dir "$STAGE2_DIR" \
        --train_stage 2 --fix_llm False --fix_pointnet "$FIX_POINTNET_STAGE2" \
        --backbone_lr "$STAGE2_BACKBONE_LR" --learning_rate "$STAGE2_LR" --warmup_steps 0.03 \
        --num_train_epochs "$STAGE2_EPOCHS" \
        --save_strategy "$STAGE2_SAVE_STRATEGY" --save_steps "$STAGE2_SAVE_STEPS" \
        "${COMMON_ARGS[@]}" \
        "${STAGE2_EXTRA_ARGS[@]}"
fi
