#!/bin/bash
# Cross-Embodiment LoRA Transfer to an unseen hand (Sec. 5.4 & Appendix H, Eq. 16).
# Example: adapt a model pre-trained on 4 hands to unseen Jaco hand with 10k or 25k samples.
set -eo pipefail
set -x

PYTHON_BIN="${PYTHON_BIN:-python}"
PRETRAINED_CKPT=${1:?"Pass path to pretrained Multi-GraspLLM checkpoint"}
DATA_ROOT=${2:-"./data/Multi-GraspSet-16M-pro/mini"}
OUTPUT_DIR=${3:-"outputs/graspllm_lora_jaco_10k"}
UNSEEN_HAND=${UNSEEN_HAND:-"jaco"}
MAX_SAMPLES=${MAX_SAMPLES:-10000}
GPUS=${GPUS:-2}
MASTER_PORT=${MASTER_PORT:-29603}

export USE_TF=0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node="$GPUS" --master_port="$MASTER_PORT" \
    graspllm/train/train_grasp.py \
    --model_name_or_path "$PRETRAINED_CKPT" \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --use_lora True \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_target_modules auto \
    --unseen_hand "$UNSEEN_HAND" \
    --max_samples "$MAX_SAMPLES" \
    --instruction_level high \
    --use_color True \
    --normalize_pc True \
    --pc_scale_mode fixed \
    --pc_fixed_scale 0.20 \
    --include_object_size True \
    --bf16 True \
    --num_train_epochs 5 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --learning_rate 2e-4 \
    --warmup_steps 0.05 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --save_strategy epoch \
    --model_max_length 2048 \
    --dataloader_num_workers 4 \
    --report_to none
