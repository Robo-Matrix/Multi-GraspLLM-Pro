#!/bin/bash
# End-to-end Multi-GraspLLM evaluation:
#   1) Model inference + CD / Pen / Diversity / Time in .venv
#   2) Headless NVIDIA Isaac Sim 6.2 PhysX Success Rate (SR) in .venv-isaac
#
# Usage:
#   bash graspllm/scripts/eval_graspllm_with_isaac.sh <MODEL_CKPT> [MAX_EVAL] [PROTOCOL]
#   PROTOCOL: paper_3dir (CoRL 2026 3-gravity 10cm lift, default) or dro_6dir
set -eo pipefail

MODEL_CKPT="${1:?Usage: $0 <MODEL_CKPT> [MAX_EVAL] [PROTOCOL]}"
MAX_EVAL="${2:-25}"
PROTOCOL="${3:-paper_3dir}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-0.05}"
HANDS="${HANDS:-allegro shadow barrett jaco panda}"
GPU="${GPU:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
DATA_ROOT="${DATA_ROOT:-${REPO_DIR}/data/Multi-GraspSet-16M-pro/eval_seen}"
PYTHON_TRAIN="${PYTHON_TRAIN:-python}"
PYTHON_ISAAC="${PYTHON_ISAAC:-${REPO_DIR}/.venv-isaac/bin/python}"
OUT_DIR="${OUT_DIR:-${MODEL_CKPT%/}/eval_${PROTOCOL}}"
mkdir -p "$OUT_DIR"

PREDS_JSON="${OUT_DIR}/preds.json"
SIM_JSON="${OUT_DIR}/isaac_sim_results.json"

cd "${REPO_DIR}"

echo "========== [1/2] Model Inference + Geometry Metrics (CD / Pen / Time) =========="
CUDA_VISIBLE_DEVICES="$GPU" USE_TF=0 "$PYTHON_TRAIN" graspllm/eval/eval_grasp.py \
    --model_path "$MODEL_CKPT" \
    --data_root "$DATA_ROOT" \
    --hands $HANDS \
    --max_eval "$MAX_EVAL" \
    --vector_guidance \
    --guidance_scale "$GUIDANCE_SCALE" \
    --save_preds "$PREDS_JSON"

echo "========== [2/2] Headless Isaac Sim PhysX Evaluation (${PROTOCOL}) =========="
OMNI_KIT_ACCEPT_EULA=YES "$PYTHON_ISAAC" -u graspllm/eval/isaac_sim_eval.py \
    --data_root "$DATA_ROOT" \
    --preds "$PREDS_JSON" \
    --hands $HANDS \
    --protocol "$PROTOCOL" \
    --gpu "$GPU" \
    --output_json "$SIM_JSON"
