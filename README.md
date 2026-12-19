<div align="center">

# Multi-GraspLLM-Pro

### A Plug-and-Play Multimodal Foundation Framework for Multi-Embodiment Semantic Dexterous Grasping at 16M Scale

<p>
  <img src="https://img.shields.io/badge/CoRL_2026-Accepted-d97706?style=for-the-badge" alt="CoRL 2026 Accepted" />
  <a href="https://multi-graspllm.github.io/"><img src="https://img.shields.io/badge/Project_Page-Multi--GraspLLM-0f766e?style=for-the-badge" alt="Project Page" /></a>
  <a href="https://arxiv.org/abs/2412.08468"><img src="https://img.shields.io/badge/arXiv-2412.08468-b31b1b?style=for-the-badge" alt="arXiv:2412.08468" /></a>
  <a href="https://huggingface.co/datasets/RoboMatrix/Multi-GraspSet-16M-pro"><img src="https://img.shields.io/badge/Dataset-Multi--GraspSet--16M--pro-2563eb?style=for-the-badge&logo=huggingface&logoColor=white" alt="Multi-GraspSet-16M-pro" /></a>
  <a href="https://huggingface.co/RoboMatrix/Multi-GraspLLM-Pro"><img src="https://img.shields.io/badge/Models-0.8B--9B-059669?style=for-the-badge&logo=huggingface&logoColor=white" alt="Multi-GraspLLM-Pro Models" /></a>
  <a href="https://huggingface.co/datasets/LHS-LHS/Multi-GraspSet"><img src="https://img.shields.io/badge/Dataset_v1-Multi--GraspSet-64748b?style=for-the-badge" alt="Multi-GraspSet v1" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-475569?style=for-the-badge" alt="Apache-2.0" /></a>
</p>

<p>
  <a href="#key-highlights">Highlights</a> •
  <a href="#plug-and-play-architecture">Architecture</a> •
  <a href="#benchmark-results">Benchmarks</a> •
  <a href="#installation">Installation</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/pro_diversity_15x10_preview.jpg" width="98%" alt="Multi-GraspSet-16M-pro 15x10 Multi-Part Diversity Mosaic" />
  <br />
  <sub>
    <b>Multi-GraspLLM-Pro</b> trains a single unified language-conditioned grasping model across 5 heterogeneous robotic hands (<b>Shadow 22-DoF</b>, <b>Allegro 16-DoF</b>, <b>Barrett 8-DoF</b>, <b>Jaco 3-DoF</b>, <b>Franka Panda</b>) on <b>16.64M</b> NVIDIA Isaac Sim 6.2-verified grasps spanning <b>61,470</b> multi-part 3D objects.
  </sub>
</p>

---

## News

- **`[2026]`** 🎉 **Accepted to CoRL 2026!** Our work **Multi-GraspLLM** has been accepted to the **Conference on Robot Learning (CoRL) 2026**!
- **`[2026.12]`** **Pretrained Model Family (`0.8B / 2B / 4B / 9B`) on HuggingFace**: Released all four parameter scales in one unified repository [**`Multi-GraspLLM-Pro`**](https://huggingface.co/RoboMatrix/Multi-GraspLLM-Pro) (`Utonia + Qwen3.5 + 12L DiT FM+AR256`).
- **`[2026.12]`** **Full Training & 5D Evaluation Codebase Open-Sourced**: Modular **Multi-GraspLLM-Pro** framework supporting plug-and-play 3D encoders (`Utonia`, `Point-BERT`), LLM backbones (`Qwen3.5-0.8B / 2B / 4B / 9B`, `Vicuna-7B`), hybrid `FM + AR256` action generation, native HuggingFace Parquet loading, pure point-cloud **Best-of-12 Consensus-Medoid** test-time guidance, and headless **Isaac Sim 6.2** multi-node evaluation.
- **`[2026.12]`** **Full 16.64M Dataset Live on HuggingFace**: Released [**`Multi-GraspSet-16M-pro`**](https://huggingface.co/datasets/RoboMatrix/Multi-GraspSet-16M-pro) (`59,532` pro objects · `16.03M` verified grasps + `mini` 5K-object split + strictly decontaminated `eval_seen` / `eval_unseen` benchmarks + `8192×3` fp16 metric point clouds + direct per-point part labels).

> [!NOTE]
> **Multi-GraspLLM-Pro** and **Multi-GraspSet-16M-pro** are a post-paper open-source upgrade beyond the CoRL 2026 paper (`arXiv:2412.08468`), with updated dataset scale, model architecture, and evaluation protocol; implementation details and reported numbers differ from the original paper.

---

## Key Highlights

- **30× Larger Physically-Verified Benchmark ([Multi-GraspSet-16M-pro](https://huggingface.co/datasets/lhslhslhs/Multi-GraspSet-16M-pro))**: Scales from `2.1K` objects / `500K` grasps (v1) to **`61,470` objects / `16.64M` Isaac Sim 6.2-verified grasps** across 5 robotic hands, with 3-granularity instructions (`HIGH` / `MID` / `LOW`), deterministic 3-variant natural-language paraphrases (`[v0, v1, v2]`), and strict zero-leakage decontamination manifests.
- **Plug-and-Play Modularity**: Hot-swap **3D Encoders** (`Utonia` PTv3 / `Point-BERT` / `Blind-No-3D`), **LLM Backbones** (`Qwen3.5-0.8B → 9B`, `Vicuna-7B`), **Action Heads** (`12L DiT Flow-Matching + AR256` / `Pure-FM`), and **Inference Guidance** via clean flags — without rewriting training loops.
- **100% Pure Point-Cloud SOTA Inference (Zero Object Mesh Needed)**: Single-forward LLM semantic prefill + parallel **Best-of-12** ODE rollouts + **Consensus-Medoid** part-preservation gating (`3.5 cm`) + **Hand-Centric Convex-Hull Analytical SDF** selection + 10-step joint-bounded harmless polish.
- **Production Multi-Node Scaling & 5D Evaluation**: Built for multi-node distributed training with **FlashAttention-2**, **DeepSpeed ZeRO-2 (`bf16`)**, non-reentrant gradient checkpointing, worker-safe epoch prompt rotation, and a distributed 5-dimensional benchmark suite (**Physics SR**, **Joint Phys+Sem Soft30**, **Noisy-2mm Robustness**, **Instruction Granularity**, and **Counterfactual Multi-Part Functional Accuracy**).

---

## Plug-and-Play Architecture

```mermaid
flowchart LR
    PC["8192×3 Metric Point Cloud"] --> Enc["3D Encoder (Pluggable)<br/>Utonia PTv3 / Point-BERT"]
    TXT["&lt;hand&gt; Token + Multi-Level Instruction<br/>(HIGH / MID / LOW, [v0, v1, v2])"] --> LLM
    Enc --> Proj["Modality Adapter"] --> LLM["Multimodal LLM Backbone (Pluggable)<br/>Qwen3.5 (0.8B–9B) / Vicuna-7B"]
    LLM --> AR["Auxiliary AR Branch<br/>Text + 256-Bin Pose Tokens"]
    LLM --> DiT["Shared 12L DiT Flow-Matching Head<br/>(Full-VLM Cross-Attn, R=4 Repeated Diffusion)"]
    NOISE["Noisy Hand State θ_t"] --> Eh["Hand-Specific Encoder E_h"] --> DiT
    DiT --> Dh["Hand-Specific Decoder D_h"] --> Guide["Pure-PC SOTA Test-Time Guidance<br/>Best-of-12 + Consensus-Medoid + Hand-Hull SDF"]
    Guide --> OUT["Continuous Grasp Pose<br/>Shadow / Allegro / Barrett / Jaco / Panda"]
```

### Hot-Swappable Component Matrix

| Module Axis | Supported Options | Key Flag |
| :--- | :--- | :--- |
| **3D Point Encoder** | **Utonia** (PTv3 sparse 3D backbone, SOTA) · **Point-BERT** · **No-3D Blind** (ablation) | `POINT_BACKBONE=utonia\|PointBERT`, `BLIND_NO_3D=True` |
| **LLM Backbone** | **Qwen3.5-0.8B / 2B / 4B / 9B** (left-padded GatedDeltaNet + FA2) · **Vicuna-7B-v1.5** | `LLM_CKPT=Qwen/Qwen3.5-{0.8B,2B,4B,9B}` |
| **Action Generation Head** | **12-layer DiT Flow-Matching** (`768d / 12h`, `R=4`) + **AR 256-Bin Supervision** (`FM+AR256`) or `Pure-FM` | `USE_AR_POSE_BINS=True\|False`, `GRASP_BLOCK_TYPE=dit\|llama` |
| **Multi-Embodiment I/O** | Hand-specific `<hand>` tokens, MLP encoders `E_h` & decoders `D_h`, shared latent manifold | `--hands shadow allegro barrett jaco panda` |
| **Test-Time Guidance** | Pure-PC **Best-of-12 Consensus-Medoid + Hand-Hull SDF + 10-step bounded polish** (`guidance_scale=0.0`) | `--vector_guidance` |
| **Efficiency & Scaling** | FlashAttention-2, DeepSpeed ZeRO-2 (`bf16`), non-reentrant GC, deterministic `[v0, v1, v2]` rotation | `ATTN_IMPLEMENTATION=flash_attention_2`, `GRADIENT_CHECKPOINTING=True` |

### Supported Robotic Embodiments

| Embodiment | Special Token | Kinematic Representation | `theta` Dim |
| :--- | :--- | :--- | ---: |
| **Shadow Hand** | `<shadow_hand>` | Wrist `(t, R_6d)` + 22 articulated joints | `31` |
| **Allegro Hand** | `<allegro_hand>` | Wrist `(t, R_6d)` + 16 articulated joints | `25` |
| **Barrett Hand** | `<barrett_hand>` | Wrist `(t, R_6d)` + 8 articulated joints | `17` |
| **Jaco Hand** | `<jaco_hand>` | Wrist `(t, R_6d)` + 3 articulated joints | `12` |
| **Franka Panda** | `<panda_gripper>` | Wrist `(t, R_6d)` | `9` |

---

## Visual Gallery

<p align="center">
  <img src="assets/pro_hero_5hands_5x4.png" width="95%" alt="5 Robotic Embodiments Close-Up Showcase" />
  <br />
  <sub><b>Cross-Embodiment Coverage (5×4):</b> High-precision contact grasps across Shadow, Allegro, Barrett, Jaco, and Franka Panda.</sub>
</p>

<p align="center">
  <img src="assets/pro_same_obj_multipart_4x5.png" width="95%" alt="Same-Object Multi-Embodiment Multi-Part Control" />
  <br />
  <sub><b>Same-Object Multi-Part Control (4×5):</b> Identical everyday objects grasped on distinct functional parts (color-coded) by all 5 hands.</sub>
</p>

---

## Benchmark Results

All evaluations are conducted on strictly **decontaminated 500-grasp blind benchmarks** (`eval_seen`: 945 clean unseen objects across seen categories; `eval_unseen`: 678 clean objects across 17 held-out categories) under **NVIDIA Isaac Sim 6.2 `paper_3dir`** with **100% pure point-cloud inference** (no object mesh at test time).

<p align="center">
  <img src="assets/scaling_curves.png" width="98%" alt="Multi-GraspLLM-Pro Data Scaling and Model Scaling Curves" />
  <br />
  <sub><b>Data &amp; Model Scaling on Multi-GraspSet-16M-pro:</b> (A) Scaling 12× from <code>mini</code> to <code>pro</code> yields +7.4 to +13.5 pp gains across unseen physics, joint phys+sem, noise robustness, and functional grounding. (B) Every <code>Utonia + Qwen3.5</code> scale substantially outperforms <code>Point-BERT + Vicuna-7B</code>, peaking at <code>9B</code> (59.8% Avg SOTA SR / 49.5% Avg Raw SR).</sub>
</p>

### 1. Full `pro` Benchmark (`60K` Objects · `16.03M` Verified Grasps)

| Model | Seen SOTA SR (Joint) | Unseen SOTA SR (Joint) | Avg SR | Unseen Noisy-2mm | Seen Func (Strict / Soft30) | Unseen Func (Strict / Soft30) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DexGYS` (5 hand-specific models) | 33.4% (27.8%) | 30.2% (20.8%) | 31.8% | 27.6% | 43.7% / 54.4% | 39.6% / 47.2% |
| `Point-BERT + Vicuna-7B` | 56.2% (48.0%) | 54.0% (38.5%) | 55.1% | 37.6% | 54.8% / 68.3% | 47.9% / **58.5%** |
| `Utonia + Qwen3.5-0.8B` ([Weights](https://huggingface.co/RoboMatrix/Multi-GraspLLM-Pro/tree/main/0.8B)) | 58.2% (**50.5%**) | 59.2% (41.8%) | 58.7% | **54.8%** | 55.6% / 69.0% | 47.7% / 57.7% |
| `Utonia + Qwen3.5-2B` ([Weights](https://huggingface.co/RoboMatrix/Multi-GraspLLM-Pro/tree/main/2B)) | 54.6% (45.6%) | **63.2% (47.8%)** | 58.9% | 52.4% | 56.4% / 67.9% | 50.6% / 58.0% |
| `Utonia + Qwen3.5-4B` ([Weights](https://huggingface.co/RoboMatrix/Multi-GraspLLM-Pro/tree/main/4B)) | 57.2% (47.8%) | 59.6% (47.0%) | 58.4% | 46.0% | 55.5% / 66.6% | **50.8%** / 58.4% |
| `Utonia + Qwen3.5-9B` ([Weights](https://huggingface.co/RoboMatrix/Multi-GraspLLM-Pro/tree/main/9B)) | **60.0%** (47.8%) | 59.6% (45.6%) | **59.8%** | 51.2% | **56.6% / 70.3%** | 46.6% / 57.5% |

### 2. Controlled Component Ablations on `mini` (`5K` Objects · `1.37M` Grasps, `Qwen3.5-2B`)

| Configuration | Seen SOTA SR (Joint) | Unseen SOTA SR (Joint) | Avg SR | Avg Raw SR | Seen Func (Strict / Soft30) | Unseen Func (Strict / Soft30) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DexGYS` (5 hand-specific models) | 30.8% (25.4%) | 30.2% (20.8%) | 30.5% | — | 42.1% / 53.3% | 38.3% / 46.1% |
| `No-3D Blind` (zero 3D tokens) | 45.4% (37.0%) | 36.2% (23.6%) | 40.8% | 30.9% | 47.5% / 58.4% | 40.1% / 48.6% |
| `Point-BERT` (Unfrozen) | 48.4% (**40.4%**) | **51.8% (39.2%)** | 50.1% | 40.5% | 51.9% / 62.8% | 40.8% / 50.7% |
| `Utonia` (Frozen) | 49.4% (**40.4%**) | 50.6% (37.1%) | 50.0% | 39.4% | 50.0% / 59.7% | 42.6% / 51.7% |
| `Utonia` (Unfrozen · `Pure-FM`) | 47.2% (36.5%) | 51.4% (34.5%) | 49.3% | 42.0% | **55.3%** / 63.3% | 41.8% / 53.3% |
| `Utonia` (Unfrozen · `FM+AR256`) | **52.4% (40.4%)** | 50.6% (34.3%) | **51.5%** | **43.4%** | 48.3% / **65.1%** | **44.7% / 55.7%** |

> **Key Takeaways:**
> - **Unified Foundation Model vs. Hand-Specific Baselines (`DexGYS`)**: A single unified `Multi-GraspLLM-Pro` model outperforms 5 separate hand-specific `DexGYS` models by **`+21.0 pp`** Avg SR on `mini` (`51.5%` vs `30.5%`) and **`+26.6 to +28.0 pp`** Avg SR on `pro` (`58.4%–59.8%` vs `31.8%`), with **`+27.0 pp`** higher Unseen Joint Phys+Sem (`47.8%` vs `20.8%`) and **`+27.2 pp`** higher Noisy-2mm robustness (`54.8%` vs `27.6%`).
> - **Data Scaling (`mini → pro`)**: Whereas `DexGYS` saturates across the 12× data jump (`30.5% → 31.8%` Avg SR, `0.0 pp` on Unseen), scaling 12× boosts `Utonia + Qwen3.5-2B` Unseen SR by **`+12.6 pp`** (`50.6% → 63.2%`), Unseen Joint Phys+Sem by **`+13.5 pp`** (`34.3% → 47.8%`), Noisy-2mm by **`+7.6 pp`** (`44.8% → 52.4%`), and Unseen Func Strict by **`+5.9 pp`** (`44.7% → 50.6%`).
> - **Model Scaling & Backbone Upgrade**: Every `Utonia + Qwen3.5` scale beats `Point-BERT + Vicuna-7B` across Avg SR (`+3.3 to +4.7 pp`), Avg Raw SR (`+3.4 to +5.7 pp`), and 2mm noise robustness (`+8.4 to +17.2 pp`), with `9B` reaching **`60.0%`** Seen SR, **`70.3%`** Seen Func Soft30, and **`59.8%`** Avg SR.
> - **Component Ablation (`mini`)**: Removing 3D perception collapses Unseen SR to `36.2%` (`23.6%` Joint / `25.8%` Raw); unfreezing `Utonia` with `FM+AR256` achieves the highest Avg SR (`51.5%`), Avg Raw SR (`43.4%`), and Soft30 functional grounding (`65.1% / 55.7%`).

---

## Installation

```bash
git clone https://github.com/Robo-Matrix/Multi-GraspLLM-Pro.git
cd Multi-GraspLLM-Pro

# Create a Python 3.10–3.12 virtual environment
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e .

# Optional: FlashAttention-2 & spconv for high-throughput Utonia + Qwen3.5 training
pip install -e ".[fast]"
```

*(For headless physics simulation evaluation, install NVIDIA Isaac Sim 6.2 in a separate `.venv-isaac` environment and pass `PYTHON_ISAAC=/path/to/.venv-isaac/bin/python`.)*

---

## Quickstart

### 1. Download `Multi-GraspSet-16M-pro` from HuggingFace

`GraspDataset` natively loads both the new HuggingFace **Parquet** shards ([`Multi-GraspSet-16M-pro`](https://huggingface.co/datasets/lhslhslhs/Multi-GraspSet-16M-pro), with automatic `[v0, v1, v2]` epoch prompt rotation) and legacy **PKL** archives ([`Multi-GraspSet v1`](https://huggingface.co/datasets/LHS-LHS/Multi-GraspSet)):

```bash
# Lightweight quickstart: mini split (~565 MiB: 1.37M grasps + eval_seen/eval_unseen + point clouds)
python scripts/prepare_hf_dataset.py --split mini --out_dir ./data/Multi-GraspSet-16M-pro

# Full 16M scaling: pro split (~4.56 GiB: 16.03M grasps + 59.5K point clouds + part labels)
python scripts/prepare_hf_dataset.py --split pro --out_dir ./data/Multi-GraspSet-16M-pro
```

### 2. Two-Stage Training (Single-Node or Multi-Node)

```bash
# Example A: Utonia + Qwen3.5-2B (FM+AR256) single-node (mini split)
GPUS=8 POINT_BACKBONE=utonia USE_AR_POSE_BINS=True \
bash scripts/train_qwen3_5.sh \
    Qwen/Qwen3.5-2B "" \
    ./data/Multi-GraspSet-16M-pro/mini \
    ./outputs/utonia_qwen3_5_2b_mini

# Example B: Utonia + Qwen3.5-9B with FlashAttention-2 + Gradient Checkpointing (multi-node, pro split)
NNODES=4 NODE_RANK=$RANK MASTER_ADDR=$MASTER_ADDR NPROC_PER_NODE=8 \
PER_DEVICE_BS=16 GRAD_ACCUM=1 GRADIENT_CHECKPOINTING=True \
POINT_BACKBONE=utonia USE_AR_POSE_BINS=True \
bash scripts/train_qwen3_5.sh \
    Qwen/Qwen3.5-9B "" \
    ./data/Multi-GraspSet-16M-pro/pro \
    ./outputs/utonia_qwen3_5_9b_pro

# Example C: Point-BERT + Vicuna-7B baseline
GPUS=8 bash scripts/train_vicuna.sh \
    lmsys/vicuna-7b-v1.5 ./pretrained/point_bert_v1.2.pt \
    ./data/Multi-GraspSet-16M-pro/mini \
    ./outputs/pb_vicuna7b_mini

# Example D: Cross-embodiment LoRA transfer to an unseen robotic hand
UNSEEN_HAND=jaco MAX_SAMPLES=10000 \
bash scripts/train_lora_transfer.sh \
    ./outputs/utonia_qwen3_5_2b_mini/stage2 \
    ./data/Multi-GraspSet-16M-pro/mini \
    ./outputs/lora_jaco_10k
```

### 3. Pure Point-Cloud Inference (SOTA Best-of-12 Vector Guidance)

```bash
python graspllm/eval/grasp_inference.py \
    --model_path ./outputs/utonia_qwen3_5_2b_mini/stage2 \
    --pc_file ./data/Multi-GraspSet-16M-pro/pc_8192/025_mug.npy \
    --hand shadow \
    --object mug \
    --part handle \
    --vector_guidance
```

### 4. Evaluation (Geometry + Functional Grounding + Isaac Sim 6.2)

```bash
# Single-node inference + Isaac Sim 6.2 physics eval
DATA_ROOT=./data/Multi-GraspSet-16M-pro/eval_seen \
bash scripts/eval_single_node.sh ./outputs/utonia_qwen3_5_2b_mini/stage2 100 paper_3dir

# Full 5-dimensional benchmark suite (Seen / Unseen / Noisy-2mm / FuncAcc / Joint Phys+Sem)
python scripts/eval_multinode_suite.py \
    --ckpt ./outputs/utonia_qwen3_5_2b_mini/stage2 \
    --ips local --gpus_per_node 8
```

---

## Repository Structure

```text
Multi-GraspLLM-Pro/
├── assets/                         # High-res Open3D Filament PBR visual gallery
├── configs/                        # DeepSpeed ZeRO-1/2/3 configs (incl. bf16 + no-overlap)
├── graspllm/
│   ├── data/
│   │   ├── grasp_dataset.py        # Unified Parquet (HF 16M-pro) & PKL (v1) dataset + VQA mixer
│   │   └── augment_grasp_prompts.py
│   ├── model/
│   │   ├── graspllm_qwen3_5.py     # Qwen3.5 (0.8B–9B) multimodal grasp model (FA2 + Blind ablation)
│   │   ├── graspllm.py             # Llama / Vicuna multimodal grasp model
│   │   ├── grasp_modules.py        # DiT / Llama Flow-Matching action head + per-hand E_h / D_h
│   │   ├── physics_guidance.py     # Pure-PC Hand-Hull SDF + Consensus-Medoid Best-of-K guidance
│   │   ├── utonia/                 # Utonia PTv3 3D encoder + Triton Hilbert serialization
│   │   └── pointbert/              # Point-BERT 3D encoder
│   ├── train/
│   │   ├── train_grasp.py          # Two-stage trainer + differential LR + epoch prompt rotation
│   │   └── grasp_trainer.py
│   └── eval/
│       ├── grasp_inference.py      # Standalone inference CLI & Python API
│       ├── eval_grasp.py           # Geometry (CD / Pen / Diversity) + prediction exporter
│       ├── eval_functional_acc.py  # Counterfactual multi-part semantic grounding evaluator
│       ├── eval_joint_phys_sem.py  # Post-hoc Joint Phys+Sem (Strict & Soft30) scorer
│       └── isaac_sim_eval.py       # Headless NVIDIA Isaac Sim 6.2 multi-worker PhysX evaluator
├── scripts/
│   ├── prepare_hf_dataset.py       # 1-command HuggingFace dataset downloader & unpacker
│   ├── train_qwen3_5.sh            # Plug-and-play Qwen3.5 (0.8B–9B) training launcher
│   ├── train_vicuna.sh             # Point-BERT + Vicuna-7B baseline launcher
│   ├── train_lora_transfer.sh      # Cross-embodiment LoRA transfer to unseen hands
│   ├── eval_single_node.sh         # Single-node inference + Isaac Sim evaluation
│   ├── eval_multinode_suite.py     # Distributed 5-dimensional evaluation orchestrator
│   └── graspllm_smoke_test.py      # Fast end-to-end smoke test
├── tests/                          # Core compute unit tests
├── pyproject.toml
└── LICENSE                         # Apache-2.0
```

---

## Citation

If you find **Multi-GraspLLM-Pro** or **Multi-GraspSet-16M-pro** useful in your research, please cite:

```bibtex
@misc{li2024multigraspllmmultimodalllmmultihand,
  title         = {Multi-GraspLLM: A Multimodal LLM for Multi-Hand Semantic Guided Grasp Generation},
  author        = {Haosheng Li and Weixin Mao and Weipeng Deng and Chenyu Meng and Haoqiang Fan and Tiancai Wang and Ping Tan and Hongan Wang and Xiaoming Deng},
  year          = {2024},
  eprint        = {2412.08468},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2412.08468}
}
```

## License

This repository is released under the [Apache-2.0 License](LICENSE).
