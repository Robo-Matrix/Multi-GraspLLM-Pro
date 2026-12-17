"""Multi-GraspLLM model (LLaMA / Vicuna / PointLLM backbone + shared GraspHeadMixin).

Built on top of PointCloud-LLM (Point-BERT + modality adapter + causal LLM) and
extended with the Multi-GraspLLM flow-matching grasp head (CoRL 2026):

    [point tokens ; <hand> token ; instruction] + K query tokens (K=16 default)
        --LLM backbone (causal => block-wise mask, App. A Eq. 4)--> hidden states
        --slice last K tokens, project--> Qquery (semantic condition)
        --hand-specific encoder Eh (S=10)--> grasp latent A
        --shared flow-matching backbone (+time)--> grasp tokens
        --hand-specific decoder Dh--> velocity field v_hat (R^d per hand)

Supports:
  - Autoregressive text supervision L_text (Sec. 4.4 / App. D)
  - Conditional OT flow-matching loss L_FM (Sec. 4.3 / App. C)
  - Mixed batches combining captioning and grasping samples (Stage II, App. G)
  - Inference-time Euler ODE integration with optional final-step vector-field
    physics guidance (Sec. 4.5 / App. E)
"""

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, LlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from .grasp_pc_llm import PointCloudLLMConfig, PointCloudLLMModel, PointCloudLLMForCausalLM
from .grasp_modules import (
    HAND_NAMES,
    HAND_SPECS,
    HAND_NAME_TO_ID,
    hand_dof,
    hand_tokens,
    HandEncoder,
    HandDecoder,
    HandStateNormalizer,
    TimeEmbedding,
    RMSNorm,
    FlowMatchingBackbone,
)

import logging

logger = logging.getLogger(__name__)


class GraspLLMConfig(PointCloudLLMConfig):
    model_type = "graspllm"


class GraspHeadMixin:
    """Shared grasp-head, query fusion, mixed-batch loss, and guided sampling logic.

    Mixed into both ``GraspLLMLlamaForCausalLM`` (LLaMA/Vicuna/PointLLM) and
    ``GraspLLMQwen3_5ForCausalLM`` (Qwen3.5-4B).
    """

    def _init_grasp_head(self, config, llm_hidden: int):
        D = getattr(config, "grasp_hidden", 512)
        # Paper Sec. 4.2 & Sec. 5.3 default: K = 16 query tokens
        K = getattr(config, "grasp_num_query", 16)
        # Paper Sec. 4.3 & App. B default: S = 10 grasp latent tokens
        S = getattr(config, "grasp_num_tokens", 10)
        n_layers = getattr(config, "grasp_num_layers", 6)
        n_heads = getattr(config, "grasp_num_heads", 8)
        self.grasp_hands: List[str] = list(getattr(config, "grasp_hands", HAND_NAMES))

        self.grasp_hidden = D
        self.num_query = K
        self.num_grasp_tokens = S
        self.grasp_block_type = str(getattr(config, "grasp_block_type", "llama"))
        # Conditioning mode for FM denoiser:
        #   - "query":       original paper (K=16 query tokens only, no cross-attn)
        #   - "query_pc":    K=16 query + cross-attn to raw Point-BERT local 3D patches
        #   - "full_vlm":    StarVLA/GR00T-N1.5 style cross-attn to ALL VLM [point; <hand>; text] hidden tokens
        #   - "full_vlm_pc": cross-attn to BOTH full VLM [point; <hand>; text] tokens AND raw Point-BERT 3D patches
        cond_mode = getattr(config, "grasp_cond_mode", None)
        if cond_mode is None:
            cond_mode = "query_pc" if bool(getattr(config, "grasp_pc_cross_attn", False)) else "query"
        self.grasp_cond_mode = str(cond_mode)
        self.grasp_use_cross_attn = self.grasp_cond_mode in ("query_pc", "full_vlm", "full_vlm_pc")
        self.grasp_hand_io_type = str(getattr(config, "grasp_hand_io_type", "linear"))
        self.grasp_wrist_loss_weight = float(getattr(config, "grasp_wrist_loss_weight", 1.0))
        self.grasp_timestep_sampling = str(getattr(config, "grasp_timestep_sampling", "uniform"))
        self.grasp_repeated_diffusion_steps = max(1, int(getattr(config, "grasp_repeated_diffusion_steps", 1)))

        # K learnable query tokens appended at the tail of the LLM sequence (Sec. 4.2)
        self.query_tokens = nn.Parameter(torch.zeros(K, llm_hidden))
        nn.init.normal_(self.query_tokens, std=0.02)
        self.query_proj = nn.Linear(llm_hidden, D)

        # GR00T-N1.5 / StarVLA style VLM full-sequence conditioning projector (with VLLN)
        if self.grasp_cond_mode in ("full_vlm", "full_vlm_pc"):
            self.vlm_cond_proj = nn.Sequential(RMSNorm(llm_hidden), nn.Linear(llm_hidden, D), RMSNorm(D))
        else:
            self.vlm_cond_proj = None

        # Optional direct projection of 3D local patch tokens into FM denoiser
        if self.grasp_cond_mode in ("query_pc", "full_vlm_pc"):
            point_dim = int(self.get_model().point_backbone_config.get("backbone_output_dim", 384))
            proj_type = str(getattr(config, "point_proj_type", "linear_ln"))
            if proj_type == "mlp_ln":
                self.pc_cond_proj = nn.Sequential(
                    nn.Linear(point_dim, D),
                    nn.GELU(),
                    nn.Linear(D, D),
                    RMSNorm(D),
                )
            else:
                self.pc_cond_proj = nn.Sequential(nn.Linear(point_dim, D), RMSNorm(D))
        else:
            self.pc_cond_proj = None

        # Hand-specific encoders / decoders (Sec. 4.3, App. B Eq. 7, App. C Eq. 10)
        self.hand_encoders = nn.ModuleDict()
        self.hand_decoders = nn.ModuleDict()
        for name in self.grasp_hands:
            d = hand_dof(name)
            self.hand_encoders[name] = HandEncoder(d, S, D, io_type=self.grasp_hand_io_type)
            self.hand_decoders[name] = HandDecoder(d, S, D, io_type=self.grasp_hand_io_type)

        self.time_embed = TimeEmbedding(D)
        self.fm_backbone = FlowMatchingBackbone(
            hidden=D, num_layers=n_layers, num_heads=n_heads,
            num_query=K, num_grasp_tokens=S,
            block_type=self.grasp_block_type,
            use_cross_attn=self.grasp_use_cross_attn,
        )

        max_dof = max(hand_dof(n) for n in HAND_NAMES)
        self.normalizer = HandStateNormalizer(max_dof)

        # Joint-training loss weights (Sec. 4.4 / App. G)
        self.lambda_text = float(getattr(config, "lambda_text", 1.0))
        self.lambda_grasp = float(getattr(config, "lambda_grasp", 1.0))
        self._loss_text_sum = 0.0
        self._loss_text_cnt = 0
        self._loss_fm_sum = 0.0
        self._loss_fm_cnt = 0

    def _reset_grasp_head_init(self):
        """Restore variance-preserving init on grasp-head modules after HF post_init()."""
        for enc in self.hand_encoders.values():
            enc.reset_init()
        for dec in self.hand_decoders.values():
            dec.reset_init()
        self.time_embed.reset_init()
        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.zeros_(self.query_proj.bias)
        if self.vlm_cond_proj is not None:
            nn.init.xavier_uniform_(self.vlm_cond_proj[1].weight)
            nn.init.zeros_(self.vlm_cond_proj[1].bias)
        if self.pc_cond_proj is not None:
            nn.init.xavier_uniform_(self.pc_cond_proj[0].weight)
            nn.init.zeros_(self.pc_cond_proj[0].bias)
        self.fm_backbone.reset_adaln_zero()

    def ensure_hand_modules(self, hand_name: str):
        """Dynamically initialize (E_new, D_new) for an unseen hand (App. H)."""
        if hand_name not in self.hand_encoders:
            d = hand_dof(hand_name)
            device = self.query_tokens.device
            dtype = self.query_tokens.dtype
            self.hand_encoders[hand_name] = HandEncoder(
                d, self.num_grasp_tokens, self.grasp_hidden, io_type=self.grasp_hand_io_type
            ).to(device=device, dtype=dtype)
            self.hand_decoders[hand_name] = HandDecoder(
                d, self.num_grasp_tokens, self.grasp_hidden, io_type=self.grasp_hand_io_type
            ).to(device=device, dtype=dtype)
            if hand_name not in self.grasp_hands:
                self.grasp_hands.append(hand_name)
                self.config.grasp_hands = list(self.grasp_hands)

    # ------------------------------------------------------------------
    # tokenizer / embedding setup for hand tokens
    # ------------------------------------------------------------------
    def initialize_hand_tokens(self, tokenizer):
        """Add per-hand special tokens to tokenizer and resize embeddings."""
        tokens = hand_tokens()
        num_new = tokenizer.add_tokens(tokens, special_tokens=True)
        if num_new > 0:
            self.resize_token_embeddings(len(tokenizer))
            inp = self.get_input_embeddings().weight.data
            inp[-num_new:] = inp[:-num_new].mean(dim=0, keepdim=True)
            out_emb = self.get_output_embeddings()
            if out_emb is not None and out_emb.weight.data.data_ptr() != inp.data_ptr():
                out_emb.weight.data[-num_new:] = out_emb.weight.data[:-num_new].mean(dim=0, keepdim=True)
        self.config.hand_token_ids = {
            name: tokenizer.convert_tokens_to_ids(HAND_SPECS[name]["token"])
            for name in HAND_NAMES
        }
        return num_new

    def initialize_pose_bin_tokens(self, tokenizer, num_bins: int = 256):
        """Add <pose>, </pose>, and <b000>..<b255> special tokens for FM+AR co-training."""
        tokens = ["<pose>", "</pose>"] + [f"<b{i:03d}>" for i in range(num_bins)]
        num_new = tokenizer.add_tokens(tokens, special_tokens=True)
        if num_new > 0:
            self.resize_token_embeddings(len(tokenizer))
            inp = self.get_input_embeddings().weight.data
            inp[-num_new:] = inp[:-num_new].mean(dim=0, keepdim=True)
            out_emb = self.get_output_embeddings()
            if out_emb is not None and out_emb.weight.data.data_ptr() != inp.data_ptr():
                out_emb.weight.data[-num_new:] = out_emb.weight.data[:-num_new].mean(dim=0, keepdim=True)
        pose_ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
        self.config.pose_bin_token_ids = pose_ids
        return num_new, pose_ids

    def register_partial_embedding_grad_hook(self, trainable_token_ids: List[int]):
        """When LLM is frozen, allow ONLY newly added special tokens to receive grads."""
        emb = self.get_input_embeddings()
        emb.weight.requires_grad_(True)
        ids = sorted({int(i) for i in trainable_token_ids if i is not None and i >= 0})
        if not ids:
            return None

        mask = torch.zeros(emb.weight.shape[0], 1, dtype=torch.bool)
        for tid in ids:
            if tid < mask.shape[0]:
                mask[tid] = True

        def _mask_grad(grad):
            return grad * mask.to(device=grad.device, dtype=grad.dtype)

        return emb.weight.register_hook(_mask_grad)

    # ------------------------------------------------------------------
    # Backbone hooks (implemented by concrete subclasses)
    # ------------------------------------------------------------------
    def _backbone_embed_multimodal(
        self, input_ids: torch.LongTensor, point_clouds, return_point_features: bool = False
    ):
        raise NotImplementedError

    def _backbone_forward_embeds(self, inputs_embeds: torch.Tensor,
                                 attention_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _text_lm_forward(self, input_ids, attention_mask, point_clouds, labels):
        raise NotImplementedError

    # ------------------------------------------------------------------
    # shared encode: run LLM with K tail query tokens -> (Qquery, context, context_mask)
    # ------------------------------------------------------------------
    # helpers for single-pass VLM conditioning (full_vlm / full_vlm_pc)
    # ------------------------------------------------------------------
    def _build_full_vlm_context(self, hidden, prompt_only_mask, raw_pf):
        b = hidden.shape[0]
        vlm_ctx = self.vlm_cond_proj(hidden)
        vlm_mask = prompt_only_mask.to(device=hidden.device, dtype=torch.bool)
        if self.grasp_cond_mode == "full_vlm_pc" and raw_pf is not None and self.pc_cond_proj is not None:
            if isinstance(raw_pf, list):
                raw_pf = torch.stack(raw_pf, dim=0)
            pc_cond = self.pc_cond_proj(raw_pf.to(device=hidden.device, dtype=hidden.dtype))
            context = torch.cat([vlm_ctx, pc_cond], dim=1)
            pc_mask = torch.ones((b, pc_cond.shape[1]), device=vlm_mask.device, dtype=torch.bool)
            context_mask = torch.cat([vlm_mask, pc_mask], dim=1)
        else:
            context = vlm_ctx
            context_mask = vlm_mask
        q_query = self.query_proj(
            self.query_tokens.to(device=hidden.device, dtype=hidden.dtype)
        ).unsqueeze(0).expand(b, -1, -1)
        return q_query, context, context_mask

    # ------------------------------------------------------------------
    # shared encode: inference condition extraction
    # ------------------------------------------------------------------
    def _encode_condition(self, input_ids, attention_mask, point_clouds):
        need_raw_pc = self.pc_cond_proj is not None
        if need_raw_pc:
            inputs_embeds, raw_pf = self._backbone_embed_multimodal(
                input_ids, point_clouds, return_point_features=True
            )
        else:
            inputs_embeds = self._backbone_embed_multimodal(input_ids, point_clouds)  # (B, L, H)
            raw_pf = None

        b, orig_len, _ = inputs_embeds.shape
        if attention_mask is None:
            orig_mask = torch.ones((b, orig_len), device=inputs_embeds.device, dtype=torch.long)
        else:
            orig_mask = attention_mask

        # Single-pass VLA DiT mode (full_vlm / full_vlm_pc): matches _unified_forward 100%
        if self.grasp_cond_mode in ("full_vlm", "full_vlm_pc"):
            hidden = self._backbone_forward_embeds(inputs_embeds, orig_mask)  # (B, L, H)
            return self._build_full_vlm_context(hidden, orig_mask, raw_pf)

        # Paper tail-query mode (query / query_pc)
        query = self.query_tokens.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype).unsqueeze(0).expand(b, -1, -1)
        full_embeds = torch.cat([inputs_embeds, query], dim=1)  # (B, L+K, H)
        q_mask = torch.ones((b, self.num_query), device=orig_mask.device, dtype=orig_mask.dtype)
        full_mask = torch.cat([orig_mask, q_mask], dim=1)  # (B, L+K)

        # Causal mask with tail queries == block-wise causal mask (App. A Eq. 4)
        hidden = self._backbone_forward_embeds(full_embeds, full_mask)  # (B, L+K, H)
        q_hidden = hidden[:, -self.num_query:, :]  # (B, K, H)
        q_query = self.query_proj(q_hidden)  # (B, K, D)

        context = None
        context_mask = None
        if self.grasp_cond_mode == "query_pc" and raw_pf is not None and self.pc_cond_proj is not None:
            if isinstance(raw_pf, list):
                raw_pf = torch.stack(raw_pf, dim=0)
            context = self.pc_cond_proj(raw_pf.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype))
            context_mask = torch.ones((b, context.shape[1]), device=context.device, dtype=torch.bool)

        return q_query, context, context_mask

    def _sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.grasp_timestep_sampling == "beta":
            # GR00T-N1.5 / pi0 Beta(1.5, 1.0) schedule skewed toward noisier steps
            dist = torch.distributions.Beta(
                torch.tensor(1.5, device=device), torch.tensor(1.0, device=device)
            )
            return 0.999 * (1.0 - dist.sample((batch_size,)))
        if self.grasp_timestep_sampling == "logit_normal":
            # SD3 / Flux logit-normal schedule: concentrates on mid-to-high signal steps
            return torch.sigmoid(torch.randn(batch_size, device=device))
        return torch.rand(batch_size, device=device)

    def _grasp_loss_from_cond(self, q_query, context, context_mask, hand_ids, grasp_poses):
        # Keep the same R-major order and RNG draws. DiT shares K/V across R.
        R = self.grasp_repeated_diffusion_steps if self.training else 1
        if R > 1:
            q_query = q_query.repeat(R, 1, 1)
            if self.grasp_block_type != "dit":
                if context is not None:
                    context = context.repeat(R, 1, 1)
                if context_mask is not None:
                    context_mask = context_mask.repeat(R, 1)
            hand_ids = list(hand_ids) * R
            grasp_poses = list(grasp_poses) * R

        b = q_query.shape[0]
        device = q_query.device

        t = self._sample_timesteps(b, device=device)
        time_emb = self.time_embed(t)  # (B*R, D)

        targets_v = []
        groups = {}
        for i in range(b):
            name = HAND_NAMES[hand_ids[i]]
            theta1_f = grasp_poses[i].to(device=device, dtype=torch.float32)
            theta0_f = torch.randn_like(theta1_f)
            ti_f = t[i].float()
            theta_t = ((1.0 - ti_f) * theta0_f + ti_f * theta1_f).to(dtype=q_query.dtype)
            ut_f = theta1_f - theta0_f  # OT target velocity in fp32
            groups.setdefault(name, []).append((i, theta_t))
            targets_v.append(ut_f)

        # One MLP call per present hand in deterministic HAND_NAMES order so every
        # distributed rank fires identical ZeRO-2 backward hooks.
        latents = [None] * b
        zero_touch = None
        for name in HAND_NAMES:
            rows = groups.get(name)
            if rows:
                enc = self.hand_encoders[name](torch.stack([theta for _, theta in rows]))
                for (i, _), token in zip(rows, enc.unbind()):
                    latents[i] = token
            elif self.training:
                for p in self.hand_encoders[name].parameters():
                    if p.requires_grad:
                        zt = p.sum() * 0.0
                        zero_touch = zt if zero_touch is None else zero_touch + zt
        grasp_tokens = self.fm_backbone(
            q_query, torch.stack(latents), time_emb, context=context, context_mask=context_mask
        )
        wrist_w = self.grasp_wrist_loss_weight
        losses = [None] * b
        for name in HAND_NAMES:
            rows = groups.get(name)
            if rows:
                tokens = torch.stack([grasp_tokens[i] for i, _ in rows])
                pred = self.hand_decoders[name](tokens).float()
                target = torch.stack([targets_v[i] for i, _ in rows])
                err = (pred - target).square()
                if wrist_w != 1.0 and err.shape[1] > 9:
                    w = torch.ones_like(err[0])
                    w[:9] = wrist_w
                    per_pose = (err * w).sum(-1) / w.sum()
                else:
                    per_pose = err.mean(-1)
                for (i, _), value in zip(rows, per_pose.unbind()):
                    losses[i] = value
            elif self.training:
                for p in self.hand_decoders[name].parameters():
                    if p.requires_grad:
                        zt = p.sum() * 0.0
                        zero_touch = zt if zero_touch is None else zero_touch + zt
        loss = sum(losses) / b
        if zero_touch is not None:
            loss = loss + zero_touch
        return loss

    # ------------------------------------------------------------------
    # grasp flow-matching loss (per-sample, supports mixed hands)
    # ------------------------------------------------------------------
    def _grasp_forward(self, input_ids, attention_mask, point_clouds, hand_ids, grasp_poses):
        q_query, context, context_mask = self._encode_condition(input_ids, attention_mask, point_clouds)
        return self._grasp_loss_from_cond(q_query, context, context_mask, hand_ids, grasp_poses)

    # ------------------------------------------------------------------
    # unified forward supporting text-only, grasp-only, and mixed batches
    # ------------------------------------------------------------------
    def _unified_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        point_clouds=None,
        hand_ids: Optional[List[Optional[int]]] = None,
        grasp_poses=None,
        labels: Optional[torch.LongTensor] = None,
        grasp_input_ids: Optional[torch.LongTensor] = None,
        grasp_attention_mask: Optional[torch.Tensor] = None,
    ) -> CausalLMOutputWithPast:
        total_loss = None
        logits = None

        # ---- Fast Single-Pass Path for full_vlm / full_vlm_pc (2x faster, 50% VRAM!) ----
        # Because the LLM is strictly causal, prefix [point; <hand>; USER] hidden states
        # inside [point; <hand>; USER; ASST_REPLY] are bit-for-bit identical to running
        # without ASST_REPLY. We run Point-BERT + LLM ONCE, supervise L_text on reply
        # tokens (labels != -100), and cross-attend DiT strictly to prompt tokens (labels == -100)!
        if self.grasp_cond_mode in ("full_vlm", "full_vlm_pc"):
            need_raw_pc = self.pc_cond_proj is not None
            if need_raw_pc:
                inputs_embeds, raw_pf = self._backbone_embed_multimodal(
                    input_ids, point_clouds, return_point_features=True
                )
            else:
                inputs_embeds = self._backbone_embed_multimodal(input_ids, point_clouds)
                raw_pf = None

            b, seq_len, _ = inputs_embeds.shape
            orig_mask = (
                torch.ones((b, seq_len), device=inputs_embeds.device, dtype=torch.long)
                if attention_mask is None else attention_mask
            )
            hidden = self._backbone_forward_embeds(inputs_embeds, orig_mask)  # (B, L, H)

            # Text branch (only compute lm_head on rows with valid text labels)
            if labels is not None:
                # One nonzero, no per-row scalar checks. Log detached scalars only at log time.
                rows, cols = torch.where(labels[:, 1:] != -100)
                if rows.numel():
                    sel_logits = self.lm_head(hidden[rows, cols])
                    text_loss = F.cross_entropy(sel_logits.float(), labels[rows, cols + 1])
                    self._last_loss_text = text_loss.detach()
                    self._loss_text_sum += self._last_loss_text.double()
                    self._loss_text_cnt += 1
                    total_loss = self.lambda_text * text_loss
                elif self.training:
                    # Keep untied lm_head (e.g. Vicuna/LLaMA) synced across ranks on all-grasp Pure-FM batches.
                    lm_zero = None
                    for p in self.lm_head.parameters():
                        if p.requires_grad:
                            zt = p.sum() * 0.0
                            lm_zero = zt if lm_zero is None else lm_zero + zt
                    if lm_zero is not None:
                        total_loss = lm_zero if total_loss is None else total_loss + lm_zero

            # Grasp branch (strictly prompt-only context: orig_mask & (labels == -100))
            if grasp_poses is not None and hand_ids is not None:
                valid_grasp_idx = [
                    i for i, (gp, hid) in enumerate(zip(grasp_poses, hand_ids))
                    if gp is not None and hid is not None and hid >= 0
                ]
                if valid_grasp_idx:
                    if len(valid_grasp_idx) == b:
                        g_hidden, g_mask = hidden, orig_mask
                        g_lbl = labels
                        g_raw_pf = raw_pf
                        g_hids, g_poses = hand_ids, grasp_poses
                    else:
                        idx_g = torch.tensor(valid_grasp_idx, device=hidden.device, dtype=torch.long)
                        g_hidden = hidden[idx_g]
                        g_mask = orig_mask[idx_g]
                        g_lbl = labels[idx_g] if labels is not None else None
                        if isinstance(raw_pf, list):
                            g_raw_pf = [raw_pf[i] for i in valid_grasp_idx]
                        elif raw_pf is not None:
                            g_raw_pf = raw_pf[idx_g]
                        else:
                            g_raw_pf = None
                        g_hids = [hand_ids[i] for i in valid_grasp_idx]
                        g_poses = [grasp_poses[i] for i in valid_grasp_idx]

                    prompt_mask = g_mask.to(dtype=torch.bool)
                    if g_lbl is not None:
                        prompt_mask = prompt_mask & (g_lbl == -100)

                    q_query, context, context_mask = self._build_full_vlm_context(
                        g_hidden, prompt_mask, g_raw_pf
                    )
                    fm_loss = self._grasp_loss_from_cond(q_query, context, context_mask, g_hids, g_poses)
                    self._last_loss_fm = fm_loss.detach()
                    self._loss_fm_sum += self._last_loss_fm.double()
                    self._loss_fm_cnt += 1
                    total_loss = (
                        self.lambda_grasp * fm_loss
                        if total_loss is None
                        else total_loss + self.lambda_grasp * fm_loss
                    )
                elif self.training and total_loss is not None:
                    # Rare all-caption microbatch: touch trainable grasp-head params with 0.0
                    # so DeepSpeed ZeRO-2 / DDP stays 100% synced across all ranks.
                    zero_touch = 0.0
                    for mod in (
                        self.query_proj, self.vlm_cond_proj, self.pc_cond_proj,
                        self.time_embed, self.fm_backbone, self.hand_encoders, self.hand_decoders,
                    ):
                        if mod is not None:
                            for p in mod.parameters():
                                if p.requires_grad:
                                    zero_touch = zero_touch + p.sum() * 0.0
                    if self.query_tokens.requires_grad:
                        zero_touch = zero_touch + self.query_tokens.sum() * 0.0
                    total_loss = total_loss + zero_touch

            return CausalLMOutputWithPast(loss=total_loss, logits=logits)

        # ---- Legacy Two-Pass Path for paper tail-query modes (query / query_pc) ----
        # --- text branch (caption / dialogue / verbal grasp description) ---
        if labels is not None:
            valid_text_idx = [i for i in range(labels.shape[0]) if (labels[i] != -100).any()]
            if valid_text_idx:
                if len(valid_text_idx) == labels.shape[0]:
                    t_ids, t_mask, t_pcs, t_lbl = input_ids, attention_mask, point_clouds, labels
                else:
                    idx_t = torch.tensor(valid_text_idx, device=input_ids.device, dtype=torch.long)
                    t_ids = input_ids[idx_t]
                    t_mask = attention_mask[idx_t] if attention_mask is not None else None
                    t_lbl = labels[idx_t]
                    if isinstance(point_clouds, list):
                        t_pcs = [point_clouds[i] for i in valid_text_idx]
                    elif point_clouds is not None:
                        t_pcs = point_clouds[idx_t]
                    else:
                        t_pcs = None
                text_out = self._text_lm_forward(t_ids, t_mask, t_pcs, t_lbl)
                if text_out.loss is not None:
                    lt_val = float(text_out.loss.detach().item())
                    self._last_loss_text = lt_val
                    self._loss_text_sum += lt_val
                    self._loss_text_cnt += 1
                    total_loss = self.lambda_text * text_out.loss
                logits = text_out.logits

        # --- grasp branch (flow matching, skips None entries in mixed batches) ---
        # Uses prompt-only grasp_input_ids (without assistant reply) when provided
        # so training and inference query_tokens see the exact same context!
        if grasp_poses is not None and hand_ids is not None:
            g_src_ids = grasp_input_ids if grasp_input_ids is not None else input_ids
            g_src_mask = grasp_attention_mask if grasp_attention_mask is not None else attention_mask
            valid_grasp_idx = [
                i for i, (gp, hid) in enumerate(zip(grasp_poses, hand_ids))
                if gp is not None and hid is not None and hid >= 0
            ]
            if valid_grasp_idx:
                if len(valid_grasp_idx) == len(grasp_poses):
                    g_ids, g_mask, g_pcs, g_hids, g_poses = (
                        g_src_ids, g_src_mask, point_clouds, hand_ids, grasp_poses
                    )
                else:
                    idx_g = torch.tensor(valid_grasp_idx, device=g_src_ids.device, dtype=torch.long)
                    g_ids = g_src_ids[idx_g]
                    g_mask = g_src_mask[idx_g] if g_src_mask is not None else None
                    if isinstance(point_clouds, list):
                        g_pcs = [point_clouds[i] for i in valid_grasp_idx]
                    elif point_clouds is not None:
                        g_pcs = point_clouds[idx_g]
                    else:
                        g_pcs = None
                    g_hids = [hand_ids[i] for i in valid_grasp_idx]
                    g_poses = [grasp_poses[i] for i in valid_grasp_idx]

                fm_loss = self._grasp_forward(g_ids, g_mask, g_pcs, g_hids, g_poses)
                lf_val = float(fm_loss.detach().item())
                self._last_loss_fm = lf_val
                self._loss_fm_sum += lf_val
                self._loss_fm_cnt += 1
                total_loss = (
                    self.lambda_grasp * fm_loss
                    if total_loss is None
                    else total_loss + self.lambda_grasp * fm_loss
                )

        return CausalLMOutputWithPast(loss=total_loss, logits=logits)

    # ------------------------------------------------------------------
    # inference: Euler ODE integration + optional physics vector-field guidance
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_grasp(
        self,
        input_ids,
        attention_mask,
        point_clouds,
        hand_ids,
        num_steps: int = 10,
        denormalize: bool = True,
        physics_guidance=None,
        guidance_scale: float = 0.0,
        guidance_steps: int = 1,
        world_transform_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        num_samples: int = 1,
    ):
        """Integrate predicted velocity field over ``num_steps`` Euler steps.

        When ``num_samples > 1``, draws ``K = num_samples`` parallel noise trajectories
        in a single batched DiT pass (reusing the LLM condition once!) and—if
        ``physics_guidance`` is provided—selects the lowest-energy on-manifold candidate.
        """
        q_query, context, context_mask = self._encode_condition(input_ids, attention_mask, point_clouds)
        b = q_query.shape[0]
        device = q_query.device
        dt = 1.0 / num_steps
        k_num = max(1, int(num_samples))

        results = []
        for i in range(b):
            hid = hand_ids[i]
            name = HAND_NAMES[hid]
            d = hand_dof(name)
            theta = torch.randn(k_num, d, device=device, dtype=torch.float32)
            qi = q_query[i:i + 1].expand(k_num, -1, -1)  # (K, Q, D)
            ctxi = context[i:i + 1].expand(k_num, -1, -1) if context is not None else None
            ctxmi = context_mask[i:i + 1].expand(k_num, -1) if context_mask is not None else None
            guid = physics_guidance[i] if isinstance(physics_guidance, (list, tuple)) else physics_guidance

            def _to_world(th_norm: torch.Tensor) -> torch.Tensor:
                th_raw = self.normalizer.denormalize(th_norm, hid)
                if world_transform_fn is not None:
                    th_raw = world_transform_fn(th_raw)
                return th_raw

            for step in range(num_steps):
                t_val = step * dt
                t = torch.full((k_num,), t_val, device=device, dtype=q_query.dtype)
                time_emb = self.time_embed(t)  # (K, D)
                a = self.hand_encoders[name](theta.to(q_query.dtype))  # (K, S, D)
                tokens = self.fm_backbone(qi, a, time_emb, context=ctxi, context_mask=ctxmi)  # (K, S, D)
                v = self.hand_decoders[name](tokens).float()  # (K, d) fp32 integration

                # Sec. 4.5 Eq. (3): inject physics guidance only in final guidance_steps
                if guid is not None and guidance_scale > 0.0 and step >= (num_steps - guidance_steps):
                    next_thetas = []
                    for kk in range(k_num):
                        th_k = theta[kk]
                        v_k = v[kk]
                        if getattr(guid, "guidance_mode", "paper") == "sota":
                            theta_clean = th_k + (1.0 - t_val) * v_k
                            grad_phy, _ = guid.compute_gradient(theta_clean, denorm_fn=_to_world)
                            g = grad_phy.float()
                            step_vec = torch.zeros_like(g)
                            t_norm = g[:3].norm()
                            if t_norm > 1e-6:
                                step_vec[:3] = g[:3] * (0.5 / t_norm).clamp(max=1.0)
                            r_norm = g[3:9].norm()
                            if r_norm > 1e-6:
                                step_vec[3:9] = g[3:9] * (0.2 / r_norm).clamp(max=1.0)
                            if g.shape[0] > 9:
                                j_norm = g[9:].norm()
                                if j_norm > 1e-6:
                                    step_vec[9:] = g[9:] * (1.0 / j_norm).clamp(max=1.0)
                            next_thetas.append(th_k + dt * v_k - (guidance_scale * dt) * step_vec)
                        else:
                            grad_phy, _ = guid.compute_gradient(th_k, denorm_fn=_to_world)
                            next_thetas.append(th_k + dt * v_k - (guidance_scale * dt) * grad_phy.float())
                    theta = torch.stack(next_thetas, dim=0)
                else:
                    theta = theta + dt * v

            # Select best candidate when K > 1 and physics_guidance is available
            if k_num > 1 and guid is not None:
                th_worlds = [_to_world(theta[kk]) for kk in range(k_num)]
                if getattr(guid, "guidance_mode", "paper") == "sota" and k_num >= 3:
                    # Adaptive Local-Density Mode Part-Preserving Filter:
                    # Measure each candidate's fingertip contact centroid in world frame, adapt
                    # cluster radius to physical object extent (1.5cm..4.0cm for 4cm..40cm objects),
                    # and pick the highest-density mode cluster (handles symmetric 2-handle objects
                    # without global medoid drift).
                    obj_pts_g = getattr(guid, "obj_pts", None)
                    if obj_pts_g is not None and obj_pts_g.numel() > 0:
                        obj_extent = float((obj_pts_g.max(dim=0).values - obj_pts_g.min(dim=0).values).max().item())
                        mode_r = float(min(0.040, max(0.015, 0.20 * obj_extent)))
                    else:
                        mode_r = 0.035

                    c_list = []
                    for th_w in th_worlds:
                        _, vc = guid.fk.forward(th_w)
                        c_list.append(vc.mean(dim=0))
                    c_stack = torch.stack(c_list, dim=0)  # (K, 3)
                    pair_d = torch.cdist(c_stack, c_stack)  # (K, K)
                    neighbors = (pair_d <= mode_r).sum(dim=1)  # (K,)
                    # Prefer densest mode; tie-break by tighter average distance
                    mode_score = neighbors.float() - 1e-3 * pair_d.mean(dim=1)
                    mode_idx = int(mode_score.argmax().item())
                    d_cons = pair_d[:, mode_idx]  # (K,)
                    mode_count = int(neighbors[mode_idx].item())
                    if mode_count >= 3:
                        min_keep = min(k_num, mode_count)
                    else:
                        min_keep = max(1, (k_num + 1) // 2)
                    sorted_idx = torch.argsort(d_cons)
                    keep_mask = torch.zeros(k_num, dtype=torch.bool, device=device)
                    keep_mask[sorted_idx[:min_keep]] = True
                    keep_mask |= (d_cons <= mode_r)

                    best_k = mode_idx
                    best_e = float("inf")
                    for kk in range(k_num):
                        if not bool(keep_mask[kk].item()):
                            continue
                        loss_k, _ = guid.compute_loss(th_worlds[kk])
                        e_val = float(loss_k.detach().item()) + 1.0 * float((d_cons[kk] ** 2).item())
                        if e_val < best_e:
                            best_e = e_val
                            best_k = kk
                else:
                    best_k = 0
                    best_e = float("inf")
                    for kk in range(k_num):
                        loss_k, _ = guid.compute_loss(th_worlds[kk])
                        e_val = float(loss_k.detach().item())
                        if e_val < best_e:
                            best_e = e_val
                            best_k = kk
                chosen = theta[best_k]
            else:
                chosen = theta[0]

            if denormalize:
                chosen = self.normalizer.denormalize(chosen, hid)
            results.append(chosen)
        return results


class GraspLLMLlamaModel(PointCloudLLMModel):
    config_class = GraspLLMConfig

    def embed_multimodal(
        self, input_ids: torch.LongTensor, point_clouds, return_point_features: bool = False
    ):
        """Replace point patch tokens with Point-BERT + adapter visual tokens."""
        inputs_embeds = self.embed_tokens(input_ids)
        cfg = self.point_backbone_config

        if point_clouds is None:
            return (inputs_embeds, None) if return_point_features else inputs_embeds

        pb_dtype = next(self.point_backbone.parameters()).dtype
        with torch.no_grad() if self.fix_pointnet else torch.enable_grad():
            if self.fix_pointnet:
                self.point_backbone.eval()
            if isinstance(point_clouds, list):
                raw_point_features = [self.point_backbone(pc.to(dtype=pb_dtype).unsqueeze(0))[0] for pc in point_clouds]
            else:
                raw_point_features = self.point_backbone(point_clouds.to(dtype=pb_dtype))

        if isinstance(point_clouds, list):
            point_features = [self.point_proj(pf) for pf in raw_point_features]
        else:
            point_features = self.point_proj(raw_point_features)

        new_embeds = []
        for i, (cur_ids, cur_embeds) in enumerate(zip(input_ids, inputs_embeds)):
            if (cur_ids == cfg["point_patch_token"]).sum() == 0:
                new_embeds.append(cur_embeds)
                continue
            cur_pf = point_features[i].to(cur_embeds.device, cur_embeds.dtype)
            num_patches = cur_pf.shape[0]
            if cfg.get('mm_use_point_start_end', False):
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


class GraspLLMLlamaForCausalLM(GraspHeadMixin, PointCloudLLMForCausalLM):
    config_class = GraspLLMConfig

    def __init__(self, config):
        # Avoid instantiating PointCloudLLMModel twice
        super(LlamaForCausalLM, self).__init__(config)
        self.model = GraspLLMLlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._init_grasp_head(config, config.hidden_size)
        self.post_init()
        self._reset_grasp_head_init()

    def _backbone_embed_multimodal(self, input_ids, point_clouds, return_point_features: bool = False):
        return self.get_model().embed_multimodal(
            input_ids, point_clouds, return_point_features=return_point_features
        )

    def _backbone_forward_embeds(self, inputs_embeds, attention_mask):
        model = self.get_model()
        outputs = super(PointCloudLLMModel, model).forward(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            return_dict=True,
        )
        return outputs[0]

    def _text_lm_forward(self, input_ids, attention_mask, point_clouds, labels):
        return super(GraspLLMLlamaForCausalLM, self).forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            point_clouds=point_clouds,
            labels=labels,
            return_dict=True,
        )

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


AutoConfig.register("graspllm", GraspLLMConfig)
AutoModelForCausalLM.register(GraspLLMConfig, GraspLLMLlamaForCausalLM)
