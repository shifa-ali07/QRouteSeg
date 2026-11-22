"""
LISA + InternVL3 replacement model.

Purpose
-------
This file replaces only the LLaVA/LLaMA backbone used by LISA with InternVL3.
SAM, the SAM mask decoder, QueryAwareMoD router, Vanilla-MoD router bank, and
SAM-image-encoder LoRA are kept compatible with your current files.

Important assumptions
---------------------
1. The tokenizer is InternVL3's tokenizer, with an extra [SEG] token added.
2. The text prompt contains [SEG] where a segmentation embedding is required.
3. The input image tensor given as images_clip is preprocessed for InternVL3
   or at least resized to InternVL3's vision size by this wrapper.
4. If your dataset still uses LLaVA's IMAGE_TOKEN_INDEX=-200, this wrapper can
   expand that placeholder to InternVL3 tokens:
       <img><IMG_CONTEXT>...<IMG_CONTEXT></img>

Recommended model:
    OpenGVLab/InternVL3-8B
or, for smaller tests:
    OpenGVLab/InternVL3-1B / OpenGVLab/InternVL3-2B
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from peft import LoraConfig, get_peft_model

from .segment_anything import build_sam_vit_h
from .query_aware_mod_router import (
    QueryAwareMoDRouter,
    make_query_mod_target,
    query_mod_loss_fn,
)
from .mod_lora_router import MoDRouterBank, parse_int_list
from .sam_lora import apply_sam_lora_to_image_encoder


# LLaVA-style image placeholder used by many LISA datasets.
IMAGE_TOKEN_INDEX = -200

# InternVL/InternVL3 visual token strings used by the official remote-code model.
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float, scale=1000, eps=1e-6):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    return loss.sum() / (num_masks + 1e-8)


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)


class LISAInternVL3ForCausalLM(nn.Module):
    """
    Drop-in LISA-style wrapper around InternVL3.

    It does the same conceptual job as your current LISAForCausalLM:
        InternVL3 hidden state at [SEG]
            -> text_hidden_fcs projection to 256-D
            -> SAM prompt encoder text_embeds
            -> SAM mask decoder

    It also sends the same projected [SEG] embedding to your query-aware/vanilla
    MoD SAM image encoder path.
    """

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        torch_dtype=None,
        low_cpu_mem_usage: bool = True,
        trust_remote_code: bool = True,
        use_flash_attn: bool = True,
        **kwargs,
    ):
        internvl = AutoModel.from_pretrained(
            pretrained_model_name_or_path,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
            trust_remote_code=trust_remote_code,
            use_flash_attn=use_flash_attn,
        )
        return cls(internvl=internvl, **kwargs)

    def __init__(
        self,
        internvl: nn.Module,
        train_mask_decoder: bool = True,
        out_dim: int = 256,
        ce_loss_weight: float = 1.0,
        dice_loss_weight: float = 0.5,
        bce_loss_weight: float = 2.0,
        seg_token_idx: Optional[int] = None,
        vision_pretrained: Optional[str] = None,
        use_query_mod: bool = False,
        query_mod_layers: str = "16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32",
        query_mod_router_layers: str = "16,24",
        query_mod_rates: str = "0.5,0.5",
        query_mod_loss_weight: float = 1.0,
        query_mod_hidden_dim: int = 256,
        query_mod_num_heads: int = 8,
        query_mod_dropout: float = 0.0,
        query_mod_context_mode: str = "all",
        query_mod_debug_tokens: bool = False,
        query_mod_debug_every: int = 50,
        query_mod_debug_all_ranks: bool = False,
        use_vanilla_mod: bool = False,
        vanilla_mod_layers: str = "17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32",
        vanilla_mod_capacity: float = 0.125,
        vanilla_mod_context_mode: str = "selected",
        vanilla_mod_gate_mode: str = "auto",
        vanilla_mod_conditioning: str = "none",
        vanilla_mod_hidden_dim: int = 0,
        vanilla_mod_dropout: float = 0.0,
        sam_lora_r: int = 8,
        sam_lora_alpha: int = 16,
        sam_lora_dropout: float = 0.05,
        sam_lora_layers: str = "",
        sam_lora_target_modules: str = "attn.qkv,attn.proj,mlp.lin1,mlp.lin2",
        **kwargs,
    ):
        super().__init__()

        self.internvl = internvl
        self.config = internvl.config
        self.seg_token_idx = seg_token_idx

        self.ce_loss_weight = ce_loss_weight
        self.dice_loss_weight = dice_loss_weight
        self.bce_loss_weight = bce_loss_weight
        self.query_mod_loss_weight = query_mod_loss_weight

        # Keep a config namespace compatible with your current training/eval helpers.
        self.config.train_mask_decoder = train_mask_decoder
        self.config.out_dim = out_dim
        self.config.use_query_mod = use_query_mod
        self.config.query_mod_layers = query_mod_layers
        self.config.query_mod_router_layers = query_mod_router_layers
        self.config.query_mod_rates = query_mod_rates
        self.config.query_mod_loss_weight = query_mod_loss_weight
        self.config.query_mod_hidden_dim = query_mod_hidden_dim
        self.config.query_mod_num_heads = query_mod_num_heads
        self.config.query_mod_dropout = query_mod_dropout
        self.config.query_mod_context_mode = query_mod_context_mode
        self.config.query_mod_debug_tokens = query_mod_debug_tokens
        self.config.query_mod_debug_every = query_mod_debug_every
        self.config.query_mod_debug_all_ranks = query_mod_debug_all_ranks
        self.config.use_vanilla_mod = use_vanilla_mod
        self.config.vanilla_mod_layers = vanilla_mod_layers
        self.config.vanilla_mod_capacity = vanilla_mod_capacity
        self.config.vanilla_mod_context_mode = vanilla_mod_context_mode
        self.config.vanilla_mod_gate_mode = vanilla_mod_gate_mode
        self.config.vanilla_mod_conditioning = vanilla_mod_conditioning
        self.config.vanilla_mod_hidden_dim = vanilla_mod_hidden_dim
        self.config.vanilla_mod_dropout = vanilla_mod_dropout
        self.config.sam_lora_r = sam_lora_r
        self.config.sam_lora_alpha = sam_lora_alpha
        self.config.sam_lora_dropout = sam_lora_dropout
        self.config.sam_lora_layers = sam_lora_layers if len(str(sam_lora_layers).strip()) > 0 else vanilla_mod_layers
        self.config.sam_lora_target_modules = sam_lora_target_modules

        # InternVL3 language hidden size. Official InternVL3 stores it here.
        llm_hidden_size = getattr(self.config.llm_config, "hidden_size", None)
        if llm_hidden_size is None:
            llm_hidden_size = getattr(self.internvl.language_model.config, "hidden_size")

        # SAM prompt dimension projection: InternVL3 hidden -> SAM prompt embedding.
        self.text_hidden_fcs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(llm_hidden_size, llm_hidden_size),
                nn.ReLU(inplace=True),
                nn.Linear(llm_hidden_size, out_dim),
                nn.Dropout(0.0),
            )
        ])

        self.vision_pretrained = vision_pretrained
        self.initialize_lisa_modules(self.config)

        # Token IDs are set later with set_tokenizer(tokenizer), after [SEG] is added.
        self.img_start_token_id = None
        self.img_end_token_id = None
        self.img_context_token_id = getattr(self.internvl, "img_context_token_id", None)
        self.image_placeholder_token_id = None

    # ------------------------------------------------------------------
    # Compatibility helpers for your train_ds.py
    # ------------------------------------------------------------------
    def get_model(self):
        return self

    def initialize_vision_modules(self, *args, **kwargs):
        # LLaVA-specific no-op kept so old train scripts do not crash.
        return None

    def get_vision_tower(self):
        # Return InternVL3's own vision model for optional freezing.
        return getattr(self.internvl, "vision_model", None)

    @property
    def mm_projector(self):
        # InternVL3 uses mlp1 as ViT->LLM projector.
        return getattr(self.internvl, "mlp1", nn.Identity())

    def enable_input_require_grads(self):
        if hasattr(self.internvl, "enable_input_require_grads"):
            return self.internvl.enable_input_require_grads()
        emb = self.internvl.language_model.get_input_embeddings()
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        emb.register_forward_hook(make_inputs_require_grad)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        if hasattr(self.internvl, "gradient_checkpointing_enable"):
            try:
                return self.internvl.gradient_checkpointing_enable(*args, **kwargs)
            except TypeError:
                return self.internvl.gradient_checkpointing_enable()
        if hasattr(self.internvl.language_model, "gradient_checkpointing_enable"):
            try:
                return self.internvl.language_model.gradient_checkpointing_enable(*args, **kwargs)
            except TypeError:
                return self.internvl.language_model.gradient_checkpointing_enable()

    def resize_token_embeddings(self, new_num_tokens: int):
        # InternVL3 delegates token embeddings to language_model.
        out = self.internvl.language_model.resize_token_embeddings(new_num_tokens)
        if hasattr(self.config, "llm_config"):
            self.config.llm_config.vocab_size = new_num_tokens
        if hasattr(self.internvl.language_model.config, "vocab_size"):
            self.internvl.language_model.config.vocab_size = new_num_tokens
        return out

    def set_tokenizer(self, tokenizer):
        """Call this once after adding [SEG] and resizing embeddings."""
        self.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
        self.img_end_token_id = tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.internvl.img_context_token_id = self.img_context_token_id
        try:
            self.image_placeholder_token_id = tokenizer.convert_tokens_to_ids("<image>")
        except Exception:
            self.image_placeholder_token_id = None

    def apply_internvl_lora(
        self,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
        target_modules: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    ):
        """
        Apply PEFT LoRA to InternVL3's language model only.
        This keeps InternVL3 vision tower and projector frozen unless you unfreeze them manually.
        """
        if r <= 0:
            return
        targets = [x.strip() for x in str(target_modules).split(",") if x.strip()]
        lora_config = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=targets,
            lora_dropout=dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.internvl.language_model = get_peft_model(self.internvl.language_model, lora_config)
        try:
            self.internvl.language_model.print_trainable_parameters()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # LISA/SAM modules
    # ------------------------------------------------------------------
    def initialize_lisa_modules(self, config):
        self.visual_model = build_sam_vit_h(self.vision_pretrained)
        for p in self.visual_model.parameters():
            p.requires_grad = False

        if getattr(config, "train_mask_decoder", True):
            self.visual_model.mask_decoder.train()
            for p in self.visual_model.mask_decoder.parameters():
                p.requires_grad = True

        for p in self.text_hidden_fcs.parameters():
            p.requires_grad = True

        self.use_query_mod = getattr(config, "use_query_mod", False)
        self.use_vanilla_mod = getattr(config, "use_vanilla_mod", False)
        if self.use_query_mod and self.use_vanilla_mod:
            raise ValueError("Enable either query-aware MoD or vanilla MoD, not both.")

        out_dim = getattr(config, "out_dim", 256)
        img_dim = getattr(self.visual_model.image_encoder, "embed_dim", 1280)

        if self.use_query_mod:
            self.query_mod_router = QueryAwareMoDRouter(
                img_dim=img_dim,
                seg_dim=out_dim,
                hidden_dim=getattr(config, "query_mod_hidden_dim", 256),
                num_heads=getattr(config, "query_mod_num_heads", 8),
                dropout=getattr(config, "query_mod_dropout", 0.0),
            )
            for p in self.query_mod_router.parameters():
                p.requires_grad = True
        else:
            self.query_mod_router = None

        if self.use_vanilla_mod:
            mod_layers = parse_int_list(getattr(config, "vanilla_mod_layers"))
            self.vanilla_mod_router = MoDRouterBank(
                layers=mod_layers,
                img_dim=img_dim,
                seg_dim=out_dim,
                conditioning=getattr(config, "vanilla_mod_conditioning", "none"),
                hidden_dim=getattr(config, "vanilla_mod_hidden_dim", 0),
                dropout=getattr(config, "vanilla_mod_dropout", 0.0),
            )
            for p in self.vanilla_mod_router.parameters():
                p.requires_grad = True

            self.sam_lora_patched_modules = apply_sam_lora_to_image_encoder(
                self.visual_model.image_encoder,
                layers=getattr(config, "sam_lora_layers", getattr(config, "vanilla_mod_layers", "")),
                r=getattr(config, "sam_lora_r", 8),
                alpha=getattr(config, "sam_lora_alpha", 16),
                dropout=getattr(config, "sam_lora_dropout", 0.05),
                target_modules=getattr(config, "sam_lora_target_modules", "attn.qkv,attn.proj,mlp.lin1,mlp.lin2").split(","),
            )
        else:
            self.vanilla_mod_router = None
            self.sam_lora_patched_modules = []

    # ------------------------------------------------------------------
    # Input preparation for InternVL3
    # ------------------------------------------------------------------
    def _vision_image_size(self) -> int:
        cfg = self.config
        return int(getattr(cfg, "force_image_size", None) or getattr(cfg.vision_config, "image_size", 448))

    def _prepare_pixel_values_for_internvl(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Minimal safety resize. Best practice: preprocess with InternVL3 processor/dynamic_preprocess in dataset.
        target = self._vision_image_size()
        if pixel_values.shape[-1] != target or pixel_values.shape[-2] != target:
            pixel_values = F.interpolate(pixel_values, size=(target, target), mode="bilinear", align_corners=False)
        return pixel_values

    def _expand_llava_image_placeholders(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        labels: Optional[torch.LongTensor],
        num_patches_per_sample: int = 1,
    ):
        """
        Converts rows containing IMAGE_TOKEN_INDEX=-200 or literal <image> token into InternVL3 image tokens.
        """
        if self.img_context_token_id is None:
            raise RuntimeError("Call model.set_tokenizer(tokenizer) before training/inference.")

        num_image_token = int(getattr(self.internvl, "num_image_token", 256)) * int(num_patches_per_sample)
        image_tokens = [self.img_start_token_id] + [self.img_context_token_id] * num_image_token + [self.img_end_token_id]

        new_ids, new_masks, new_labels = [], [], []
        B = input_ids.shape[0]
        for b in range(B):
            row_ids = input_ids[b].tolist()
            row_mask = attention_mask[b].tolist() if attention_mask is not None else [1] * len(row_ids)
            row_labels = labels[b].tolist() if labels is not None else None

            out_ids, out_mask, out_labels = [], [], []
            for j, tok in enumerate(row_ids):
                is_llava_placeholder = (tok == IMAGE_TOKEN_INDEX)
                is_literal_image = (
                    self.image_placeholder_token_id is not None
                    and tok == self.image_placeholder_token_id
                )
                if is_llava_placeholder or is_literal_image:
                    out_ids.extend(image_tokens)
                    out_mask.extend([1] * len(image_tokens))
                    if row_labels is not None:
                        out_labels.extend([-100] * len(image_tokens))
                else:
                    if tok < 0:
                        # Unknown negative special token: ignore it safely.
                        continue
                    out_ids.append(tok)
                    out_mask.append(row_mask[j])
                    if row_labels is not None:
                        out_labels.append(row_labels[j])

            new_ids.append(torch.tensor(out_ids, dtype=torch.long, device=input_ids.device))
            new_masks.append(torch.tensor(out_mask, dtype=torch.long, device=input_ids.device))
            if labels is not None:
                new_labels.append(torch.tensor(out_labels, dtype=torch.long, device=input_ids.device))

        pad_id = int(getattr(self.config, "pad_token_id", 0) or 0)
        max_len = max(x.numel() for x in new_ids)

        def pad_1d(x, pad_value):
            if x.numel() == max_len:
                return x
            return F.pad(x, (0, max_len - x.numel()), value=pad_value)

        input_ids = torch.stack([pad_1d(x, pad_id) for x in new_ids], dim=0)
        attention_mask = torch.stack([pad_1d(x, 0) for x in new_masks], dim=0)
        if labels is not None:
            labels = torch.stack([pad_1d(x, -100) for x in new_labels], dim=0)
        return input_ids, attention_mask, labels

    def _prepare_internvl_batch(self, images_clip, input_ids, attention_masks, labels=None):
        pixel_values = self._prepare_pixel_values_for_internvl(images_clip)

        needs_expand = (input_ids == IMAGE_TOKEN_INDEX).any().item()
        if self.img_context_token_id is not None:
            has_context = (input_ids == self.img_context_token_id).any().item()
        else:
            has_context = False
        if self.image_placeholder_token_id is not None:
            needs_expand = needs_expand or (input_ids == self.image_placeholder_token_id).any().item()

        if needs_expand and not has_context:
            input_ids, attention_masks, labels = self._expand_llava_image_placeholders(
                input_ids=input_ids,
                attention_mask=attention_masks,
                labels=labels,
                num_patches_per_sample=1,
            )

        # Official InternVL3 forward expects image_flags with shape [B, 1].
        image_flags = torch.ones((pixel_values.shape[0], 1), dtype=torch.long, device=pixel_values.device)
        return pixel_values, input_ids, attention_masks, labels, image_flags

    def _internvl_forward(self, images_clip, input_ids, attention_masks, labels=None):
        pixel_values, input_ids, attention_masks, labels, image_flags = self._prepare_internvl_batch(
            images_clip=images_clip,
            input_ids=input_ids,
            attention_masks=attention_masks,
            labels=labels,
        )
        return self.internvl(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_masks,
            image_flags=image_flags,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        ), input_ids, attention_masks, labels

    # ------------------------------------------------------------------
    # Query/MoD image embeddings
    # ------------------------------------------------------------------
    def _parse_query_mod_layers_and_rates(self):
        mod_layers = parse_int_list(getattr(self.config, "query_mod_layers", ""))
        router_layers = parse_int_list(getattr(self.config, "query_mod_router_layers", ""))
        rates_raw = getattr(self.config, "query_mod_rates", "0.5")
        rates = [float(x.strip()) for x in str(rates_raw).split(",") if x.strip()]
        if len(rates) == 1 and len(router_layers) > 1:
            rates = rates * len(router_layers)
        assert len(router_layers) == len(rates), f"router_layers/rates mismatch: {router_layers} vs {rates}"
        return tuple(mod_layers), tuple(router_layers), {int(k): float(v) for k, v in zip(router_layers, rates)}

    def _aggregate_seg_embedding_for_image(self, emb):
        if emb is None:
            return None
        if isinstance(emb, (list, tuple)):
            if len(emb) == 0:
                return None
            emb = torch.stack([x.mean(dim=0) if x.dim() == 2 else x for x in emb], dim=0).mean(dim=0, keepdim=True)
        if emb.numel() == 0:
            return None
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        if emb.dim() == 2:
            return emb.mean(dim=0, keepdim=True)
        return emb.reshape(-1, emb.shape[-1]).mean(dim=0, keepdim=True)

    def get_visual_embs(self, pixel_values, query_mod_guidance_embeddings=None, return_query_mod: bool = False):
        image_embeddings_list = []
        all_query_mod_outputs = []

        use_query_mod = self.use_query_mod and self.query_mod_router is not None and query_mod_guidance_embeddings is not None
        use_vanilla_mod = self.use_vanilla_mod and self.vanilla_mod_router is not None
        if use_query_mod and use_vanilla_mod:
            raise ValueError("Enable either query-aware MoD or vanilla MoD, not both.")

        query_mod_layers = query_mod_router_layers = query_mod_rates = None
        if use_query_mod:
            query_mod_layers, query_mod_router_layers, query_mod_rates = self._parse_query_mod_layers_and_rates()

        vanilla_mod_layers = None
        if use_vanilla_mod:
            vanilla_mod_layers = tuple(parse_int_list(getattr(self.config, "vanilla_mod_layers")))

        for i in range(pixel_values.shape[0]):
            if use_vanilla_mod:
                mod_query_token = None
                if getattr(self.config, "vanilla_mod_conditioning", "none") != "none" and query_mod_guidance_embeddings is not None:
                    mod_query_token = self._aggregate_seg_embedding_for_image(query_mod_guidance_embeddings[i])
                    if mod_query_token is None:
                        mod_query_token = torch.zeros(1, int(getattr(self.config, "out_dim", 256)), device=pixel_values.device, dtype=pixel_values.dtype)
                    else:
                        mod_query_token = mod_query_token.to(device=pixel_values.device, dtype=pixel_values.dtype)

                image_embeddings_i, outputs_i = self.visual_model.image_encoder(
                    pixel_values[i].unsqueeze(0),
                    use_vanilla_mod=True,
                    vanilla_mod_router=self.vanilla_mod_router,
                    vanilla_mod_layers=vanilla_mod_layers,
                    vanilla_mod_capacity=getattr(self.config, "vanilla_mod_capacity", 0.125),
                    vanilla_mod_context_mode=getattr(self.config, "vanilla_mod_context_mode", "selected"),
                    vanilla_mod_gate_mode=getattr(self.config, "vanilla_mod_gate_mode", "auto"),
                    vanilla_mod_query_token=mod_query_token,
                    return_query_mod=True,
                )
                for item in outputs_i:
                    item["image_index"] = i
                all_query_mod_outputs.extend(outputs_i)
                image_embeddings_list.append(image_embeddings_i)
                continue

            if use_query_mod:
                seg_guidance = self._aggregate_seg_embedding_for_image(query_mod_guidance_embeddings[i])
                if seg_guidance is not None:
                    seg_guidance = seg_guidance.to(device=pixel_values.device, dtype=pixel_values.dtype)
                    image_embeddings_i, outputs_i = self.visual_model.image_encoder(
                        pixel_values[i].unsqueeze(0),
                        query_mod_token=seg_guidance,
                        query_mod_router=self.query_mod_router,
                        query_mod_layers=query_mod_layers,
                        query_mod_router_layers=query_mod_router_layers,
                        query_mod_rates=query_mod_rates,
                        query_mod_context_mode=getattr(self.config, "query_mod_context_mode", "all"),
                        query_mod_debug_tokens=getattr(self.config, "query_mod_debug_tokens", False),
                        query_mod_debug_every=getattr(self.config, "query_mod_debug_every", 50),
                        query_mod_debug_all_ranks=getattr(self.config, "query_mod_debug_all_ranks", False),
                        return_query_mod=True,
                    )
                    for item in outputs_i:
                        item["image_index"] = i
                    all_query_mod_outputs.extend(outputs_i)
                    image_embeddings_list.append(image_embeddings_i)
                    continue

            with torch.no_grad():
                image_embeddings_i = self.visual_model.image_encoder(pixel_values[i].unsqueeze(0))
            image_embeddings_list.append(image_embeddings_i)

        image_embeddings = torch.cat(image_embeddings_list, 0)
        if return_query_mod:
            return image_embeddings, all_query_mod_outputs
        return image_embeddings

    def compute_query_mod_loss(self, query_mod_outputs, masks_list):
        if not query_mod_outputs:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        total_loss, count = None, 0
        for item in query_mod_outputs:
            if not bool(item.get("router_called", True)):
                continue
            image_index = item["image_index"]
            if image_index >= len(masks_list):
                continue
            gt_masks_i = masks_list[image_index]
            if gt_masks_i is None or gt_masks_i.numel() == 0:
                continue
            patch_target = make_query_mod_target(gt_masks_i, item["grid_size"])
            if patch_target is None:
                continue
            patch_target = patch_target.to(device=item["scores"].device, dtype=item["scores"].dtype)
            loss_i = query_mod_loss_fn(item["scores"], patch_target)
            total_loss = loss_i if total_loss is None else total_loss + loss_i
            count += 1
        if count == 0:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return total_loss / count

    # ------------------------------------------------------------------
    # Main forward
    # ------------------------------------------------------------------
    def forward(self, **kwargs):
        return self.model_forward(**kwargs)

    def model_forward(
        self,
        images: torch.FloatTensor,
        images_clip: torch.FloatTensor,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor,
        attention_masks: torch.LongTensor,
        offset: torch.LongTensor,
        masks_list: List[torch.FloatTensor],
        label_list: List[torch.Tensor],
        resize_list: List[tuple],
        inference: bool = False,
        **kwargs,
    ):
        # Expand one image per conversation row, same as original LISA.
        if inference:
            assert images_clip.shape[0] == 1
            images_clip_for_llm = images_clip.expand(input_ids.shape[0], -1, -1, -1).contiguous()
        else:
            images_clip_list = []
            for i in range(len(offset) - 1):
                start_i, end_i = offset[i], offset[i + 1]
                images_clip_i = images_clip[i].unsqueeze(0).expand(end_i - start_i, -1, -1, -1).contiguous()
                images_clip_list.append(images_clip_i)
            images_clip_for_llm = torch.cat(images_clip_list, dim=0)

        output, used_input_ids, used_attention_masks, used_labels = self._internvl_forward(
            images_clip=images_clip_for_llm,
            input_ids=input_ids,
            attention_masks=attention_masks,
            labels=None if inference else labels,
        )

        output_hidden_states = output.hidden_states
        last_llm_hidden = output_hidden_states[-1]
        projected_hidden = self.text_hidden_fcs[0](last_llm_hidden)

        if self.seg_token_idx is None:
            raise RuntimeError("seg_token_idx is None. Add [SEG] to tokenizer and pass seg_token_idx in model_args.")
        seg_token_mask = used_input_ids == self.seg_token_idx
        pred_embeddings_flat = projected_hidden[seg_token_mask]
        seg_token_counts = seg_token_mask.int().sum(-1)

        seg_token_offset = seg_token_counts.cumsum(-1)
        seg_token_offset = torch.cat([
            torch.zeros(1, device=input_ids.device, dtype=torch.long),
            seg_token_offset,
        ], dim=0)
        seg_token_offset = seg_token_offset[offset]

        pred_embeddings = []
        for i in range(len(seg_token_offset) - 1):
            start_i, end_i = seg_token_offset[i], seg_token_offset[i + 1]
            pred_embeddings.append(pred_embeddings_flat[start_i:end_i])

        image_embeddings, query_mod_outputs = self.get_visual_embs(
            images,
            query_mod_guidance_embeddings=pred_embeddings,
            return_query_mod=True,
        )

        pred_masks = []
        for i in range(len(pred_embeddings)):
            if pred_embeddings[i].numel() == 0:
                # Avoid crashing on VQA-only samples with no [SEG].
                pred_masks.append(torch.empty(0, *label_list[i].shape, device=images.device))
                continue
            sparse_embeddings, dense_embeddings = self.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=pred_embeddings[i].unsqueeze(1),
            )
            sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
            low_res_masks, _ = self.visual_model.mask_decoder(
                image_embeddings=image_embeddings[i].unsqueeze(0),
                image_pe=self.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            pred_mask = self.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )
            pred_masks.append(pred_mask[:, 0])

        gt_masks = masks_list
        if inference:
            return {"pred_masks": pred_masks, "gt_masks": gt_masks, "query_mod_outputs": query_mod_outputs}

        if output.loss is None or float(self.ce_loss_weight) <= 0:
            ce_loss = torch.tensor(0.0, device=images.device)
        else:
            raw_ce_loss = output.loss
            if not torch.isfinite(raw_ce_loss.detach()).all():
                print("[WARNING] Non-finite CE loss detected; setting CE loss to 0 for this batch.", flush=True)
                ce_loss = torch.tensor(0.0, device=images.device)
            else:
                ce_loss = raw_ce_loss * self.ce_loss_weight

        mask_bce_loss, mask_dice_loss, num_masks = 0.0, 0.0, 0
        for batch_idx in range(len(pred_masks)):
            gt_mask = gt_masks[batch_idx]
            pred_mask = pred_masks[batch_idx]
            if gt_mask is None or gt_mask.numel() == 0 or pred_mask.numel() == 0:
                continue
            assert gt_mask.shape[0] == pred_mask.shape[0], f"gt_mask.shape={gt_mask.shape}, pred_mask.shape={pred_mask.shape}"
            mask_bce_loss = mask_bce_loss + sigmoid_ce_loss(pred_mask, gt_mask, gt_mask.shape[0]) * gt_mask.shape[0]
            mask_dice_loss = mask_dice_loss + dice_loss(pred_mask, gt_mask, gt_mask.shape[0]) * gt_mask.shape[0]
            num_masks += gt_mask.shape[0]

        if num_masks > 0:
            mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
            mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        else:
            mask_bce_loss = torch.tensor(0.0, device=images.device)
            mask_dice_loss = torch.tensor(0.0, device=images.device)
        mask_loss = mask_bce_loss + mask_dice_loss

        if self.use_query_mod:
            query_mod_loss = self.compute_query_mod_loss(query_mod_outputs, gt_masks)
            loss = ce_loss + mask_loss + self.query_mod_loss_weight * query_mod_loss
        else:
            # Vanilla MoD has no GT-mask auxiliary routing loss.
            query_mod_loss = torch.tensor(0.0, device=images.device)
            loss = ce_loss + mask_loss

        return {
            "loss": loss,
            "ce_loss": ce_loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
            "query_mod_loss": query_mod_loss,
            "query_mod_outputs": query_mod_outputs,
            "pred_masks": pred_masks,
            "gt_masks": gt_masks,
        }

    @torch.no_grad()
    def evaluate(
        self,
        images_clip,
        images,
        input_ids,
        resize_list,
        original_size_list,
        max_new_tokens=32,
        tokenizer=None,
        return_query_mod: bool = False,
    ):
        # InternVL3 generation first.
        pixel_values, used_input_ids, used_attention_mask, _, image_flags = self._prepare_internvl_batch(
            images_clip=images_clip,
            input_ids=input_ids,
            attention_masks=torch.ones_like(input_ids),
            labels=None,
        )
        gen_ids = self.internvl.generate(
            pixel_values=pixel_values,
            input_ids=used_input_ids,
            attention_mask=used_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )

        # Run a second forward over generated ids to obtain hidden states at generated [SEG].
        output, full_ids, _, _ = self._internvl_forward(
            images_clip=images_clip.expand(gen_ids.shape[0], -1, -1, -1).contiguous() if images_clip.shape[0] == 1 else images_clip,
            input_ids=gen_ids,
            attention_masks=torch.ones_like(gen_ids),
            labels=None,
        )
        projected_hidden = self.text_hidden_fcs[0](output.hidden_states[-1])
        seg_token_mask = full_ids == self.seg_token_idx
        pred_embeddings_flat = projected_hidden[seg_token_mask]
        seg_token_counts = seg_token_mask.int().sum(-1)
        seg_token_offset = torch.cat([
            torch.zeros(1, device=gen_ids.device, dtype=torch.long),
            seg_token_counts.cumsum(-1),
        ], dim=0)
        pred_embeddings = [pred_embeddings_flat[seg_token_offset[i]:seg_token_offset[i+1]] for i in range(len(seg_token_offset)-1)]

        image_embeddings, query_mod_outputs = self.get_visual_embs(images, pred_embeddings, return_query_mod=True)
        pred_masks = []
        for i in range(len(pred_embeddings)):
            if pred_embeddings[i].numel() == 0:
                pred_masks.append(torch.empty(0, *original_size_list[i], device=images.device))
                continue
            sparse_embeddings, dense_embeddings = self.visual_model.prompt_encoder(
                points=None, boxes=None, masks=None, text_embeds=pred_embeddings[i].unsqueeze(1)
            )
            sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
            low_res_masks, _ = self.visual_model.mask_decoder(
                image_embeddings=image_embeddings[i].unsqueeze(0),
                image_pe=self.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            pred_mask = self.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=original_size_list[i],
            )
            pred_masks.append(pred_mask[:, 0])

        if return_query_mod:
            return gen_ids, pred_masks, query_mod_outputs
        return gen_ids, pred_masks


# Backward-compatible alias so your train script can still import LISAForCausalLM.
LISAForCausalLM = LISAInternVL3ForCausalLM
