#!/usr/bin/env python3
import argparse
import os
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import transformers
from PIL import Image

from model.LISA_internvl3_mod_lora import LISAForCausalLM
from model.llava import conversation as conversation_lib
from utils.dataset import ValDataset, collate_fn
from utils.utils import dict_to_cuda


def get_runtime_rank_info():
    """
    torchrun-friendly rank helper.
    We do not need DDP because this is inference only.
    Each process loads the model on its own GPU and processes a dataset shard.
    """
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    return rank, local_rank, world_size, device


IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


def parse_float_list(s):
    if s is None or len(str(s).strip()) == 0:
        return []
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def rate_key(rate):
    s = f"{float(rate):.3f}"
    return s.rstrip("0").rstrip(".")


def set_model_vanilla_mod_capacity(model, capacity):
    cap = max(0.0, min(1.0, float(capacity)))
    changed = 0

    root = model.module if hasattr(model, "module") else model

    if hasattr(root, "modules"):
        for module in root.modules():
            cfg = getattr(module, "config", None)
            if cfg is not None and hasattr(cfg, "vanilla_mod_capacity"):
                cfg.vanilla_mod_capacity = cap
                changed += 1

            inner_model = getattr(module, "model", None)
            if inner_model is not None:
                inner_cfg = getattr(inner_model, "config", None)
                if inner_cfg is not None and hasattr(inner_cfg, "vanilla_mod_capacity"):
                    inner_cfg.vanilla_mod_capacity = cap
                    changed += 1

    return changed


def resolve_deepspeed_model_state(ckpt_dir):
    """
    Supports:
      /path/to/ckpt_model
      /path/to/ckpt_model/global_step1000
      /path/to/mp_rank_00_model_states.pt
    """
    p = Path(ckpt_dir)

    if p.is_file():
        return p

    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

    latest_file = p / "latest"
    if latest_file.exists():
        tag = latest_file.read_text().strip()
        candidate = p / tag / "mp_rank_00_model_states.pt"
        if candidate.exists():
            return candidate

    direct = p / "mp_rank_00_model_states.pt"
    if direct.exists():
        return direct

    global_steps = []
    for child in p.iterdir():
        if child.is_dir() and child.name.startswith("global_step"):
            m = re.search(r"global_step(\d+)", child.name)
            if m:
                global_steps.append((int(m.group(1)), child))

    if global_steps:
        global_steps = sorted(global_steps, key=lambda x: x[0], reverse=True)
        candidate = global_steps[0][1] / "mp_rank_00_model_states.pt"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find mp_rank_00_model_states.pt under checkpoint path: {p}"
    )


def load_deepspeed_zero0_checkpoint(model, ckpt_dir, strict=False):
    ckpt_file = resolve_deepspeed_model_state(ckpt_dir)
    print(f"[CKPT] Loading model state from: {ckpt_file}", flush=True)

    ckpt = torch.load(str(ckpt_file), map_location="cpu")

    if isinstance(ckpt, dict) and "module" in ckpt:
        state_dict = ckpt["module"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=strict)

    print(f"[CKPT] Loaded with strict={strict}", flush=True)
    print(f"[CKPT] Missing keys: {len(missing)}", flush=True)
    print(f"[CKPT] Unexpected keys: {len(unexpected)}", flush=True)

    if len(missing) > 0:
        print("[CKPT] Missing key samples:", flush=True)
        for k in missing[:20]:
            print("  ", k, flush=True)

    if len(unexpected) > 0:
        print("[CKPT] Unexpected key samples:", flush=True)
        for k in unexpected[:20]:
            print("  ", k, flush=True)


def tensor_to_pil_fallback(image_tensor, target_hw=None):
    """
    Fallback visualization if image_paths are not available.
    Tries SAM de-normalization first.
    """
    x = image_tensor.detach().float().cpu()

    if x.dim() == 4:
        x = x[0]

    x = x[:3]

    # SAM pixel mean/std.
    mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)

    # If it looks normalized, de-normalize.
    if x.min() < -0.5 or x.max() < 10:
        x = x * std + mean

    x = x.clamp(0, 255).byte()
    arr = x.permute(1, 2, 0).numpy()

    img = Image.fromarray(arr)

    if target_hw is not None:
        h, w = target_hw
        img = img.resize((w, h), Image.BILINEAR)

    return img.convert("RGB")


def load_base_image(input_dict_cpu, sample_idx, target_hw):
    """
    Prefer original image path from dataset/collate output.
    Fallback to SAM input tensor if path is missing.
    """
    image_paths = input_dict_cpu.get("image_paths", None)

    if image_paths is not None and len(image_paths) > sample_idx:
        path = image_paths[sample_idx]
        if path is not None and os.path.exists(path):
            img = Image.open(path).convert("RGB")
            h, w = target_hw
            if img.size != (w, h):
                img = img.resize((w, h), Image.BILINEAR)
            return img

    return tensor_to_pil_fallback(
        input_dict_cpu["images"][sample_idx],
        target_hw=target_hw,
    )


def save_mask_and_overlay(
    base_img,
    mask_bool,
    mask_path,
    overlay_path,
    alpha=0.55,
):
    mask_u8 = (mask_bool.astype(np.uint8) * 255)
    Image.fromarray(mask_u8).save(mask_path)

    base = np.array(base_img.convert("RGB")).astype(np.float32)
    overlay = base.copy()

    # Red overlay for predicted mask.
    color = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(overlay_path)


def save_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(text))


def build_model_and_tokenizer(args):
    if hasattr(conversation_lib, "conv_templates") and args.conv_type in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]
        conv = conversation_lib.default_conversation
        print(
            f"[Conversation] conv_type={args.conv_type}, "
            f"roles={conv.roles}, sep={repr(conv.sep)}, sep2={repr(getattr(conv, 'sep2', None))}",
            flush=True,
        )
    else:
        raise ValueError(f"Unknown conv_type: {args.conv_type}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token if tokenizer.unk_token is not None else tokenizer.eos_token

    tokenizer.add_tokens("[SEG]", special_tokens=False)
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    maybe_new = []
    for tok in [IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN]:
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            maybe_new.append(tok)

    if maybe_new:
        tokenizer.add_tokens(maybe_new, special_tokens=True)

    model_args = {
        "train_mask_decoder": True,
        "out_dim": args.out_dim,
        "ce_loss_weight": 1.0,
        "dice_loss_weight": 0.5,
        "bce_loss_weight": 2.0,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_query_mod": False,
        "use_vanilla_mod": args.use_vanilla_mod,
        "vanilla_mod_layers": args.vanilla_mod_layers,
        "vanilla_mod_capacity": args.vanilla_mod_capacity,
        "vanilla_mod_context_mode": args.vanilla_mod_context_mode,
        "vanilla_mod_conditioning": args.vanilla_mod_conditioning,
        "vanilla_mod_hidden_dim": args.vanilla_mod_hidden_dim,
        "vanilla_mod_dropout": args.vanilla_mod_dropout,
        "sam_lora_r": args.sam_lora_r,
        "sam_lora_alpha": args.sam_lora_alpha,
        "sam_lora_dropout": args.sam_lora_dropout,
        "sam_lora_layers": args.sam_lora_layers if len(args.sam_lora_layers.strip()) > 0 else args.vanilla_mod_layers,
        "sam_lora_target_modules": args.sam_lora_target_modules,
    }

    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.float16

    print("[Model] Loading InternVL3 + LISA + SAM MoD model...", flush=True)

    model = LISAForCausalLM.from_pretrained(
        args.version,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        use_flash_attn=True,
        **model_args,
    )

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.resize_token_embeddings(len(tokenizer))
    model.set_tokenizer(tokenizer)

    if args.lora_r > 0:
        print("[Model] Applying InternVL3 language LoRA before checkpoint load...", flush=True)
        model.apply_internvl_lora(
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
        )

    load_deepspeed_zero0_checkpoint(model, args.ckpt_dir, strict=False)

    rank, local_rank, world_size, device = get_runtime_rank_info()
    print(
        f"[Runtime] rank={rank}, local_rank={local_rank}, world_size={world_size}, device={device}",
        flush=True,
    )

    model.to(device=device)

    if args.precision in ["bf16", "fp16"]:
        model.to(dtype=torch_dtype)

    model.eval()

    print(f"[Model] Ready on device={device}, dtype={torch_dtype}", flush=True)
    print(f"[Tokenizer] seg_token_idx={args.seg_token_idx}", flush=True)

    return model, tokenizer, device, torch_dtype


@torch.no_grad()
def run_one_capacity(args, model, tokenizer, device, torch_dtype, capacity):
    changed = set_model_vanilla_mod_capacity(model, capacity)
    model.config.vanilla_mod_capacity = float(capacity)

    cap_name = f"cap_{rate_key(capacity)}"
    out_dir = Path(args.output_dir) / sanitize_name(args.val_dataset) / cap_name
    mask_dir = out_dir / "pred_masks"
    overlay_dir = out_dir / "overlays"
    meta_dir = out_dir / "meta"

    mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[Inference] val_dataset={args.val_dataset} capacity={capacity} "
        f"changed_configs={changed}",
        flush=True,
    )
    print(f"[Output] {out_dir}", flush=True)

    full_val_dataset = ValDataset(
        args.dataset_dir,
        tokenizer,
        args.vision_tower,
        args.val_dataset,
        args.image_size,
    )

    rank, local_rank, world_size, device = get_runtime_rank_info()

    if world_size > 1:
        shard_indices = list(range(rank, len(full_val_dataset), world_size))
        val_dataset = torch.utils.data.Subset(full_val_dataset, shard_indices)
        print(
            f"[Shard] rank={rank}/{world_size} processing {len(shard_indices)} "
            f"of {len(full_val_dataset)} samples",
            flush=True,
        )
    else:
        shard_indices = None
        val_dataset = full_val_dataset
        print(f"[Shard] single process processing {len(full_val_dataset)} samples", flush=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=local_rank,
        ),
    )

    total_saved = 0

    for sample_idx, input_dict in enumerate(tqdm.tqdm(val_loader, desc=f"{args.val_dataset}/{cap_name}")):
        if args.max_samples > 0 and sample_idx >= args.max_samples:
            break

        input_dict_cpu = input_dict.copy()

        input_dict = dict_to_cuda(input_dict)

        if args.precision == "fp16":
            input_dict["images"] = input_dict["images"].half()
            input_dict["images_clip"] = input_dict["images_clip"].half()
        elif args.precision == "bf16":
            input_dict["images"] = input_dict["images"].bfloat16()
            input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
        else:
            input_dict["images"] = input_dict["images"].float()
            input_dict["images_clip"] = input_dict["images_clip"].float()

        output_dict = model(**input_dict)

        pred_masks = output_dict["pred_masks"]

        if len(pred_masks) == 0 or pred_masks[0].numel() == 0:
            print(f"[WARN] No pred mask for sample {sample_idx}", flush=True)
            continue

        pred = pred_masks[0].detach().float().cpu()

        # pred shape: [num_masks, H, W]
        if pred.dim() == 2:
            pred = pred.unsqueeze(0)

        num_masks, h, w = pred.shape
        base_img = load_base_image(input_dict_cpu, 0, target_hw=(h, w))

        image_paths = input_dict_cpu.get("image_paths", [""])
        image_path = image_paths[0] if len(image_paths) > 0 else ""
        global_sample_idx = shard_indices[sample_idx] if shard_indices is not None else sample_idx
        stem = Path(image_path).stem if image_path else f"sample_{global_sample_idx:05d}"
        stem = f"{global_sample_idx:05d}_rank{rank}_{sanitize_name(stem)}"

        all_masks = []

        for m_idx in range(num_masks):
            mask_bool = (pred[m_idx].numpy() > args.threshold)
            all_masks.append(mask_bool)

            mask_path = mask_dir / f"{stem}_mask{m_idx}.png"
            overlay_path = overlay_dir / f"{stem}_mask{m_idx}_overlay.png"

            save_mask_and_overlay(
                base_img=base_img,
                mask_bool=mask_bool,
                mask_path=mask_path,
                overlay_path=overlay_path,
                alpha=args.overlay_alpha,
            )
            total_saved += 1

        if len(all_masks) > 1:
            combined = np.logical_or.reduce(all_masks)
            save_mask_and_overlay(
                base_img=base_img,
                mask_bool=combined,
                mask_path=mask_dir / f"{stem}_combined.png",
                overlay_path=overlay_dir / f"{stem}_combined_overlay.png",
                alpha=args.overlay_alpha,
            )

        questions = input_dict_cpu.get("questions_list", None)
        sampled_classes = input_dict_cpu.get("sampled_classes_list", None)

        meta_text = (
            f"sample_idx_local: {sample_idx}\n"
            f"sample_idx_global: {global_sample_idx}\n"
            f"rank: {rank}\n"
            f"world_size: {world_size}\n"
            f"image_path: {image_path}\n"
            f"val_dataset: {args.val_dataset}\n"
            f"capacity: {capacity}\n"
            f"num_masks: {num_masks}\n"
            f"questions: {questions}\n"
            f"sampled_classes: {sampled_classes}\n"
        )
        save_text(meta_dir / f"{stem}.txt", meta_text)

        if args.save_logits:
            torch.save(pred, mask_dir / f"{stem}_logits.pt")

    print(f"[Done] Saved {total_saved} predicted masks for {args.val_dataset}/{cap_name}", flush=True)


def sanitize_name(x):
    x = str(x)
    x = x.replace("|", "_")
    x = x.replace("/", "_")
    x = x.replace(" ", "_")
    x = re.sub(r"[^A-Za-z0-9_.+-]+", "_", x)
    return x


def parse_args():
    parser = argparse.ArgumentParser("InternVL3 + LISA + Vanilla MoD + SAM-LoRA inference")

    parser.add_argument("--version", required=True, type=str)
    parser.add_argument("--vision_tower", required=True, type=str)
    parser.add_argument("--vision_pretrained", required=True, type=str)
    parser.add_argument("--ckpt_dir", required=True, type=str)

    parser.add_argument("--dataset_dir", required=True, type=str)
    parser.add_argument("--val_dataset", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)

    parser.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=1024, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--max_samples", default=-1, type=int)

    parser.add_argument("--conv_type", default="llava_llama_2", choices=["llava_v1", "llava_llama_2"])
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)

    parser.add_argument("--out_dim", default=256, type=int)

    # InternVL3 language LoRA settings, must match training.
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument(
        "--lora_target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        type=str,
    )

    # Vanilla MoD settings, must match training.
    parser.add_argument("--use_vanilla_mod", action="store_true", default=False)
    parser.add_argument(
        "--vanilla_mod_layers",
        default="17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32",
        type=str,
    )
    parser.add_argument("--vanilla_mod_capacity", default=0.125, type=float)
    parser.add_argument(
        "--vanilla_mod_context_mode",
        default="selected",
        choices=["all", "selected"],
        type=str,
    )
    parser.add_argument(
        "--vanilla_mod_conditioning",
        default="seg_add",
        choices=["none", "seg_add", "seg_film"],
        type=str,
    )
    parser.add_argument("--vanilla_mod_hidden_dim", default=0, type=int)
    parser.add_argument("--vanilla_mod_dropout", default=0.0, type=float)

    # Runtime capacity sweep.
    parser.add_argument(
        "--eval_route_rates",
        default="0,0.125,0.3,0.5,0.7,0.8,1.0",
        type=str,
        help="For vanilla MoD, these are capacities, not prune rates.",
    )

    # SAM image encoder LoRA settings, must match training.
    parser.add_argument("--sam_lora_r", default=8, type=int)
    parser.add_argument("--sam_lora_alpha", default=16, type=int)
    parser.add_argument("--sam_lora_dropout", default=0.05, type=float)
    parser.add_argument(
        "--sam_lora_layers",
        default="17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32",
        type=str,
    )
    parser.add_argument(
        "--sam_lora_target_modules",
        default="attn.qkv,attn.proj,mlp.lin1,mlp.lin2",
        type=str,
    )

    parser.add_argument("--threshold", default=0.0, type=float)
    parser.add_argument("--overlay_alpha", default=0.55, type=float)
    parser.add_argument("--save_logits", action="store_true", default=False)

    return parser.parse_args()


def main():
    args = parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model, tokenizer, device, torch_dtype = build_model_and_tokenizer(args)

    rates = parse_float_list(args.eval_route_rates)
    if len(rates) == 0:
        rates = [float(args.vanilla_mod_capacity)]

    for cap in rates:
        run_one_capacity(
            args=args,
            model=model,
            tokenizer=tokenizer,
            device=device,
            torch_dtype=torch_dtype,
            capacity=cap,
        )


if __name__ == "__main__":
    main()
