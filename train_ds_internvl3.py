


import argparse
import csv
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from functools import partial

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter

from model.LISA_internvl3_mod_lora import LISAForCausalLM
from model.llava import conversation as conversation_lib

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
from utils.dataset import HybridDataset, ValDataset, collate_fn
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    AverageMeter,
    ProgressMeter,
    Summary,
    dict_to_cuda,
    intersectionAndUnionGPU,
)



# ============================================================
# Quiet noisy per-sample logs
# ============================================================
def install_quiet_sample_log_filter():
    """
    Suppress noisy per-sample prints during training/validation.

    Keeps epoch metrics, validation summaries, checkpoint messages, and DeepSpeed setup logs.
    Disable by running with:
        QUIET_SAMPLE_LOGS=0 ./your_run_script.sh
    """
    import builtins
    import os
    import warnings

    if os.environ.get("QUIET_SAMPLE_LOGS", "1") != "1":
        return

    original_print = builtins.print

    noisy_substrings = [
        "[collate_fn WARNING]",
        "token-length mismatch ignored",
        "dynamic ViT batch size:",
        "`use_cache=True` is incompatible with gradient checkpointing",
    ]

    def filtered_print(*args, **kwargs):
        msg = " ".join(str(a) for a in args)
        if any(s in msg for s in noisy_substrings):
            return
        return original_print(*args, **kwargs)

    builtins.print = filtered_print

    warnings.filterwarnings(
        "ignore",
        message=r"torch.utils.checkpoint: please pass in use_reentrant.*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"None of the inputs have requires_grad=True.*",
    )

# ============================================================
# Distributed helpers
# ============================================================

def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def safe_barrier():
    if is_dist_avail_and_initialized():
        dist.barrier()


# ============================================================
# Argument parsing
# ============================================================

def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA Query-Aware MoD Model Training")

    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument(
        "--version",
        default="OpenGVLab/InternVL3-8B-Instruct",
        type=str,
    )
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)

    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for training/inference",
    )
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)

    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", type=str)

    parser.add_argument(
        "--vision-tower",
        "--vision_tower",
        dest="vision_tower",
        default="OpenGVLab/InternVL3-8B-Instruct",
        type=str,
    )
    parser.add_argument("--vision_pretrained", default="PATH_TO_SAM_ViT-H", type=str)

    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    parser.add_argument(
        "--dataset",
        default="sem_seg||refer_seg||vqa||reason_seg",
        type=str,
    )
    parser.add_argument("--sample_rates", default="9,3,3,1", type=str)
    parser.add_argument(
        "--sem_seg_data",
        default="ade20k||cocostuff||pascal_part||paco_lvis||mapillary",
        type=str,
    )
    parser.add_argument(
        "--refer_seg_data",
        default="refclef||refcoco||refcoco+||refcocog",
        type=str,
    )
    parser.add_argument("--vqa_data", default="llava_instruct_150k", type=str)
    parser.add_argument("--reason_seg_data", default="ReasonSeg|train", type=str)
    parser.add_argument("--val_dataset", default="ReasonSeg|val", type=str)
    parser.add_argument("--dataset_dir", default="./dataset", type=str)

    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="lisa_query_aware_mod", type=str)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--steps_per_epoch", default=500, type=int)
    parser.add_argument(
        "--batch_size",
        default=2,
        type=int,
        help="micro batch size per GPU",
    )
    parser.add_argument("--grad_accumulation_steps", default=10, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)

    parser.add_argument("--lr", default=0.0003, type=float)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)

    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=0.5, type=float)
    parser.add_argument("--bce_loss_weight", default=2.0, type=float)

    parser.add_argument("--explanatory", default=0.1, type=float)
    parser.add_argument("--num_classes_per_sample", default=3, type=int)
    parser.add_argument("--exclude_val", action="store_true", default=False)
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)

    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)

    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--auto_resume", action="store_true", default=True)

    # InternVL3 uses its own image token format; keep this arg only for old commands.
    parser.add_argument(
        "--conv_type",
        default="llava_llama_2",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )

    # Pure query-aware MoD
    parser.add_argument("--use_query_mod", action="store_true", default=False)
    parser.add_argument(
        "--query_mod_router_layers",
        default="16,24",
        type=str,
        help=(
            "Layers where the expensive QueryAwareMoD router/router is called. "
            "Example: '16,24'. If empty, defaults to --query_mod_layers."
        ),
    )
    parser.add_argument(
        "--query_mod_layers",
        default="16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32",
        type=str,
        help=(
            "Layers where MoD is applied using the latest cached router scores. "
            "Example: '16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32'. "
            "If empty, defaults to --query_mod_layers."
        ),
    )
    parser.add_argument("--query_mod_rates", default="0.5,0.5", type=str)
    parser.add_argument("--query_mod_loss_weight", default=1.0, type=float)
    parser.add_argument("--query_mod_hidden_dim", default=256, type=int)
    parser.add_argument("--query_mod_num_heads", default=8, type=int)
    parser.add_argument("--query_mod_dropout", default=0.0, type=float)

    # Vanilla MoD mechanics + LoRA.
    # Strict image-only vanilla MoD is the default. Prompt-conditioned variants
    # remain available explicitly through seg_add / seg_film.
    parser.add_argument("--use_vanilla_mod", action="store_true", default=False)
    parser.add_argument(
        "--vanilla_mod_layers",
        default="17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32",
        type=str,
        help="SAM ViT layers where MoD is applied. A separate cheap router is used at every listed layer.",
    )
    parser.add_argument(
        "--vanilla_mod_capacity",
        default=0.125,
        type=float,
        help="Fraction of image tokens receiving full block compute. 0.125 = vanilla MoD-style 12.5%% capacity.",
    )
    parser.add_argument(
        "--vanilla_mod_context_mode",
        default="selected",
        type=str,
        choices=["all", "selected"],
        help="selected gives actual compute saving; all lets selected Q tokens attend to all K/V tokens.",
    )
    parser.add_argument(
        "--vanilla_mod_gate_mode",
        default="auto",
        type=str,
        choices=["auto", "raw", "sigmoid"],
        help=(
            "Router weight used on selected block updates. auto=raw for strict "
            "image-only linear vanilla MoD, sigmoid for explicit conditioned/MLP "
            "extensions; raw matches Raposo et al. Eq. (1)."
        ),
    )
    parser.add_argument(
        "--vanilla_mod_conditioning",
        default="none",
        type=str,
        choices=["none", "seg_add", "seg_film"],
        help="none=strict vanilla MoD; seg_add/seg_film=prompt-conditioned MoD using LISA <SEG>.",
    )
    parser.add_argument("--vanilla_mod_hidden_dim", default=0, type=int)
    parser.add_argument("--vanilla_mod_dropout", default=0.0, type=float)

    # LoRA inside routed SAM ViT blocks. Base SAM weights remain frozen; LoRA adapts routed blocks.
    parser.add_argument("--sam_lora_r", default=8, type=int)
    parser.add_argument("--sam_lora_alpha", default=16, type=int)
    parser.add_argument("--sam_lora_dropout", default=0.05, type=float)
    parser.add_argument(
        "--sam_lora_layers",
        default="",
        type=str,
        help="SAM ViT layers to receive LoRA. Empty means use --vanilla_mod_layers.",
    )
    parser.add_argument(
        "--sam_lora_target_modules",
        default="attn.qkv,attn.proj,mlp.lin1,mlp.lin2",
        type=str,
    )

    # True MoD behavior:
    # important tokens = full compute
    # unimportant tokens = residual skip
    parser.add_argument(
        "--query_mod_context_mode",
        default="all",
        type=str,
        choices=["all", "selected"],
    )

    # QueryAwareMoD debug
    parser.add_argument("--query_mod_debug_tokens", action="store_true", default=False)
    parser.add_argument("--query_mod_debug_every", default=50, type=int)
    parser.add_argument("--query_mod_debug_all_ranks", action="store_true", default=False)

    # Metric / GFLOPs tracking
    parser.add_argument(
        "--eval_route_rates",
        default="",
        type=str,
        help=(
            "Comma-separated routing rates to evaluate after each epoch, e.g. "
            "'0.4,0.5,0.6,0.7'. This is a validation sweep only. "
            "Training still uses --query_mod_rates."
        ),
    )
    parser.add_argument(
        "--train_route_rates",
        default="",
        type=str,
        help=(
            "Comma-separated routing rates/capacities used during training. "
            "If set, one value is selected per micro-batch. For vanilla MoD the "
            "values are capacities. If empty, vanilla MoD keeps the fixed "
            "--vanilla_mod_capacity; query-aware MoD falls back to --query_mod_rates."
        ),
    )
    parser.add_argument(
        "--train_route_schedule",
        default="cycle",
        type=str,
        choices=["cycle", "random"],
        help="How to choose the training routing rate per micro-batch.",
    )

    parser.add_argument(
        "--metrics_csv",
        default="",
        type=str,
        help="Path to save epoch-level metrics CSV. Defaults to log_dir/metrics.csv.",
    )

    # SAM ViT-H FLOPs estimator defaults.
    # These are paper-style estimated GFLOPs, not profiler-measured wall-clock FLOPs.
    parser.add_argument("--baseline_sam_gflops", default=2976.0, type=float)
    parser.add_argument("--sam_depth", default=32, type=int)
    parser.add_argument("--sam_patch_size", default=16, type=int)
    parser.add_argument("--sam_embed_dim", default=1280, type=int)
    parser.add_argument("--sam_mlp_ratio", default=4.0, type=float)
    parser.add_argument("--sam_window_size", default=14, type=int)
    parser.add_argument("--sam_global_layers", default="8,16,24,32", type=str)
    parser.add_argument(
        "--router_gflops_per_call",
        default=-1.0,
        type=float,
        help=(
            "Router overhead override in GFLOPs per router call. Negative (default) "
            "auto-estimates vanilla-MoD router compute from its actual architecture "
            "and token count, scaled consistently with --baseline_sam_gflops. "
            "Set a non-negative value only to reproduce a legacy fixed-cost estimate."
        ),
    )

    return parser.parse_args(args)


# ============================================================
# General helpers
# ============================================================

def find_linear_layers(model, lora_target_modules):
    cls = torch.nn.Linear
    lora_module_names = set()

    for name, module in model.named_modules():
        if (
            isinstance(module, cls)
            and all(
                x not in name
                for x in [
                    "visual_model",
                    "vision_tower",
                    "mm_projector",
                    "text_hidden_fcs",
                    "query_mod_router",
                    "vanilla_mod_router",
                "lora_A",
                "lora_B",
                ]
            )
            and any(x in name for x in lora_target_modules)
        ):
            lora_module_names.add(name)

    return sorted(list(lora_module_names))


def parse_int_list(s):
    if s is None or len(str(s).strip()) == 0:
        return []
    return [int(x.strip()) for x in str(s).split(",") if len(x.strip()) > 0]


def parse_float_list(s):
    if s is None or len(str(s).strip()) == 0:
        return []
    return [float(x.strip()) for x in str(s).split(",") if len(x.strip()) > 0]


def rate_key(rate):
    # Keep 0.125 visible as 0.125 instead of rounding to 0.12.
    s = f"{float(rate):.3f}"
    return s.rstrip("0").rstrip(".")


def tensor_scalar(x, default=0.0):
    if x is None:
        return float(default)
    if torch.is_tensor(x):
        return float(x.detach().float().mean().item())
    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return float(default)
        return float(np.mean([tensor_scalar(v, default) for v in x]))
    return float(x)


# ============================================================
# Paper-style SAM ViT GFLOPs estimator
# ============================================================

def dense_sam_block_ops(layer_idx, H, W, args):
    """
    Approximate MAC-like operation count for one SAM ViT block.

    This is used only for relative tracking. The dense/MoD ratio is later
    scaled to args.baseline_sam_gflops, e.g. 2976 GFLOPs for SAM ViT-H.
    """
    C = args.sam_embed_dim
    mlp_hidden = int(C * args.sam_mlp_ratio)
    N = H * W

    global_layers = set(parse_int_list(args.sam_global_layers))
    is_global = layer_idx in global_layers

    if is_global:
        attn_tokens = N
        qkv_proj_ops = 4.0 * attn_tokens * C * C
        attn_ops = 2.0 * attn_tokens * attn_tokens * C
    else:
        Ws = args.sam_window_size
        num_win_h = math.ceil(H / Ws)
        num_win_w = math.ceil(W / Ws)
        num_windows = num_win_h * num_win_w
        tokens_per_window = Ws * Ws
        padded_tokens = num_windows * tokens_per_window

        qkv_proj_ops = 4.0 * padded_tokens * C * C
        attn_ops = 2.0 * num_windows * tokens_per_window * tokens_per_window * C

    # SAM block MLP is applied after unpartitioning, so use real tokens H*W.
    mlp_ops = 2.0 * N * C * mlp_hidden

    return qkv_proj_ops + attn_ops + mlp_ops


def _flatten_numeric(x):
    """Return a flat Python list for tensors/lists used in FLOPs accounting."""
    if x is None:
        return []
    if torch.is_tensor(x):
        return x.detach().float().reshape(-1).cpu().tolist()
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            out.extend(_flatten_numeric(v))
        return out
    return [float(x)]


def mod_sam_block_ops_from_item(item, args):
    """
    Approximate MAC-like operations for one actually-routed SAM block.

    Window attention uses the *observed* selected count k_w in every native
    window.  This makes attention proportional to sum_w(k_w^2) in selected
    context mode instead of using the optimistic (mean k_w)^2 approximation.
    """
    H, W = item["grid_size"]
    C = args.sam_embed_dim
    mlp_hidden = int(C * args.sam_mlp_ratio)
    N = H * W

    layer_idx = int(item["layer"])
    dense_ops = dense_sam_block_ops(layer_idx, H, W, args)

    use_query_mod = bool(item.get("query_mod", item.get("use_query_mod", False)))
    if not use_query_mod:
        return dense_ops

    context_mode = str(item.get("context_mode", "all"))
    is_global = bool(item.get("global_block", False))
    route_rate = float(item.get("route_rate", 0.5))

    if is_global:
        q_tokens = tensor_scalar(
            item.get("heavy_q_tokens"),
            default=N * (1.0 - route_rate),
        )
        if "heavy_kv_tokens" in item:
            kv_tokens = tensor_scalar(item.get("heavy_kv_tokens"), default=q_tokens)
        elif context_mode == "all":
            kv_tokens = float(N)
        else:
            kv_tokens = q_tokens

        # Match the actual routed attention implementation.  In selected
        # context mode one fused QKV projection is shared by Q/K/V; in ``all``
        # mode the code calls the fused QKV module once on selected queries and
        # once on the full context, even though some projected components are
        # unused.  Count those executed matrix multiplies rather than an idealized
        # partial-Q/K/V implementation.
        if context_mode == "selected":
            qkv_proj_ops = 4.0 * q_tokens * C * C
        else:
            qkv_proj_ops = (4.0 * q_tokens + 3.0 * kv_tokens) * C * C
        attn_ops = 2.0 * q_tokens * kv_tokens * C
        mlp_ops = 2.0 * q_tokens * C * mlp_hidden
        return qkv_proj_ops + attn_ops + mlp_ops

    # Windowed block: use exact observed k_w whenever available.
    Ws = int(item.get("window_size", args.sam_window_size))
    tokens_per_window = Ws * Ws
    num_win_h = math.ceil(H / Ws)
    num_win_w = math.ceil(W / Ws)
    num_windows = num_win_h * num_win_w

    window_counts = _flatten_numeric(item.get("window_keep_counts"))
    if len(window_counts) == num_windows:
        q_tokens_total = float(sum(window_counts))
        active_windows = float(sum(1 for k in window_counts if k > 0))

        if context_mode == "selected":
            kv_tokens_total = q_tokens_total
            attn_pair_count = float(sum(k * k for k in window_counts))
        elif context_mode == "all":
            # The implementation computes K/V for a full padded native window
            # only when that window contains at least one selected query token.
            kv_tokens_total = active_windows * tokens_per_window
            attn_pair_count = float(sum(k * tokens_per_window for k in window_counts))
        else:
            raise ValueError(f"Unknown context_mode: {context_mode}")
    else:
        # Backward-compatible fallback for old checkpoints/logging outputs that
        # did not expose per-window counts.  This is less exact and is retained
        # only so historical runs can still be evaluated.
        q_tokens_total = tensor_scalar(
            item.get("heavy_q_tokens"),
            default=N * (1.0 - route_rate),
        )
        keep_per_window = q_tokens_total / max(1.0, float(num_windows))
        if context_mode == "all":
            kv_tokens_total = float(num_windows * tokens_per_window)
            attn_pair_count = q_tokens_total * tokens_per_window
        else:
            kv_tokens_total = q_tokens_total
            attn_pair_count = float(num_windows) * keep_per_window * keep_per_window

    if context_mode == "selected":
        qkv_proj_ops = 4.0 * q_tokens_total * C * C
    else:
        qkv_proj_ops = (4.0 * q_tokens_total + 3.0 * kv_tokens_total) * C * C
    attn_ops = 2.0 * attn_pair_count * C
    mlp_ops = 2.0 * q_tokens_total * C * mlp_hidden
    return qkv_proj_ops + attn_ops + mlp_ops


def vanilla_router_ops_per_call(H, W, args):
    """
    Auto-estimate router MAC-like operations for one routed SAM layer.

    Strict vanilla mode is exactly the bias-free C->1 projection over all N
    tokens: N*C.  Explicit prompt-conditioned / hidden-MLP variants include
    their additional projection/elementwise costs approximately.  These raw
    counts are later scaled by the same factor used to map dense SAM block ops
    to --baseline_sam_gflops, keeping units internally consistent.
    """
    N = int(H * W)
    C = int(args.sam_embed_dim)
    hidden = int(getattr(args, "vanilla_mod_hidden_dim", 0))
    conditioning = str(getattr(args, "vanilla_mod_conditioning", "none"))
    seg_dim = int(getattr(args, "out_dim", 256))

    # Router scorer.
    if hidden > 0:
        ops = float(N * C * hidden + N * hidden)
    else:
        ops = float(N * C)

    strict = conditioning == "none" and hidden <= 0
    if not strict:
        # Approximate LayerNorm arithmetic used by extension routers.
        ops += float(5 * N * C)

    if conditioning == "seg_add":
        ops += float(seg_dim * C)      # prompt projection
        ops += float(N * C)            # broadcast add
    elif conditioning == "seg_film":
        ops += float(seg_dim * 2 * C)  # gamma/beta projection
        ops += float(4 * N * C)        # tanh/scale/shift approximation

    return ops


def estimate_sam_gflops_from_query_mod_outputs(query_mod_outputs, args):
    """
    Return compute per image with router overhead accounted for explicitly.

    Fields:
      sam_backbone_gflops : routed SAM ViT block compute, excluding routers
      router_gflops       : router compute
      total_gflops        : sam_backbone_gflops + router_gflops
      sam_gflops          : backward-compatible alias of total_gflops
      saved_gflops        : dense baseline - total_gflops
      saved_pct           : saved_gflops / dense baseline * 100

    This is a paper-style estimator, not a hardware profiler measurement.
    """
    baseline_gflops = float(args.baseline_sam_gflops)

    if not (getattr(args, "use_query_mod", False) or getattr(args, "use_vanilla_mod", False)) or not query_mod_outputs:
        return {
            "sam_backbone_gflops": baseline_gflops,
            "router_gflops": 0.0,
            "total_gflops": baseline_gflops,
            "sam_gflops": baseline_gflops,
            "saved_gflops": 0.0,
            "saved_pct": 0.0,
        }

    H, W = query_mod_outputs[0]["grid_size"]
    dense_total_ops = sum(
        dense_sam_block_ops(layer_idx, H, W, args)
        for layer_idx in range(1, args.sam_depth + 1)
    )

    by_image = defaultdict(dict)
    for item in query_mod_outputs:
        image_idx = int(item.get("image_index", 0))
        layer_idx = int(item["layer"])
        by_image[image_idx][layer_idx] = item

    num_images = max(1, len(by_image))
    actual_ops_sum = 0.0
    router_calls_sum = 0.0

    for image_idx in range(num_images):
        image_items = by_image.get(image_idx, {})
        image_ops = 0.0
        for layer_idx in range(1, args.sam_depth + 1):
            if layer_idx in image_items:
                item = image_items[layer_idx]
                image_ops += mod_sam_block_ops_from_item(item, args)
                if bool(item.get("router_called", True)):
                    router_calls_sum += 1.0
            else:
                image_ops += dense_sam_block_ops(layer_idx, H, W, args)
        actual_ops_sum += image_ops

    actual_ops_avg = actual_ops_sum / float(num_images)
    router_calls_avg = router_calls_sum / float(num_images)

    # Map our relative MAC-like block count to the user-supplied dense SAM
    # baseline.  Apply the same scale to the auto router estimate.
    op_to_gflops_scale = baseline_gflops / max(dense_total_ops, 1e-8)
    sam_backbone_gflops = actual_ops_avg * op_to_gflops_scale

    override = float(getattr(args, "router_gflops_per_call", -1.0))
    if override >= 0.0:
        router_gflops = router_calls_avg * override
    elif getattr(args, "use_vanilla_mod", False):
        router_ops_avg = router_calls_avg * vanilla_router_ops_per_call(H, W, args)
        router_gflops = router_ops_avg * op_to_gflops_scale
    else:
        # Query-aware router architectures vary substantially.  Keep the legacy
        # 6-GFLOP/call estimate only for that separate path when no override is
        # supplied; vanilla MoD always uses architecture-derived accounting.
        router_gflops = router_calls_avg * 6.0

    total_gflops = sam_backbone_gflops + router_gflops
    saved_gflops = baseline_gflops - total_gflops
    saved_pct = 100.0 * saved_gflops / max(baseline_gflops, 1e-8)

    return {
        "sam_backbone_gflops": float(sam_backbone_gflops),
        "router_gflops": float(router_gflops),
        "total_gflops": float(total_gflops),
        "sam_gflops": float(total_gflops),  # legacy alias
        "saved_gflops": float(saved_gflops),
        "saved_pct": float(saved_pct),
    }


# ============================================================
# Runtime prune-rate sweep helpers
# ============================================================

def get_model_query_mod_rates(model_engine, args):
    root = model_engine.module if hasattr(model_engine, "module") else model_engine

    if hasattr(root, "modules"):
        for module in root.modules():
            cfg = getattr(module, "config", None)
            if cfg is not None and hasattr(cfg, "query_mod_rates"):
                return cfg.query_mod_rates

            inner_model = getattr(module, "model", None)
            if inner_model is not None:
                inner_cfg = getattr(inner_model, "config", None)
                if inner_cfg is not None and hasattr(inner_cfg, "query_mod_rates"):
                    return inner_cfg.query_mod_rates

    return getattr(args, "query_mod_rates", "0.5")


def set_model_query_mod_rates(model_engine, route_rates_string):
    """
    Updates all reachable config.query_mod_rates objects inside
    DeepSpeed/PEFT/LISA wrappers.
    """
    root = model_engine.module if hasattr(model_engine, "module") else model_engine
    changed = 0

    if hasattr(root, "modules"):
        for module in root.modules():
            cfg = getattr(module, "config", None)
            if cfg is not None and hasattr(cfg, "query_mod_rates"):
                cfg.query_mod_rates = route_rates_string
                changed += 1

            inner_model = getattr(module, "model", None)
            if inner_model is not None:
                inner_cfg = getattr(inner_model, "config", None)
                if inner_cfg is not None and hasattr(inner_cfg, "query_mod_rates"):
                    inner_cfg.query_mod_rates = route_rates_string
                    changed += 1

    return changed



def get_model_vanilla_mod_capacity(model_engine, args):
    """
    Returns the current vanilla MoD capacity from the wrapped model config.
    Capacity = fraction of routed-layer tokens allowed to receive full block compute.
    """
    root = model_engine.module if hasattr(model_engine, "module") else model_engine
    if hasattr(root, "modules"):
        for module in root.modules():
            cfg = getattr(module, "config", None)
            if cfg is not None and hasattr(cfg, "vanilla_mod_capacity"):
                return float(cfg.vanilla_mod_capacity)

            inner_model = getattr(module, "model", None)
            if inner_model is not None:
                inner_cfg = getattr(inner_model, "config", None)
                if inner_cfg is not None and hasattr(inner_cfg, "vanilla_mod_capacity"):
                    return float(inner_cfg.vanilla_mod_capacity)

    return float(getattr(args, "vanilla_mod_capacity", 0.125))


def set_model_vanilla_mod_capacity(model_engine, capacity):
    """
    Updates all reachable config.vanilla_mod_capacity objects.
    Used for multi-capacity training and validation sweep in vanilla MoD.
    """
    cap = max(0.0, min(1.0, float(capacity)))
    root = model_engine.module if hasattr(model_engine, "module") else model_engine
    changed = 0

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

def get_train_route_rate_for_step(args, step_index, device=None):
    """
    Multi-rate training helper.

    In distributed training, all ranks must use the same MoD rate for the same
    micro-batch. Rank 0 chooses the rate and broadcasts only the integer index.
    The broadcast is done under no_grad so c10d communication is never part of
    the autograd graph.
    """
    rates = parse_float_list(getattr(args, "train_route_rates", ""))

    if len(rates) == 0:
        # IMPORTANT: a vanilla-MoD run with a fixed --vanilla_mod_capacity must
        # not inherit the unrelated --query_mod_rates default (e.g. 0.5,0.5).
        # Returning None leaves the configured vanilla capacity untouched.
        if getattr(args, "use_vanilla_mod", False):
            return None
        rates = parse_float_list(getattr(args, "query_mod_rates", ""))

    if len(rates) == 0:
        return None

    schedule = getattr(args, "train_route_schedule", "cycle")

    if device is None:
        device = torch.device(
            f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu"
        )

    if is_dist_avail_and_initialized():
        if dist.get_rank() == 0:
            if schedule == "random":
                idx = int(torch.randint(0, len(rates), (1,)).item())
            else:
                idx = int(step_index) % len(rates)
            idx_tensor = torch.tensor([idx], dtype=torch.long, device=device)
        else:
            idx_tensor = torch.zeros(1, dtype=torch.long, device=device)

        with torch.no_grad():
            dist.broadcast(idx_tensor, src=0)

        idx = int(idx_tensor.item())
    else:
        if schedule == "random":
            idx = int(torch.randint(0, len(rates), (1,)).item())
        else:
            idx = int(step_index) % len(rates)

    return float(rates[idx])


def zero_touch_trainable_params(model_engine):
    """
    DeepSpeed/ZeRO stability helper for conditional MoD routing.

    Some batches may skip a trainable router/mask-decoder path on one rank while
    another rank uses it. Adding a zero-valued dependency keeps all trainable
    parameters present in the backward graph without changing the loss value.
    """
    root = model_engine.module if hasattr(model_engine, "module") else model_engine
    dummy = None

    for p in root.parameters():
        if p.requires_grad and p.numel() > 0:
            term = p.reshape(-1)[0].float() * 0.0
            dummy = term if dummy is None else dummy + term

    return dummy


def append_metrics_csv(args, row):
    if args.local_rank != 0:
        return

    if len(args.metrics_csv) == 0:
        args.metrics_csv = os.path.join(args.log_dir, "metrics.csv")

    metrics_dir = os.path.dirname(args.metrics_csv) or "."
    os.makedirs(metrics_dir, exist_ok=True)

    file_exists = os.path.exists(args.metrics_csv)
    fieldnames = [
        "epoch",
        "split",
        "route_rate",
        "capacity",
        "giou",
        "ciou",
        "miou",
        "bg_iou",
        "fg_iou",
        "sam_backbone_gflops",
        "router_gflops",
        "total_gflops",
        "sam_gflops",
        "saved_gflops",
        "saved_pct",
    ]

    # A resumed experiment may contain the pre-correction CSV schema.  Do not
    # append wider rows under an incompatible old header; transparently start a
    # v2 metrics file instead and keep the historical CSV untouched.
    if file_exists:
        try:
            with open(args.metrics_csv, "r", newline="") as existing_f:
                existing_header = next(csv.reader(existing_f), [])
        except Exception:
            existing_header = []
        if existing_header != fieldnames:
            base, ext = os.path.splitext(args.metrics_csv)
            args.metrics_csv = base + "_compute_v2" + (ext or ".csv")
            file_exists = os.path.exists(args.metrics_csv)
            if file_exists:
                try:
                    with open(args.metrics_csv, "r", newline="") as existing_f:
                        v2_header = next(csv.reader(existing_f), [])
                    if v2_header != fieldnames:
                        raise RuntimeError(
                            f"Existing {args.metrics_csv} also has an incompatible schema."
                        )
                except Exception:
                    raise
            print(
                f"[Metrics] Existing CSV used an older schema; writing corrected "
                f"compute metrics to {args.metrics_csv}"
            )

    with open(args.metrics_csv, "a", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            csv_writer.writeheader()
        csv_writer.writerow({k: row.get(k, "") for k in fieldnames})


# ============================================================
# Main
# ============================================================

def main(args):
    args = parse_args(args)
    install_quiet_sample_log_filter()

    # Important: utils/dataset.py uses conversation_lib.default_conversation
    # inside collate_fn. If this is not set explicitly, it may use a wrong
    # separator and crash with AssertionError: (1, 'A').
    if hasattr(conversation_lib, "conv_templates") and args.conv_type in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]
        if args.local_rank == 0:
            conv = conversation_lib.default_conversation
            print(f"[Conversation] conv_type={args.conv_type}, roles={conv.roles}, sep={repr(conv.sep)}, sep2={repr(getattr(conv, 'sep2', None))}")
    else:
        raise ValueError(f"Unknown conv_type: {args.conv_type}")

    if args.use_query_mod and args.use_vanilla_mod:
        raise ValueError("Use either --use_query_mod or --use_vanilla_mod, not both.")

    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)

    if len(args.metrics_csv) == 0:
        args.metrics_csv = os.path.join(args.log_dir, "metrics.csv")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.distributed = world_size > 1

    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
    else:
        writer = None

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

    # Trainable segmentation control token. Hidden state at this token becomes the SAM text prompt.
    tokenizer.add_tokens("[SEG]", special_tokens=False)
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    # InternVL3 image placeholders. Usually already present, but this keeps local checkpoints robust.
    maybe_new = []
    for tok in [IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN]:
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            maybe_new.append(tok)
    if maybe_new:
        tokenizer.add_tokens(maybe_new, special_tokens=True)

    model_args = {
        "train_mask_decoder": args.train_mask_decoder,
        "out_dim": args.out_dim,
        "ce_loss_weight": args.ce_loss_weight,
        "dice_loss_weight": args.dice_loss_weight,
        "bce_loss_weight": args.bce_loss_weight,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
        "use_query_mod": args.use_query_mod,
        "query_mod_layers": args.query_mod_layers,
        "query_mod_router_layers": args.query_mod_router_layers,
        "query_mod_rates": args.query_mod_rates,
        "query_mod_loss_weight": args.query_mod_loss_weight,
        "query_mod_hidden_dim": args.query_mod_hidden_dim,
        "query_mod_num_heads": args.query_mod_num_heads,
        "query_mod_dropout": args.query_mod_dropout,
        "query_mod_context_mode": args.query_mod_context_mode,
        "query_mod_debug_tokens": args.query_mod_debug_tokens,
        "query_mod_debug_every": args.query_mod_debug_every,
        "query_mod_debug_all_ranks": args.query_mod_debug_all_ranks,
        "use_vanilla_mod": args.use_vanilla_mod,
        "vanilla_mod_layers": args.vanilla_mod_layers,
        "vanilla_mod_capacity": args.vanilla_mod_capacity,
        "vanilla_mod_context_mode": args.vanilla_mod_context_mode,
        "vanilla_mod_gate_mode": args.vanilla_mod_gate_mode,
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

    model.enable_input_require_grads()
    if args.gradient_checkpointing:
        # Important with DeepSpeed ZeRO-2 + conditional/MoD routing:
        # reentrant checkpointing can make the same parameter appear ready/reduced
        # more than once. Non-reentrant checkpointing avoids the ZeRO error:
        # "The parameter ... has already been reduced".
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()

    # Freeze InternVL3 vision tower and InternVL3 ViT-to-LLM projector.
    # SAM is initialized inside LISA_internvl3_mod_lora.py.
    if hasattr(model.internvl, "vision_model"):
        model.internvl.vision_model.to(dtype=torch_dtype, device=args.local_rank)
        for p in model.internvl.vision_model.parameters():
            p.requires_grad = False

    if hasattr(model.internvl, "mlp1"):
        for p in model.internvl.mlp1.parameters():
            p.requires_grad = False

    if args.lora_r > 0:
        model.apply_internvl_lora(
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
        )

    # Train only PEFT / segmentation-side parameters.
    # Do NOT train full lm_head or embed_tokens here:
    # they are huge and can cause ZeRO collective bucket mismatches across ranks
    # when batches have different language-label / segmentation structure.
    for n, p in model.named_parameters():
        if "lm_head" in n or "embed_tokens" in n:
            p.requires_grad = False

        if any(
            x in n
            for x in [
                "mask_decoder",
                "text_hidden_fcs",
                "query_mod_router",
                "vanilla_mod_router",
                "lora_A",
                "lora_B",
            ]
        ):
            p.requires_grad = True

    # MoD freezing:
    # freeze base SAM image encoder weights; train routers, SAM mask decoder,
    # and LoRA matrices inside the routed SAM ViT blocks.
    if args.use_query_mod or args.use_vanilla_mod:
        for n, p in model.named_parameters():
            if "visual_model.image_encoder" in n:
                p.requires_grad = False
            if "internvl.vision_model" in n or "internvl.mlp1" in n:
                p.requires_grad = False
            if "query_mod_router" in n:
                p.requires_grad = True
            if "vanilla_mod_router" in n:
                p.requires_grad = True
            if "visual_model.image_encoder" in n and ("lora_A" in n or "lora_B" in n):
                p.requires_grad = True
            if "visual_model.mask_decoder" in n:
                p.requires_grad = True

    # Hard freeze full LLM embedding/head for multi-GPU stability.
    # LoRA still adapts the LLM; SAM decoder, SAM LoRA, text_hidden_fcs, and routers remain trainable.
    for n, p in model.named_parameters():
        if "lm_head" in n or "embed_tokens" in n:
            p.requires_grad = False
        if (not args.use_query_mod) and "query_mod_router" in n:
            p.requires_grad = False
        if (not args.use_vanilla_mod) and "vanilla_mod_router" in n:
            p.requires_grad = False

    if args.local_rank == 0:
        trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
        print(f"Number of trainable tensors: {len(trainable_params)}")
        print("Trainable parameter name samples:")
        for name in trainable_params[:80]:
            print("  ", name)

    train_dataset = HybridDataset(
        args.dataset_dir,
        tokenizer,
        args.vision_tower,
        samples_per_epoch=args.batch_size
        * args.grad_accumulation_steps
        * args.steps_per_epoch
        * world_size,
        precision=args.precision,
        image_size=args.image_size,
        num_classes_per_sample=args.num_classes_per_sample,
        exclude_val=args.exclude_val,
        dataset=args.dataset,
        sample_rate=[float(x) for x in args.sample_rates.split(",")],
        sem_seg_data=args.sem_seg_data,
        refer_seg_data=args.refer_seg_data,
        vqa_data=args.vqa_data,
        reason_seg_data=args.reason_seg_data,
        explanatory=args.explanatory,
    )

    if not args.no_eval:
        val_dataset = ValDataset(
            args.dataset_dir,
            tokenizer,
            args.vision_tower,
            args.val_dataset,
            args.image_size,
        )
        print(
            f"Training with {len(train_dataset)} examples and validating with "
            f"{len(val_dataset)} examples."
        )
    else:
        val_dataset = None
        print(f"Training with {len(train_dataset)} examples.")

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": 0.0,
                "betas": (args.beta1, args.beta2),
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": args.epochs * args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": 100,
                "warmup_type": "linear",
            },
        },
        "fp16": {
            "enabled": args.precision == "fp16",
        },
        "bf16": {
            "enabled": args.precision == "bf16",
        },
        "gradient_clipping": 1.0,
        "zero_optimization": {
            # ZeRO-0 is more stable for this InternVL3 + SAM + dynamic MoD setup.
            # ZeRO-2 can crash with collective bucket mismatches when different
            # ranks have different active dynamic/conditional gradients.
            "stage": 0,
        },
    }

    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=filter(lambda p: p.requires_grad, model.parameters()),
        training_data=train_dataset,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
        ),
        config=ds_config,
    )

    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume

    if args.resume:
        load_path, client_state = model_engine.load_checkpoint(args.resume)
        latest_file = os.path.join(args.resume, "latest")
        if os.path.exists(latest_file):
            with open(latest_file, "r") as f:
                ckpt_dir = f.readlines()[0].strip()
            args.start_epoch = (
                int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
            )
        print(
            "resume training from {}, start from epoch {}".format(
                args.resume,
                args.start_epoch,
            )
        )

    if val_dataset is not None:
        assert args.val_batch_size == 1

        if args.distributed:
            val_sampler = torch.utils.data.distributed.DistributedSampler(
                val_dataset,
                shuffle=False,
                drop_last=False,
            )
        else:
            val_sampler = None

        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
            sampler=val_sampler,
            collate_fn=partial(
                collate_fn,
                tokenizer=tokenizer,
                conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end,
                local_rank=args.local_rank,
            ),
        )
    else:
        val_loader = None

    train_iter = iter(train_loader)

    # Save best ckpt based on the best validation cIoU/foreground IoU across all eval routing rates.
    best_miou, best_giou, best_ciou = 0.0, 0.0, 0.0
    best_rate = "none"

    # If resuming/copying an experiment folder, preserve previous best metric.
    best_meta_path = os.path.join(args.log_dir, "meta_best_ciou.pth")
    if os.path.exists(best_meta_path):
        try:
            meta = torch.load(best_meta_path, map_location="cpu")
            best_ciou = float(meta.get("best_ciou", 0.0))
            best_miou = float(meta.get("best_miou_at_best_ciou", 0.0))
            best_giou = float(meta.get("best_giou_at_best_ciou", 0.0))
            best_rate = str(meta.get("best_route_rate_at_best_ciou", "none"))
            if args.local_rank == 0:
                print(
                    f"[RESUME BEST META] cIoU={best_ciou:.4f}, "
                    f"mIoU={best_miou:.4f}, gIoU={best_giou:.4f}, rate={best_rate}"
                )
        except Exception as e:
            if args.local_rank == 0:
                print(f"[WARN] Could not load {best_meta_path}: {e}")

    if args.eval_only:
        assert val_loader is not None

        if len(args.eval_route_rates.strip()) > 0:
            validate_route_rate_sweep(
                val_loader=val_loader,
                model_engine=model_engine,
                epoch=0,
                writer=writer,
                args=args,
            )
        else:
            validate(
                val_loader=val_loader,
                model_engine=model_engine,
                epoch=0,
                writer=writer,
                args=args,
                split_name="val",
                route_rate_label="train_rate",
            )

        sys.exit(0)

    for epoch in range(args.start_epoch, args.epochs):
        train_iter = train(
            train_loader,
            model_engine,
            epoch,
            scheduler,
            writer,
            train_iter,
            args,
        )

        if not args.no_eval:
            if len(args.eval_route_rates.strip()) > 0:
                sweep_metrics = validate_route_rate_sweep(
                    val_loader=val_loader,
                    model_engine=model_engine,
                    epoch=epoch,
                    writer=writer,
                    args=args,
                )

                # Select checkpoint candidate from the best cIoU/foreground IoU over all eval routing rates.
                best_rate_this_epoch, metrics = max(
                    sweep_metrics.items(),
                    key=lambda kv: kv[1].get("ciou", -1e9),
                )

                if args.local_rank == 0:
                    print(
                        "[Epoch best cIoU sweep rate] "
                        f"epoch={epoch}, "
                        f"rate={best_rate_this_epoch}, "
                        f"mIoU={metrics['miou']:.4f}, "
                        f"gIoU={metrics['giou']:.4f}, "
                        f"cIoU={metrics['ciou']:.4f}"
                    )
            else:
                metrics = validate(
                    val_loader=val_loader,
                    model_engine=model_engine,
                    epoch=epoch,
                    writer=writer,
                    args=args,
                    split_name="val",
                    route_rate_label="train_rate",
                )
                best_rate_this_epoch = "train_rate"

            giou = metrics["giou"]
            ciou = metrics["ciou"]
            miou = metrics["miou"]

            # Save best checkpoint based on best cIoU/foreground IoU across the eval sweep.
            is_best = ciou > best_ciou
            if is_best:
                best_miou = miou
                best_giou = giou
                best_ciou = ciou
                best_rate = best_rate_this_epoch
        else:
            is_best = True
            miou = 0.0
            giou = 0.0
            ciou = 0.0
            best_rate_this_epoch = "no_eval"
            giou = 0.0
            ciou = 0.0
            best_rate_this_epoch = "no_eval"

        # Always save latest checkpoint for resume.
        latest_save_dir = os.path.join(args.log_dir, "ckpt_model")
        best_save_dir = os.path.join(args.log_dir, "ckpt_model_best")

        if args.local_rank == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "metric_this_epoch": "ciou",
                    "ciou_this_epoch": ciou,
                    "miou_this_epoch": miou,
                    "giou_this_epoch": giou,
                    "route_rate_this_epoch": best_rate_this_epoch,
                    "best_metric": "ciou",
                    "best_ciou": best_ciou,
                    "best_miou_at_best_ciou": best_miou,
                    "best_giou_at_best_ciou": best_giou,
                    "best_route_rate_at_best_ciou": best_rate,
                },
                os.path.join(args.log_dir, "meta_latest.pth"),
            )
            print(
                "[LATEST CKPT] "
                f"epoch={epoch}, "
                f"this_cIoU={ciou:.4f}, "
                f"best_cIoU={best_ciou:.4f}, "
                f"best_rate={best_rate}"
            )

            if os.path.exists(latest_save_dir):
                shutil.rmtree(latest_save_dir)

        safe_barrier()
        model_engine.save_checkpoint(latest_save_dir)
        safe_barrier()

        # Save separate best checkpoint only when validation improves.
        if is_best:
            if args.local_rank == 0:
                meta = {
                    "epoch": epoch,
                    "best_metric": "ciou",
                    "best_ciou": best_ciou,
                    "best_miou_at_best_ciou": best_miou,
                    "best_giou_at_best_ciou": best_giou,
                    "best_route_rate_at_best_ciou": best_rate,
                }
                torch.save(meta, os.path.join(args.log_dir, "meta_best_ciou.pth"))
                torch.save(
                    meta,
                    os.path.join(
                        args.log_dir,
                        "meta_log_best_ciou{:.3f}_rate{}_miou{:.3f}_giou{:.3f}.pth".format(
                            best_ciou,
                            best_rate,
                            best_miou,
                            best_giou,
                        ),
                    ),
                )
                print(
                    "[BEST cIoU CKPT] "
                    f"epoch={epoch}, "
                    f"best_cIoU={best_ciou:.4f}, "
                    f"mIoU_at_best={best_miou:.4f}, "
                    f"gIoU_at_best={best_giou:.4f}, "
                    f"best_rate={best_rate}"
                )

                if os.path.exists(best_save_dir):
                    shutil.rmtree(best_save_dir)

            safe_barrier()
            model_engine.save_checkpoint(best_save_dir)
            safe_barrier()

# ============================================================
# Train
# ============================================================

def train(
    train_loader,
    model,
    epoch,
    scheduler,
    writer,
    train_iter,
    args,
):
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")

    losses = AverageMeter("Loss", ":.4f")
    ce_losses = AverageMeter("CeLoss", ":.4f")
    mask_bce_losses = AverageMeter("MaskBCELoss", ":.4f")
    mask_dice_losses = AverageMeter("MaskDICELoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")
    query_mod_losses = AverageMeter("QueryAwareMoDLoss", ":.4f")

    sam_backbone_gflops_meter = AverageMeter("SAMBackbone-GFLOPs", ":.2f")
    router_gflops_meter = AverageMeter("Router-GFLOPs", ":.3f")
    total_gflops_meter = AverageMeter("Total-GFLOPs", ":.2f")
    saved_gflops_meter = AverageMeter("Saved-GFLOPs", ":.2f")
    saved_pct_meter = AverageMeter("Saved%", ":.2f")

    # Whole-epoch accumulators are deliberately separate from the progress
    # meters below, which reset every print interval.
    epoch_compute_by_capacity = defaultdict(lambda: {
        "count": 0.0,
        "sam_backbone_gflops": 0.0,
        "router_gflops": 0.0,
        "total_gflops": 0.0,
        "saved_gflops": 0.0,
        "saved_pct": 0.0,
    })

    progress = ProgressMeter(
        args.steps_per_epoch,
        [
            batch_time,
            losses,
            ce_losses,
            mask_losses,
            mask_bce_losses,
            mask_dice_losses,
            query_mod_losses,
            sam_backbone_gflops_meter,
            router_gflops_meter,
            total_gflops_meter,
            saved_gflops_meter,
            saved_pct_meter,
        ],
        prefix="Epoch: [{}]".format(epoch),
    )

    model.train()
    end = time.time()

    for global_step in range(args.steps_per_epoch):
        for _ in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                input_dict = next(train_iter)
            except Exception:
                # Do not restart the iterator here. Re-raise so the real
                # dataset/collate error is visible instead of being repeated.
                raise

            data_time.update(time.time() - end)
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

            # Multi-rate training: choose one routing rate per micro-batch.
            train_micro_step = (
                epoch * args.steps_per_epoch * args.grad_accumulation_steps
                + global_step * args.grad_accumulation_steps
                + _
            )
            train_route_rate = get_train_route_rate_for_step(
                args,
                train_micro_step,
                device=input_dict["images"].device,
            )

            if train_route_rate is not None:
                # One synced value is used by every rank for this micro-batch.
                # QueryMoD: value means routing/prune rate.
                # Vanilla MoD: value means capacity = allowed full-compute token fraction.
                if args.use_query_mod:
                    set_model_query_mod_rates(model, f"{train_route_rate:.3f}")
                elif args.use_vanilla_mod:
                    set_model_vanilla_mod_capacity(model, train_route_rate)
                    args.vanilla_mod_capacity = float(train_route_rate)

            output_dict = model(**input_dict)
            flops_stats = estimate_sam_gflops_from_query_mod_outputs(
                output_dict.get("query_mod_outputs", []),
                args,
            )

            loss = output_dict["loss"]
            ce_loss = output_dict["ce_loss"]
            mask_bce_loss = output_dict["mask_bce_loss"]
            mask_dice_loss = output_dict["mask_dice_loss"]
            mask_loss = output_dict["mask_loss"]
            query_mod_loss = output_dict.get("query_mod_loss", None)

            batch_size = input_dict["images"].size(0)

            losses.update(loss.item(), batch_size)
            ce_losses.update(ce_loss.item(), batch_size)
            mask_bce_losses.update(mask_bce_loss.item(), batch_size)
            mask_dice_losses.update(mask_dice_loss.item(), batch_size)
            mask_losses.update(mask_loss.item(), batch_size)
            sam_backbone_gflops_meter.update(flops_stats["sam_backbone_gflops"], batch_size)
            router_gflops_meter.update(flops_stats["router_gflops"], batch_size)
            total_gflops_meter.update(flops_stats["total_gflops"], batch_size)
            saved_gflops_meter.update(flops_stats["saved_gflops"], batch_size)
            saved_pct_meter.update(flops_stats["saved_pct"], batch_size)

            if args.use_vanilla_mod:
                active_capacity = (
                    float(train_route_rate)
                    if train_route_rate is not None
                    else float(args.vanilla_mod_capacity)
                )
                cap_key = rate_key(active_capacity)
                acc = epoch_compute_by_capacity[cap_key]
                acc["count"] += float(batch_size)
                for metric_name in (
                    "sam_backbone_gflops", "router_gflops", "total_gflops",
                    "saved_gflops", "saved_pct"
                ):
                    acc[metric_name] += float(flops_stats[metric_name]) * float(batch_size)

            if query_mod_loss is not None:
                query_mod_losses.update(query_mod_loss.item(), batch_size)

            # Normal backward.
            # Full zero-touch over all trainable parameters is too slow for InternVL3+SAM.
            # lm_head/embed_tokens should remain frozen to avoid the previous ZeRO bucket mismatch.
            model.backward(loss)
            model.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if global_step % args.print_freq == 0:
            if args.distributed:
                batch_time.all_reduce()
                data_time.all_reduce()
                losses.all_reduce()
                ce_losses.all_reduce()
                mask_bce_losses.all_reduce()
                mask_dice_losses.all_reduce()
                mask_losses.all_reduce()
                query_mod_losses.all_reduce()
                sam_backbone_gflops_meter.all_reduce()
                router_gflops_meter.all_reduce()
                total_gflops_meter.all_reduce()
                saved_gflops_meter.all_reduce()
                saved_pct_meter.all_reduce()

            if args.local_rank == 0:
                progress.display(global_step + 1)

                global_train_step = epoch * args.steps_per_epoch + global_step

                writer.add_scalar("train/loss", losses.avg, global_train_step)
                if "train_route_rate" in locals() and train_route_rate is not None:
                    writer.add_scalar(
                        "train/route_rate",
                        float(train_route_rate),
                        global_train_step,
                    )
                writer.add_scalar("train/ce_loss", ce_losses.avg, global_train_step)
                writer.add_scalar(
                    "train/mask_bce_loss",
                    mask_bce_losses.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/mask_dice_loss",
                    mask_dice_losses.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/mask_loss",
                    mask_losses.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/query_mod_loss",
                    query_mod_losses.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/estimated_sam_backbone_gflops",
                    sam_backbone_gflops_meter.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/estimated_router_gflops",
                    router_gflops_meter.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/estimated_total_gflops",
                    total_gflops_meter.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/estimated_saved_gflops",
                    saved_gflops_meter.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "train/estimated_sam_saved_pct",
                    saved_pct_meter.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "metrics/total_secs_per_batch",
                    batch_time.avg,
                    global_train_step,
                )
                writer.add_scalar(
                    "metrics/data_secs_per_batch",
                    data_time.avg,
                    global_train_step,
                )

                if scheduler is not None:
                    try:
                        curr_lr = scheduler.get_last_lr()
                        lr_value = (
                            curr_lr[0]
                            if isinstance(curr_lr, (list, tuple))
                            else curr_lr
                        )
                    except Exception:
                        if hasattr(model, "optimizer") and model.optimizer is not None:
                            lr_value = model.optimizer.param_groups[0]["lr"]
                        else:
                            lr_value = None

                    if lr_value is not None:
                        writer.add_scalar("train/lr", lr_value, global_train_step)

            batch_time.reset()
            data_time.reset()
            losses.reset()
            ce_losses.reset()
            mask_bce_losses.reset()
            mask_dice_losses.reset()
            mask_losses.reset()
            query_mod_losses.reset()
            sam_backbone_gflops_meter.reset()
            router_gflops_meter.reset()
            total_gflops_meter.reset()
            saved_gflops_meter.reset()
            saved_pct_meter.reset()

    # Report training compute separately for every capacity used in this epoch.
    # All metrics include router overhead in TOTAL and therefore in savings.
    if args.use_vanilla_mod and len(epoch_compute_by_capacity) > 0:
        rows = []
        for cap_key in sorted(epoch_compute_by_capacity, key=lambda x: float(x)):
            acc = epoch_compute_by_capacity[cap_key]
            values = [
                acc["count"],
                acc["sam_backbone_gflops"],
                acc["router_gflops"],
                acc["total_gflops"],
                acc["saved_gflops"],
                acc["saved_pct"],
            ]
            device = torch.device(
                f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu"
            )
            t = torch.tensor(values, dtype=torch.float64, device=device)
            if args.distributed and is_dist_avail_and_initialized():
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
            count = max(float(t[0].item()), 1e-12)
            row = {
                "capacity": float(cap_key),
                "sam_backbone_gflops": float(t[1].item() / count),
                "router_gflops": float(t[2].item() / count),
                "total_gflops": float(t[3].item() / count),
                "saved_gflops": float(t[4].item() / count),
                "saved_pct": float(t[5].item() / count),
            }
            rows.append(row)

        if args.local_rank == 0:
            print("\n" + "=" * 103)
            print(f"Vanilla MoD TRAIN compute by capacity — Epoch {epoch}")
            print("=" * 103)
            print(
                f"{'Capacity':>10} | {'SAM backbone':>13} | {'Router':>10} | "
                f"{'TOTAL':>10} | {'Saved':>10} | {'Saved %':>8}"
            )
            print("-" * 103)
            for row in rows:
                print(
                    f"{row['capacity']:10.3f} | "
                    f"{row['sam_backbone_gflops']:13.2f} | "
                    f"{row['router_gflops']:10.4f} | "
                    f"{row['total_gflops']:10.2f} | "
                    f"{row['saved_gflops']:10.2f} | "
                    f"{row['saved_pct']:7.2f}%"
                )
                cap_tag = rate_key(row["capacity"])
                for metric_name in (
                    "sam_backbone_gflops", "router_gflops", "total_gflops",
                    "saved_gflops", "saved_pct"
                ):
                    writer.add_scalar(
                        f"train_epoch/cap_{cap_tag}/{metric_name}",
                        row[metric_name],
                        epoch,
                    )
                append_metrics_csv(
                    args,
                    {
                        "epoch": epoch,
                        "split": "train_epoch",
                        "route_rate": f"cap_{cap_tag}",
                        "capacity": row["capacity"],
                        "sam_backbone_gflops": row["sam_backbone_gflops"],
                        "router_gflops": row["router_gflops"],
                        "total_gflops": row["total_gflops"],
                        "sam_gflops": row["total_gflops"],
                        "saved_gflops": row["saved_gflops"],
                        "saved_pct": row["saved_pct"],
                    },
                )
            print("=" * 103 + "\n")

    return train_iter


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def validate(
    val_loader,
    model_engine,
    epoch,
    writer,
    args,
    split_name="val",
    route_rate_label="train_rate",
):
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    sam_backbone_gflops_meter = AverageMeter("SAMBackbone-GFLOPs", ":.3f")
    router_gflops_meter = AverageMeter("Router-GFLOPs", ":.3f")
    total_gflops_meter = AverageMeter("Total-GFLOPs", ":.3f")
    saved_gflops_meter = AverageMeter("Saved-GFLOPs", ":.3f")
    saved_pct_meter = AverageMeter("Saved%", ":.3f")

    model_engine.eval()

    for input_dict in tqdm.tqdm(
        val_loader,
        desc=f"{split_name}/{route_rate_label}",
    ):
        torch.cuda.empty_cache()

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

        output_dict = model_engine(**input_dict)

        flops_stats = estimate_sam_gflops_from_query_mod_outputs(
            output_dict.get("query_mod_outputs", []),
            args,
        )

        batch_size = input_dict["images"].size(0)
        sam_backbone_gflops_meter.update(flops_stats["sam_backbone_gflops"], batch_size)
        router_gflops_meter.update(flops_stats["router_gflops"], batch_size)
        total_gflops_meter.update(flops_stats["total_gflops"], batch_size)
        saved_gflops_meter.update(flops_stats["saved_gflops"], batch_size)
        saved_pct_meter.update(flops_stats["saved_pct"], batch_size)

        pred_masks = output_dict["pred_masks"]
        masks_list = output_dict["gt_masks"][0].int()
        output_list = (pred_masks[0] > 0).int()

        assert len(pred_masks) == 1

        intersection, union, acc_iou = 0.0, 0.0, 0.0

        for mask_i, output_i in zip(masks_list, output_list):
            intersection_i, union_i, _ = intersectionAndUnionGPU(
                output_i.contiguous().clone(),
                mask_i.contiguous(),
                2,
                ignore_index=255,
            )
            intersection += intersection_i
            union += union_i
            acc_iou += intersection_i / (union_i + 1e-5)
            acc_iou[union_i == 0] += 1.0

        intersection = intersection.cpu().numpy()
        union = union.cpu().numpy()
        acc_iou = acc_iou.cpu().numpy() / masks_list.shape[0]

        intersection_meter.update(intersection)
        union_meter.update(union)
        acc_iou_meter.update(acc_iou, n=masks_list.shape[0])

    if args.distributed:
        intersection_meter.all_reduce()
        union_meter.all_reduce()
        acc_iou_meter.all_reduce()
        sam_backbone_gflops_meter.all_reduce()
        router_gflops_meter.all_reduce()
        total_gflops_meter.all_reduce()
        saved_gflops_meter.all_reduce()
        saved_pct_meter.all_reduce()

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)

    bg_iou = float(iou_class[0]) if len(iou_class) > 0 else 0.0
    fg_iou = float(iou_class[1]) if len(iou_class) > 1 else 0.0

    ciou = fg_iou
    giou = float(acc_iou_meter.avg[1]) if len(acc_iou_meter.avg) > 1 else 0.0

    valid_classes = union_meter.sum > 0
    if valid_classes.sum() > 0:
        miou = float(iou_class[valid_classes].mean())
    else:
        miou = 0.0

    metrics = {
        "giou": giou,
        "ciou": ciou,
        "miou": miou,
        "bg_iou": bg_iou,
        "fg_iou": fg_iou,
        "sam_backbone_gflops": float(sam_backbone_gflops_meter.avg),
        "router_gflops": float(router_gflops_meter.avg),
        "total_gflops": float(total_gflops_meter.avg),
        "sam_gflops": float(total_gflops_meter.avg),
        "saved_gflops": float(saved_gflops_meter.avg),
        "saved_pct": float(saved_pct_meter.avg),
    }

    # Make validation GFLOPs reporting internally consistent.
    baseline = float(args.baseline_sam_gflops)
    metrics["saved_gflops"] = baseline - metrics["total_gflops"]
    metrics["saved_pct"] = 100.0 * metrics["saved_gflops"] / max(baseline, 1e-8)

    if args.local_rank == 0:
        tb_prefix = f"{split_name}/{route_rate_label}"

        writer.add_scalar(f"{tb_prefix}/giou", giou, epoch)
        writer.add_scalar(f"{tb_prefix}/ciou", ciou, epoch)
        writer.add_scalar(f"{tb_prefix}/miou", miou, epoch)
        writer.add_scalar(f"{tb_prefix}/bg_iou", bg_iou, epoch)
        writer.add_scalar(f"{tb_prefix}/fg_iou", fg_iou, epoch)
        writer.add_scalar(
            f"{tb_prefix}/estimated_sam_backbone_gflops",
            metrics["sam_backbone_gflops"],
            epoch,
        )
        writer.add_scalar(
            f"{tb_prefix}/estimated_router_gflops",
            metrics["router_gflops"],
            epoch,
        )
        writer.add_scalar(
            f"{tb_prefix}/estimated_total_gflops",
            metrics["total_gflops"],
            epoch,
        )
        writer.add_scalar(
            f"{tb_prefix}/estimated_saved_gflops",
            metrics["saved_gflops"],
            epoch,
        )
        writer.add_scalar(
            f"{tb_prefix}/estimated_saved_pct",
            metrics["saved_pct"],
            epoch,
        )

        print(
            f"[{split_name}/{route_rate_label}] "
            f"gIoU={giou:.4f}, "
            f"cIoU={ciou:.4f}, "
            f"mIoU={miou:.4f}, "
            f"bgIoU={bg_iou:.4f}, "
            f"fgIoU={fg_iou:.4f}, "
            f"SAM_backbone_GFLOPs={metrics['sam_backbone_gflops']:.2f}, "
            f"router_GFLOPs={metrics['router_gflops']:.4f}, "
            f"TOTAL_GFLOPs={metrics['total_gflops']:.2f}, "
            f"saved={metrics['saved_gflops']:.2f} "
            f"({metrics['saved_pct']:.2f}%)"
        )

        append_metrics_csv(
            args,
            {
                "epoch": epoch,
                "split": split_name,
                "route_rate": route_rate_label,
                "capacity": (
                    float(route_rate_label.replace("cap_", ""))
                    if route_rate_label.startswith("cap_")
                    else ""
                ),
                **metrics,
            },
        )

    return metrics


@torch.no_grad()
def validate_route_rate_sweep(
    val_loader,
    model_engine,
    epoch,
    writer,
    args,
):
    rates = parse_float_list(args.eval_route_rates)
    assert len(rates) > 0, "--eval_route_rates is empty."

    if args.use_vanilla_mod:
        original_value = get_model_vanilla_mod_capacity(model_engine, args)
        sweep_kind = "capacity"
    else:
        original_value = get_model_query_mod_rates(model_engine, args)
        sweep_kind = "route_rate"

    results = {}
    for value in rates:
        key = rate_key(value)

        if args.use_vanilla_mod:
            changed = set_model_vanilla_mod_capacity(model_engine, value)
            args.vanilla_mod_capacity = float(value)
            label = f"cap_{key}"
        else:
            changed = set_model_query_mod_rates(model_engine, f"{value:.3f}")
            label = f"rate_{key}"

        safe_barrier()

        if args.local_rank == 0:
            print(
                f"\n[Routing sweep] epoch={epoch}, "
                f"{sweep_kind}={key}, changed_configs={changed}"
            )

        metrics = validate(
            val_loader=val_loader,
            model_engine=model_engine,
            epoch=epoch,
            writer=writer,
            args=args,
            split_name="val_sweep",
            route_rate_label=label,
        )
        results[key] = metrics

    if args.local_rank == 0:
        print("\n" + "=" * 126)
        print(f"Routing VALIDATION sweep — Epoch {epoch} ({sweep_kind})")
        print("=" * 126)
        print(
            f"{'Capacity/Rate':>13} | {'SAM backbone':>13} | {'Router':>10} | "
            f"{'TOTAL':>10} | {'Saved':>10} | {'Saved %':>8} | "
            f"{'cIoU':>8} | {'gIoU':>8} | {'mIoU':>8}"
        )
        print("-" * 126)
        for key in sorted(results, key=lambda x: float(x)):
            m = results[key]
            print(
                f"{float(key):13.3f} | "
                f"{m['sam_backbone_gflops']:13.2f} | "
                f"{m['router_gflops']:10.4f} | "
                f"{m['total_gflops']:10.2f} | "
                f"{m['saved_gflops']:10.2f} | "
                f"{m['saved_pct']:7.2f}% | "
                f"{m['ciou']:8.4f} | {m['giou']:8.4f} | {m['miou']:8.4f}"
            )
        print("=" * 126 + "\n")

    # Restore training routing config after sweep.
    if args.use_vanilla_mod:
        set_model_vanilla_mod_capacity(model_engine, original_value)
        args.vanilla_mod_capacity = float(original_value)
    else:
        set_model_query_mod_rates(model_engine, str(original_value))

    safe_barrier()
    return results


if __name__ == "__main__":
    main(sys.argv[1:])
