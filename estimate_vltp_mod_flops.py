import argparse
import math


def parse_int_list(x):
    if x is None or len(x.strip()) == 0:
        return []
    return [int(v.strip()) for v in x.split(",") if len(v.strip()) > 0]


def parse_float_list(x):
    if x is None or len(x.strip()) == 0:
        return []
    return [float(v.strip()) for v in x.split(",") if len(v.strip()) > 0]


def linear_macs(tokens, in_dim, out_dim):
    return tokens * in_dim * out_dim


def global_block_macs(N, C):
    """
    SAM global-attention ViT block MACs.

    Convention:
        1 multiply-add = 1 MAC/FLOP unit,
        same style commonly used in ViT/SAM GFLOPs reporting.

    Components:
        qkv + proj: 4 * N * C^2
        attention QK + AV: 2 * N^2 * C
        MLP ratio 4: 8 * N * C^2
    """
    qkv_proj = 4 * N * C * C
    attn = 2 * N * N * C
    mlp = 8 * N * C * C
    return qkv_proj + attn + mlp


def window_block_macs(H, W, C, window_size):
    """
    SAM window-attention block MACs.

    SAM pads 64x64 to 70x70 for window_size=14.
    Attention is computed on padded windows.
    MLP is applied after unpartitioning to original H*W tokens.
    """
    N = H * W

    Hp = math.ceil(H / window_size) * window_size
    Wp = math.ceil(W / window_size) * window_size

    Np = Hp * Wp
    num_windows = (Hp // window_size) * (Wp // window_size)
    M = window_size * window_size

    qkv_proj = 4 * Np * C * C
    attn = 2 * num_windows * M * M * C
    mlp = 8 * N * C * C

    return qkv_proj + attn + mlp


def mod_window_block_macs(H, W, C, window_size, prune_rate, context_mode):
    """
    True MoD window-attention block MACs.

    Matches current implementation:
      selected tokens:
          q/k/v/proj + attention + MLP
      skipped tokens:
          residual identity
    """
    Hp = math.ceil(H / window_size) * window_size
    Wp = math.ceil(W / window_size) * window_size

    num_windows = (Hp // window_size) * (Wp // window_size)
    M = window_size * window_size

    Kq = max(1, int((1.0 - prune_rate) * M))

    if context_mode == "all":
        Kkv = M
    elif context_mode == "selected":
        Kkv = Kq
    else:
        raise ValueError(f"Unknown context_mode: {context_mode}")

    q_linear = num_windows * Kq * C * C
    k_linear = num_windows * Kkv * C * C
    v_linear = num_windows * Kkv * C * C
    proj = num_windows * Kq * C * C

    attn = num_windows * 2 * Kq * Kkv * C

    # IMPORTANT: your MoD code still applies the MLP to selected tokens.
    mlp = num_windows * 8 * Kq * C * C

    return q_linear + k_linear + v_linear + proj + attn + mlp

def mod_global_block_macs(N, C, keep_tokens, context_mode):
    """
    True MoD global block.

    Important tokens:
        go through q, attention, proj, MLP.

    Unimportant tokens:
        residual/identity skip.

    context_mode='all':
        selected Q tokens attend to all image tokens as K/V.
        K/V linear is computed for all N tokens.

    context_mode='selected':
        selected Q tokens attend only to selected tokens.
        K/V linear is computed only for selected tokens.
    """
    Kq = keep_tokens

    if context_mode == "all":
        Kkv = N
    elif context_mode == "selected":
        Kkv = Kq
    else:
        raise ValueError(f"Unknown context_mode: {context_mode}")

    q_linear = Kq * C * C
    k_linear = Kkv * C * C
    v_linear = Kkv * C * C
    proj = Kq * C * C

    attn = 2 * Kq * Kkv * C
    mlp = 8 * Kq * C * C

    return q_linear + k_linear + v_linear + proj + attn + mlp


def patch_embed_macs(H, W, C, patch_size, in_chans=3):
    """
    Patch embedding conv:
        output grid H x W
        kernel patch_size x patch_size
        output dim C
    """
    return H * W * C * in_chans * patch_size * patch_size


def neck_macs(H, W, C, out_chans=256):
    """
    SAM neck:
        1x1 conv: C -> 256
        3x3 conv: 256 -> 256
    """
    conv1 = H * W * C * out_chans
    conv2 = H * W * out_chans * out_chans * 3 * 3
    return conv1 + conv2


def estimate(args):
    grid = args.image_size // args.patch_size
    H = W = grid
    N = H * W
    C = args.embed_dim

    global_layers = set(parse_int_list(args.global_layers))
    mod_layers = set(parse_int_list(args.mod_layers))

    prune_rates = parse_float_list(args.prune_rates)
    mod_layers_sorted = sorted(list(mod_layers))

    if len(prune_rates) == 1 and len(mod_layers_sorted) > 1:
        prune_rates = prune_rates * len(mod_layers_sorted)

    if len(prune_rates) != len(mod_layers_sorted):
        raise ValueError(
            f"mod_layers and prune_rates length mismatch: "
            f"{mod_layers_sorted} vs {prune_rates}"
        )

    prune_rate_map = {
        layer: rate for layer, rate in zip(mod_layers_sorted, prune_rates)
    }

    patch = patch_embed_macs(H, W, C, args.patch_size)
    neck = neck_macs(H, W, C, args.out_chans)

    baseline_blocks = 0
    mod_blocks = 0

    per_block_rows = []

    for layer_idx in range(1, args.depth + 1):
        if layer_idx in global_layers:
            base = global_block_macs(N, C)
            block_type = "global"
        else:
            base = window_block_macs(H, W, C, args.window_size)
            block_type = "window"

        baseline_blocks += base

        if args.use_mod and layer_idx in mod_layers:
            prune_rate = prune_rate_map[layer_idx]

            if layer_idx in global_layers:
                keep_tokens = max(1, int((1.0 - prune_rate) * N))
                routed = mod_global_block_macs(
                    N=N,
                    C=C,
                    keep_tokens=keep_tokens,
                    context_mode=args.context_mode,
                )
            else:
                M = args.window_size * args.window_size
                Hp = math.ceil(H / args.window_size) * args.window_size
                Wp = math.ceil(W / args.window_size) * args.window_size
                num_windows = (Hp // args.window_size) * (Wp // args.window_size)

                keep_per_window = max(1, int((1.0 - prune_rate) * M))
                keep_tokens = keep_per_window * num_windows

                routed = mod_window_block_macs(
                    H=H,
                    W=W,
                    C=C,
                    window_size=args.window_size,
                    prune_rate=prune_rate,
                    context_mode=args.context_mode,
                )

            active = True
        else:
            prune_rate = None
            keep_tokens = N
            routed = base
            active = False

        mod_blocks += routed

        per_block_rows.append(
            {
                "layer": layer_idx,
                "type": block_type,
                "mod": active,
                "prune_rate": prune_rate,
                "keep": keep_tokens,
                "skip": N - keep_tokens if active else 0,
                "baseline_g": base / 1e9,
                "routed_g": routed / 1e9,
                "saved_g": (base - routed) / 1e9,
            }
        )

    baseline_total = baseline_blocks + patch + neck
    mod_total = mod_blocks + patch + neck

    saved = baseline_total - mod_total
    saved_pct = 100.0 * saved / baseline_total

    print("=" * 100)
    print("SAM ViT FLOPs estimate")
    print("=" * 100)
    print(f"image_size:      {args.image_size}")
    print(f"patch_size:      {args.patch_size}")
    print(f"grid:            {H} x {W}")
    print(f"tokens N:        {N}")
    print(f"embed_dim C:     {C}")
    print(f"depth:           {args.depth}")
    print(f"window_size:     {args.window_size}")
    print(f"global_layers:   {sorted(list(global_layers))}")
    print(f"mod_layers:      {sorted(list(mod_layers))}")
    print(f"context_mode:    {args.context_mode}")
    print(f"use_mod:         {args.use_mod}")
    print("-" * 100)
    print(f"Patch embed:     {patch / 1e9:.3f} GFLOPs")
    print(f"ViT blocks base: {baseline_blocks / 1e9:.3f} GFLOPs")
    print(f"Neck:            {neck / 1e9:.3f} GFLOPs")
    print("-" * 100)
    print(f"Baseline total:  {baseline_total / 1e9:.3f} GFLOPs")
    print(f"MoD total:       {mod_total / 1e9:.3f} GFLOPs")
    print(f"Saved:           {saved / 1e9:.3f} GFLOPs")
    print(f"Saved percent:   {saved_pct:.2f}%")
    print("=" * 100)

    print("\nPer-block summary:")
    print(
        f"{'Layer':>5} {'Type':>8} {'MoD':>5} {'Keep':>8} {'Skip':>8} "
        f"{'BaseG':>12} {'RoutedG':>12} {'SavedG':>12}"
    )

    for row in per_block_rows:
        if row["type"] == "global" or row["mod"]:
            print(
                f"{row['layer']:>5} "
                f"{row['type']:>8} "
                f"{str(row['mod']):>5} "
                f"{row['keep']:>8} "
                f"{row['skip']:>8} "
                f"{row['baseline_g']:>12.3f} "
                f"{row['routed_g']:>12.3f} "
                f"{row['saved_g']:>12.3f}"
            )

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--embed_dim", default=1280, type=int)
    parser.add_argument("--depth", default=32, type=int)
    parser.add_argument("--window_size", default=14, type=int)
    parser.add_argument("--out_chans", default=256, type=int)

    # 1-based SAM ViT-H global blocks.
    parser.add_argument("--global_layers", default="8,16,24,32", type=str)

    # Your active MoD layers.
    parser.add_argument("--mod_layers", default="16,24", type=str)
    parser.add_argument("--prune_rates", default="0.5,0.5", type=str)

    parser.add_argument("--context_mode", default="all", choices=["all", "selected"])
    parser.add_argument("--use_mod", action="store_true", default=False)

    args = parser.parse_args()
    estimate(args)


if __name__ == "__main__":
    main()