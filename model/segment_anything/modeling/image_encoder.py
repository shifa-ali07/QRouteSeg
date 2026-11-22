# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Tuple, Type
from model.query_aware_mod_router import topk_keep_mask
from model.mod_lora_router import topk_keep_mask_from_capacity
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from .common import LayerNorm2d, MLPBlock



def _env_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name, "1" if default else "0").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _sam_mod_block_checkpoint_enabled() -> bool:
    return _env_flag("SAM_MOD_BLOCK_CHECKPOINT", True)


def _sam_global_attention_chunk_size(num_queries: int) -> int:
    try:
        chunk = int(os.environ.get("SAM_GLOBAL_ATTN_CHUNK_SIZE", "256"))
    except ValueError:
        chunk = 256
    return max(1, min(int(num_queries), chunk))


def _efficient_gathered_rel_pos_bias(
    q: torch.Tensor,
    Rh: torch.Tensor,
    Rw: torch.Tensor,
    q_coords: torch.Tensor,
    k_coords: torch.Tensor,
) -> torch.Tensor:
    """
    Exact gathered SAM decomposed relative-position bias without materializing
    [Q, K, head_dim] tensors.

    The previous selected-K/V implementation formed
        Rh[q_h, k_h] + Rw[q_w, k_w] -> [Q, K, D]
    which becomes very large at 70-100% capacity.  This version first contracts
    q against the H/W relative-position tables and only then gathers the key
    coordinates, reducing the temporary from O(Q*K*D) to O(Q*(H+W) + Q*K).
    The mathematics is unchanged.
    """
    qh = q_coords[:, 0].long()
    qw = q_coords[:, 1].long()
    kh = k_coords[:, 0].long()
    kw = k_coords[:, 1].long()

    rel_h_q = Rh.index_select(0, qh)  # [Q, H, D]
    rel_w_q = Rw.index_select(0, qw)  # [Q, W, D]

    bias_h_grid = torch.einsum("bqd,qhd->bqh", q, rel_h_q)
    bias_w_grid = torch.einsum("bqd,qwd->bqw", q, rel_w_q)

    bias_h = bias_h_grid.index_select(-1, kh)
    bias_w = bias_w_grid.index_select(-1, kw)
    return bias_h + bias_w


def add_gathered_decomposed_rel_pos(
    attn: torch.Tensor,
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_coords: torch.Tensor,
    k_coords: torch.Tensor,
    full_hw: Tuple[int, int],
) -> torch.Tensor:
    """Exact gathered SAM decomposed relative-position bias."""
    H, W = full_hw
    Rh = get_rel_pos(H, H, rel_pos_h).to(device=q.device, dtype=q.dtype)
    Rw = get_rel_pos(W, W, rel_pos_w).to(device=q.device, dtype=q.dtype)
    return attn + _efficient_gathered_rel_pos_bias(q, Rh, Rw, q_coords, k_coords)


def selected_query_global_attention(
    attn_mod: nn.Module,
    x_q: torch.Tensor,
    x_kv: torch.Tensor,
    q_coords: torch.Tensor,
    kv_coords: torch.Tensor,
    full_hw: Tuple[int, int],
) -> torch.Tensor:
    """
    Memory-efficient SAM global attention for selected queries.

    Query chunking is mathematically exact because softmax normalization is over
    keys independently for every query.  Q/K/V projections are still computed
    only once.  During training, each query chunk is activation-checkpointed so
    70%, 80%, 90%, and 100% capacities do not retain a full KxK attention map.
    """
    B, Kq, C = x_q.shape
    Nk = x_kv.shape[1]
    num_heads = attn_mod.num_heads
    head_dim = C // num_heads

    # Selected-context Q/K/V are the same tensor: one fused QKV projection only.
    if x_kv is x_q:
        qkv = attn_mod.qkv(x_q)
        q = qkv[..., :C]
        k = qkv[..., C : 2 * C]
        v = qkv[..., 2 * C :]
    else:
        qkv_q = attn_mod.qkv(x_q)
        qkv_kv = attn_mod.qkv(x_kv)
        q = qkv_q[..., :C]
        k = qkv_kv[..., C : 2 * C]
        v = qkv_kv[..., 2 * C :]

    q = q.reshape(B, Kq, num_heads, head_dim).permute(0, 2, 1, 3)
    k = k.reshape(B, Nk, num_heads, head_dim).permute(0, 2, 1, 3)
    v = v.reshape(B, Nk, num_heads, head_dim).permute(0, 2, 1, 3)

    q = q.reshape(B * num_heads, Kq, head_dim)
    k = k.reshape(B * num_heads, Nk, head_dim)
    v = v.reshape(B * num_heads, Nk, head_dim)

    use_rel_pos = bool(getattr(attn_mod, "use_rel_pos", False))
    if use_rel_pos:
        H, W = full_hw
        Rh = get_rel_pos(H, H, attn_mod.rel_pos_h).to(device=q.device, dtype=q.dtype)
        Rw = get_rel_pos(W, W, attn_mod.rel_pos_w).to(device=q.device, dtype=q.dtype)
    else:
        # Zero-sized placeholders let the checkpointed chunk function keep one
        # fixed tensor-only signature.
        Rh = q.new_empty((0, 0, 0))
        Rw = q.new_empty((0, 0, 0))

    chunk_size = _sam_global_attention_chunk_size(Kq)
    use_chunk_checkpoint = (
        attn_mod.training
        and torch.is_grad_enabled()
        and _env_flag("SAM_GLOBAL_ATTN_CHUNK_CHECKPOINT", True)
    )

    out_chunks = []
    for s in range(0, Kq, chunk_size):
        e = min(s + chunk_size, Kq)
        q_s = q[:, s:e, :]
        q_coords_s = q_coords[s:e]

        def _chunk_forward(
            q_chunk, k_all, v_all, Rh_all, Rw_all, q_coords_chunk, k_coords_all
        ):
            logits = (q_chunk * attn_mod.scale) @ k_all.transpose(-2, -1)
            if use_rel_pos:
                logits = logits + _efficient_gathered_rel_pos_bias(
                    q_chunk, Rh_all, Rw_all, q_coords_chunk, k_coords_all
                )
            probs = logits.softmax(dim=-1)
            return probs @ v_all

        if use_chunk_checkpoint and (q_s.requires_grad or k.requires_grad or v.requires_grad):
            out_s = torch_checkpoint(
                _chunk_forward,
                q_s,
                k,
                v,
                Rh,
                Rw,
                q_coords_s,
                kv_coords,
                use_reentrant=False,
            )
        else:
            out_s = _chunk_forward(q_s, k, v, Rh, Rw, q_coords_s, kv_coords)
        out_chunks.append(out_s)

    out = torch.cat(out_chunks, dim=1)
    out = (
        out.reshape(B, num_heads, Kq, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(B, Kq, C)
    )
    return attn_mod.proj(out)


def query_aware_mod_global_block_forward(
    blk: nn.Module,
    x: torch.Tensor,
    keep_mask: torch.Tensor,
    context_mode: str = "all",
    router_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    True query-aware MoD forward for SAM global-attention blocks.

    Important tokens:
        norm1 -> attention -> residual -> norm2 -> MLP -> residual

    Unimportant tokens:
        skip the block and remain unchanged.

    Args:
        blk: SAM ViT Block. Should have window_size == 0.
        x: [B, H, W, C]
        keep_mask: [B, H*W] bool
        context_mode:
            "all": selected query tokens attend to all tokens as K/V.
            "selected": selected query tokens attend only to selected tokens.
    """
    B, H, W, C = x.shape
    N = H * W

    assert blk.window_size == 0, (
        "query_aware_mod_global_block_forward should first be used only "
        "on SAM global-attention blocks."
    )

    # Your LISA get_visual_embs() calls the SAM image encoder one image at a time.
    # This implementation assumes B=1 for simple and safe gather/scatter.
    assert B == 1, "Expected B=1 because get_visual_embs() loops over images."

    device = x.device

    coords_h, coords_w = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij",
    )
    coords = torch.stack([coords_h, coords_w], dim=-1).view(N, 2)

    x_seq = x.reshape(B, N, C)

    keep_idx = keep_mask[0].nonzero(as_tuple=False).flatten()

    if keep_idx.numel() == 0:
        return x

    # Token-wise norm, safe to compute for all tokens.
    x_norm_all = blk.norm1(x_seq)

    x_q = x_norm_all[:, keep_idx, :]
    q_coords = coords[keep_idx]

    if context_mode == "all":
        # Safer for segmentation: important tokens still see the whole image.
        x_kv = x_norm_all
        kv_coords = coords
    elif context_mode == "selected":
        # Faster but more aggressive.
        x_kv = x_q
        kv_coords = q_coords
    else:
        raise ValueError(f"Unknown context_mode: {context_mode}")

    attn_out = selected_query_global_attention(
        attn_mod=blk.attn,
        x_q=x_q,
        x_kv=x_kv,
        q_coords=q_coords,
        kv_coords=kv_coords,
        full_hw=(H, W),
    )

    # Residual update only for selected / important tokens.
    base_selected = x_seq[:, keep_idx, :]
    candidate_selected = base_selected + attn_out
    candidate_selected = candidate_selected + blk.mlp(blk.norm2(candidate_selected))

    # Vanilla MoD needs the selected router scores to influence the output,
    # otherwise hard top-k gives the router almost no useful gradient.
    # Query-aware/VLTP-style use can leave router_weights=None because it has
    # an explicit auxiliary routing loss.
    if router_weights is not None:
        gate = router_weights[:, keep_idx].unsqueeze(-1).to(candidate_selected.dtype)
        x_selected = base_selected + gate * (candidate_selected - base_selected)
    else:
        x_selected = candidate_selected

    # Unimportant tokens remain unchanged: residual/identity path.
    out = x_seq.clone()
    out[:, keep_idx, :] = x_selected

    return out.reshape(B, H, W, C)


def window_partition_with_pad_value(
    x: torch.Tensor,
    window_size: int,
    pad_value: float = 0.0,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Same as window_partition(), but allows custom padding value.
    Useful for score maps where padded positions should not be selected.
    """
    B, H, W, C = x.shape

    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size

    if pad_h > 0 or pad_w > 0:
        x = F.pad(
            x,
            (0, 0, 0, pad_w, 0, pad_h),
            value=pad_value,
        )

    Hp, Wp = H + pad_h, W + pad_w

    x = x.reshape(
        B,
        Hp // window_size,
        window_size,
        Wp // window_size,
        window_size,
        C,
    )
    windows = (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size, window_size, C)
    )

    return windows, (Hp, Wp)


def selected_query_window_attention(
    attn_mod: nn.Module,
    x_q: torch.Tensor,
    x_kv: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """
    Window-attention version of query-aware MoD.

    Args:
        x_q:   [Bwin, Kq, C] selected/important query tokens
        x_kv:  [Bwin, Nk, C] context tokens
        q_idx: [Bwin, Kq] local flattened indices in window
        kv_idx:
            [Nk] if all windows use all local tokens as K/V
            [Bwin, Nk] if selected K/V is used
        window_size: SAM window size, usually 14

    Returns:
        out: [Bwin, Kq, C]
    """
    Bwin, Kq, C = x_q.shape
    Nk = x_kv.shape[1]

    num_heads = attn_mod.num_heads
    head_dim = C // num_heads

    # Use the qkv module directly instead of manually reading qkv.weight.
    # This is important because qkv may be wrapped by LoRA; calling the module
    # includes the low-rank update, while F.linear(weight) would bypass it.
    # In selected-context mode x_kv is exactly x_q.  Compute fused QKV once
    # instead of running the same projection twice on the same selected tokens.
    if x_kv is x_q:
        qkv = attn_mod.qkv(x_q)
        q = qkv[..., :C]
        k = qkv[..., C : 2 * C]
        v = qkv[..., 2 * C :]
    else:
        qkv_q = attn_mod.qkv(x_q)
        qkv_kv = attn_mod.qkv(x_kv)
        q = qkv_q[..., :C]
        k = qkv_kv[..., C : 2 * C]
        v = qkv_kv[..., 2 * C :]

    q = q.reshape(Bwin, Kq, num_heads, head_dim).permute(0, 2, 1, 3)
    k = k.reshape(Bwin, Nk, num_heads, head_dim).permute(0, 2, 1, 3)
    v = v.reshape(Bwin, Nk, num_heads, head_dim).permute(0, 2, 1, 3)

    attn = (q * attn_mod.scale) @ k.transpose(-2, -1)

    if getattr(attn_mod, "use_rel_pos", False):
        Rh = get_rel_pos(
            window_size,
            window_size,
            attn_mod.rel_pos_h,
        ).to(device=q.device, dtype=q.dtype)

        Rw = get_rel_pos(
            window_size,
            window_size,
            attn_mod.rel_pos_w,
        ).to(device=q.device, dtype=q.dtype)

        qh = (q_idx // window_size).long()
        qw = (q_idx % window_size).long()

        if kv_idx.dim() == 1:
            kh = (kv_idx // window_size).long()
            kw = (kv_idx % window_size).long()

            rel_h = Rh[qh.unsqueeze(-1), kh.view(1, 1, Nk)]
            rel_w = Rw[qw.unsqueeze(-1), kw.view(1, 1, Nk)]
        else:
            kh = (kv_idx // window_size).long()
            kw = (kv_idx % window_size).long()

            rel_h = Rh[qh.unsqueeze(-1), kh.unsqueeze(1)]
            rel_w = Rw[qw.unsqueeze(-1), kw.unsqueeze(1)]

        rel = rel_h + rel_w
        rel_bias = torch.einsum("bhqd,bqkd->bhqk", q, rel)

        attn = attn + rel_bias

    attn = attn.softmax(dim=-1)

    out = attn @ v
    out = (
        out.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(Bwin, Kq, C)
    )

    out = attn_mod.proj(out)

    return out


def query_aware_mod_window_block_forward(
    blk: nn.Module,
    x: torch.Tensor,
    scores: torch.Tensor,
    prune_rate: float,
    context_mode: str = "all",
    router_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    True query-aware MoD for SAM window-attention blocks.

    Important tokens inside each local window:
        norm1 -> window attention -> residual -> norm2 -> MLP -> residual

    Unimportant tokens:
        skip the block and remain unchanged.

    Args:
        blk: SAM ViT Block with blk.window_size > 0
        x: [B, H, W, C]
        scores: [B, H*W] query-specific router scores
        prune_rate: 0.5 means keep 50% per window
        context_mode:
            "all": selected Q tokens attend to all tokens inside same window
            "selected": selected Q tokens attend only selected tokens inside same window

    Returns:
        x_out: [B, H, W, C]
        keep_mask: [B, H*W] bool
    """
    B, H, W, C = x.shape
    N = H * W

    assert blk.window_size > 0, "This function is only for window-attention blocks."

    Ws = blk.window_size
    Nw = Ws * Ws

    shortcut = x

    # Token-wise norm before window attention, same as original SAM block.
    x_norm = blk.norm1(x)

    x_windows, pad_hw = window_partition(x_norm, Ws)
    shortcut_windows, _ = window_partition(shortcut, Ws)

    xw = x_windows.reshape(-1, Nw, C)
    sw = shortcut_windows.reshape(-1, Nw, C)

    # Partition score map into the same windows.
    score_hw = scores.reshape(B, H, W, 1)
    score_windows, _ = window_partition_with_pad_value(
        score_hw,
        Ws,
        pad_value=-1e4,
    )
    score_windows = score_windows.reshape(-1, Nw)

    keep_num = max(1, int((1.0 - prune_rate) * Nw))

    keep_idx = score_windows.topk(keep_num, dim=1).indices  # [Bwin, K]
    Bwin, K = keep_idx.shape

    gather_idx = keep_idx.unsqueeze(-1).expand(-1, -1, C)

    x_q = torch.gather(xw, dim=1, index=gather_idx)
    shortcut_q = torch.gather(sw, dim=1, index=gather_idx)

    if context_mode == "all":
        x_kv = xw
        kv_idx = torch.arange(Nw, device=x.device)
    elif context_mode == "selected":
        x_kv = x_q
        kv_idx = keep_idx
    else:
        raise ValueError(f"Unknown context_mode: {context_mode}")

    attn_out = selected_query_window_attention(
        attn_mod=blk.attn,
        x_q=x_q,
        x_kv=x_kv,
        q_idx=keep_idx,
        kv_idx=kv_idx,
        window_size=Ws,
    )

    # Residual update only for selected tokens.
    candidate = shortcut_q + attn_out
    candidate = candidate + blk.mlp(blk.norm2(candidate))

    # For vanilla MoD, use selected router probabilities as gates so the router
    # receives gradient through the selected token updates.
    if router_weights is not None:
        weight_hw = router_weights.reshape(B, H, W, 1)
        weight_windows, _ = window_partition_with_pad_value(
            weight_hw,
            Ws,
            pad_value=0.0,
        )
        weight_windows = weight_windows.reshape(-1, Nw)
        gate = torch.gather(weight_windows, dim=1, index=keep_idx).unsqueeze(-1)
        gate = gate.to(candidate.dtype)
        selected = shortcut_q + gate * (candidate - shortcut_q)
    else:
        selected = candidate

    # Unimportant tokens stay unchanged.
    out_w = sw.clone()
    out_w.scatter_(dim=1, index=gather_idx, src=selected)

    out_windows = out_w.reshape(-1, Ws, Ws, C)

    x_out = window_unpartition(
        out_windows,
        Ws,
        pad_hw,
        (H, W),
    )

    # Build keep mask for logging/debugging.
    keep_w = torch.zeros_like(score_windows, dtype=torch.bool)
    keep_w.scatter_(dim=1, index=keep_idx, src=torch.ones_like(keep_idx, dtype=torch.bool))

    keep_windows = keep_w.reshape(-1, Ws, Ws, 1).float()
    keep_hw = window_unpartition(
        keep_windows,
        Ws,
        pad_hw,
        (H, W),
    )
    keep_mask = keep_hw.reshape(B, N).bool()

    return x_out, keep_mask


def vanilla_mod_window_block_forward(
    blk: nn.Module,
    x: torch.Tensor,
    keep_mask: torch.Tensor,
    context_mode: str = "selected",
    router_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Vanilla MoD forward for a SAM window-attention block using ONE GLOBAL
    image-level top-k mask.

    The router selects K tokens over the full H*W sequence before window
    partitioning.  Window partitioning only determines which selected tokens
    can interact through SAM's native local attention; it never creates a
    separate per-window token budget.  Consequently, a 64x64 grid at 12.5%
    capacity processes exactly 512 tokens in every routed block.

    Windows can contain different numbers of selected tokens.  To retain
    vectorization, windows with the same selected-token count are processed
    together.  Windows with zero selected tokens are pure residual bypasses.
    """
    B, H, W, C = x.shape
    N = H * W
    assert blk.window_size > 0, "This function is only for window-attention blocks."
    assert B == 1, "Expected B=1 because get_visual_embs() loops over images."
    assert keep_mask.shape == (B, N), (
        f"keep_mask must have shape {(B, N)}, got {tuple(keep_mask.shape)}"
    )

    Ws = blk.window_size
    Nw = Ws * Ws

    shortcut = x
    x_norm = blk.norm1(x)
    x_windows, pad_hw = window_partition(x_norm, Ws)
    shortcut_windows, _ = window_partition(shortcut, Ws)

    xw = x_windows.reshape(-1, Nw, C)
    sw = shortcut_windows.reshape(-1, Nw, C)
    Bwin = xw.shape[0]

    # Partition the already-decided GLOBAL keep mask. Padded positions are
    # always False and therefore cannot consume capacity.
    keep_hw = keep_mask.reshape(B, H, W, 1).to(dtype=x.dtype)
    keep_windows, _ = window_partition_with_pad_value(
        keep_hw,
        Ws,
        pad_value=0.0,
    )
    keep_w = keep_windows.reshape(Bwin, Nw).bool()

    weight_windows = None
    if router_weights is not None:
        weight_hw = router_weights.reshape(B, H, W, 1)
        weight_windows, _ = window_partition_with_pad_value(
            weight_hw,
            Ws,
            pad_value=0.0,
        )
        weight_windows = weight_windows.reshape(Bwin, Nw)

    # Group windows by the number of globally selected tokens they contain.
    # This supports variable K per window without reverting to per-window top-k.
    counts = keep_w.sum(dim=1)
    out_w = sw.clone()
    all_local_idx = torch.arange(Nw, device=x.device)

    for k_tensor in torch.unique(counts, sorted=True):
        K = int(k_tensor.item())
        if K == 0:
            continue

        win_ids = (counts == K).nonzero(as_tuple=False).flatten()
        G = int(win_ids.numel())

        # Every window in this group has the same K, so stack its selected
        # local indices into [G, K].
        keep_idx = torch.stack(
            [keep_w[int(w.item())].nonzero(as_tuple=False).flatten() for w in win_ids],
            dim=0,
        )
        gather_idx = keep_idx.unsqueeze(-1).expand(-1, -1, C)

        x_group = xw.index_select(0, win_ids)
        sw_group = sw.index_select(0, win_ids)
        x_q = torch.gather(x_group, dim=1, index=gather_idx)
        shortcut_q = torch.gather(sw_group, dim=1, index=gather_idx)

        if context_mode == "all":
            x_kv = x_group
            kv_idx = all_local_idx
        elif context_mode == "selected":
            x_kv = x_q
            kv_idx = keep_idx
        else:
            raise ValueError(f"Unknown context_mode: {context_mode}")

        attn_out = selected_query_window_attention(
            attn_mod=blk.attn,
            x_q=x_q,
            x_kv=x_kv,
            q_idx=keep_idx,
            kv_idx=kv_idx,
            window_size=Ws,
        )

        candidate = shortcut_q + attn_out
        candidate = candidate + blk.mlp(blk.norm2(candidate))

        if weight_windows is not None:
            ww_group = weight_windows.index_select(0, win_ids)
            gate = torch.gather(ww_group, dim=1, index=keep_idx).unsqueeze(-1)
            gate = gate.to(candidate.dtype)
            selected = shortcut_q + gate * (candidate - shortcut_q)
        else:
            selected = candidate

        # Scatter selected updates back into their native windows; all other
        # tokens remain the unchanged residual/identity path.
        updated_group = sw_group.scatter(dim=1, index=gather_idx, src=selected)
        out_w = out_w.index_copy(0, win_ids, updated_group)

    out_windows = out_w.reshape(-1, Ws, Ws, C)
    return window_unpartition(out_windows, Ws, pad_hw, (H, W))


# This class and its supporting functions below lightly adapted from the ViTDet backbone available at: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py # noqa
class ImageEncoderViT(nn.Module):
    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        out_chans: int = 256,
        qkv_bias: bool = True,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU,
        use_abs_pos: bool = True,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        global_attn_indexes: Tuple[int, ...] = (),
    ) -> None:
        """
        Args:
            img_size (int): Input image size.
            patch_size (int): Patch size.
            in_chans (int): Number of input image channels.
            embed_dim (int): Patch embedding dimension.
            depth (int): Depth of ViT.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_abs_pos (bool): If True, use absolute positional embeddings.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks.
            global_attn_indexes (list): Indexes for blocks using global attention.
        """
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.out_chans = out_chans
        self._query_mod_debug_counter = 0

        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        self.pos_embed: Optional[nn.Parameter] = None
        if use_abs_pos:
            # Initialize absolute positional embedding with pretrain image size.
            self.pos_embed = nn.Parameter(
                torch.zeros(
                    1, img_size // patch_size, img_size // patch_size, embed_dim
                )
            )

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
            )
            self.blocks.append(block)

        self.neck = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                out_chans,
                kernel_size=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
            nn.Conv2d(
                out_chans,
                out_chans,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
        )

    def forward(
        self,
        x: torch.Tensor,
        query_mod_token: Optional[torch.Tensor] = None,
        query_mod_router: Optional[nn.Module] = None,
        query_mod_layers: Optional[Tuple[int, ...]] = None,
        query_mod_router_layers: Optional[Tuple[int, ...]] = None,
        query_mod_rates: Optional[dict] = None,
        query_mod_context_mode: str = "all",
        query_mod_debug_tokens: bool = False,
        query_mod_debug_every: int = 50,
        query_mod_debug_all_ranks: bool = False,
        return_query_mod: bool = False,
        # Vanilla MoD baseline arguments. These intentionally do not use <SEG>.
        use_vanilla_mod: bool = False,
        vanilla_mod_router: Optional[nn.Module] = None,
        vanilla_mod_layers: Optional[Tuple[int, ...]] = None,
        vanilla_mod_capacity: float = 0.125,
        vanilla_mod_context_mode: str = "selected",
        vanilla_mod_gate_mode: str = "auto",
        vanilla_mod_query_token: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Pure query-aware MoD SAM image encoder.

        Layer indexing is 1-based:
            layer 16 means self.blocks[15]
            layer 24 means self.blocks[23]

        This is not staged pruning/reactivation. The router is a pure MoD router:
        it consumes SAM image tokens + the LISA <SEG> query embedding and produces
        token-wise routing scores. At query_mod_layers, high-score tokens receive
        full attention + MLP computation; low-score tokens follow the residual skip
        path and remain unchanged for that block.
        """
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        B, H, W, C = x.shape
        N = H * W

        if query_mod_router_layers is None:
            query_mod_router_layers = query_mod_layers

        router_layers = set(query_mod_router_layers or [])
        mod_layers = set(query_mod_layers or [])

        use_query_mod = (
            query_mod_token is not None
            and query_mod_router is not None
            and len(router_layers) > 0
            and len(mod_layers) > 0
        )

        vanilla_layers = set(vanilla_mod_layers or [])
        use_vanilla_mod = (
            bool(use_vanilla_mod)
            and vanilla_mod_router is not None
            and len(vanilla_layers) > 0
        )

        if use_query_mod and use_vanilla_mod:
            raise ValueError(
                "Enable either query-aware MoD or vanilla MoD, not both in the same image encoder call."
            )

        vanilla_mod_capacity = max(0.0, min(1.0, float(vanilla_mod_capacity)))
        vanilla_prune_rate = 1.0 - vanilla_mod_capacity

        if query_mod_rates is None:
            query_mod_rates = {}

        query_mod_outputs = []

        if query_mod_debug_tokens:
            self._query_mod_debug_counter += 1

        cached_scores = None
        cached_rate = None

        for layer_idx, blk in enumerate(self.blocks, start=1):
            block_is_global = blk.window_size == 0
            router_called = False

            # Vanilla MoD mechanics with one cheap router per routed layer.
            # The router is called at every MoD layer and scores that layer's
            # current input sequence. If the router bank was configured with
            # prompt conditioning, it also receives the LISA <SEG> embedding.
            # There is no auxiliary routing loss.
            if use_vanilla_mod and layer_idx in vanilla_layers:
                route_rate = float(vanilla_prune_rate)

                # ------------------------------------------------------------
                # 0% capacity: all routed-layer tokens take residual path.
                # No router call and no block compute for this layer.
                # ------------------------------------------------------------
                if float(vanilla_mod_capacity) <= 0.0:
                    active_mask = torch.zeros(B, N, device=x.device, dtype=torch.bool)
                    keep_per_image = active_mask.sum(dim=1)
                    skip_per_image = N - keep_per_image
                    residual_skip_tokens = skip_per_image
                    dense_fallback_tokens = torch.zeros_like(keep_per_image)
                    heavy_q_tokens = keep_per_image
                    heavy_kv_tokens = keep_per_image

                    query_mod_outputs.append(
                        {
                            "layer": layer_idx,
                            "scores": None,
                            "active_mask": active_mask.detach(),
                            "grid_size": (H, W),
                            "total_tokens": N,
                            "keep_tokens": keep_per_image.detach(),
                            "skip_tokens": skip_per_image.detach(),
                            "heavy_q_tokens": heavy_q_tokens.detach(),
                            "heavy_kv_tokens": heavy_kv_tokens.detach(),
                            "residual_skip_tokens": residual_skip_tokens.detach(),
                            "dense_fallback_tokens": dense_fallback_tokens.detach(),
                            "route_rate": 1.0,
                            "capacity": 0.0,
                            "query_mod": True,
                            "routing_type": "vanilla_mod_lora",
                            "context_mode": vanilla_mod_context_mode,
                            "global_block": block_is_global,
                            "window_size": blk.window_size,
                            "router_called": False,
                        }
                    )
                    continue

                # ------------------------------------------------------------
                # 100% capacity: dense block compute for all tokens.
                # No router call is needed. query_mod=False makes FLOPs estimator
                # count this layer as dense.
                # ------------------------------------------------------------
                if float(vanilla_mod_capacity) >= 1.0:
                    # Full dense compute remains mathematically identical to SAM.
                    # Checkpoint the routed-region block during training so a 100%
                    # capacity micro-batch does not retain every block activation.
                    if (
                        self.training
                        and torch.is_grad_enabled()
                        and _sam_mod_block_checkpoint_enabled()
                    ):
                        x = torch_checkpoint(blk, x, use_reentrant=False)
                    else:
                        x = blk(x)
                    active_mask = torch.ones(B, N, device=x.device, dtype=torch.bool)
                    keep_per_image = active_mask.sum(dim=1)
                    skip_per_image = N - keep_per_image
                    residual_skip_tokens = skip_per_image
                    dense_fallback_tokens = torch.zeros_like(keep_per_image)
                    heavy_q_tokens = keep_per_image
                    heavy_kv_tokens = keep_per_image

                    query_mod_outputs.append(
                        {
                            "layer": layer_idx,
                            "scores": None,
                            "active_mask": active_mask.detach(),
                            "grid_size": (H, W),
                            "total_tokens": N,
                            "keep_tokens": keep_per_image.detach(),
                            "skip_tokens": skip_per_image.detach(),
                            "heavy_q_tokens": heavy_q_tokens.detach(),
                            "heavy_kv_tokens": heavy_kv_tokens.detach(),
                            "residual_skip_tokens": residual_skip_tokens.detach(),
                            "dense_fallback_tokens": dense_fallback_tokens.detach(),
                            "route_rate": 0.0,
                            "capacity": 1.0,
                            "query_mod": False,
                            "routing_type": "dense_full_compute",
                            "context_mode": vanilla_mod_context_mode,
                            "global_block": block_is_global,
                            "window_size": blk.window_size,
                            "router_called": False,
                        }
                    )
                    continue

                # ------------------------------------------------------------
                # Intermediate capacity: run this layer's vanilla router and apply global top-k.
                # ------------------------------------------------------------
                tokens = x.reshape(B, N, C)
                try:
                    vanilla_scores = vanilla_mod_router(
                        tokens,
                        layer_idx=layer_idx,
                        seg_token=vanilla_mod_query_token,
                    )
                except TypeError:
                    vanilla_scores = vanilla_mod_router(tokens)

                # Strict vanilla MoD (Raposo et al., Eq. 1) multiplies the
                # selected block update by the raw router projection r_i=w^T x_i.
                # ``auto`` keeps backward compatibility for explicitly
                # prompt-conditioned / MLP router extensions by retaining their
                # previous sigmoid gate, while strict image-only linear MoD uses raw.
                gate_mode = str(vanilla_mod_gate_mode).lower()
                if gate_mode == "auto":
                    gate_mode = (
                        "raw"
                        if bool(getattr(vanilla_mod_router, "strict_vanilla", False))
                        else "sigmoid"
                    )
                if gate_mode == "raw":
                    vanilla_weights = vanilla_scores
                elif gate_mode == "sigmoid":
                    vanilla_weights = torch.sigmoid(vanilla_scores)
                else:
                    raise ValueError(
                        f"Unknown vanilla_mod_gate_mode={vanilla_mod_gate_mode!r}; "
                        "expected 'auto', 'raw', or 'sigmoid'."
                    )

                # ONE global expert-choice top-k over all H*W image tokens.
                # The same capacity rule is used for both global-attention and
                # window-attention SAM blocks.  Window blocks no longer select
                # a separate top-k inside every 14x14 window.
                active_mask = topk_keep_mask_from_capacity(
                    vanilla_scores,
                    vanilla_mod_capacity,
                )

                use_sam_ckpt = (
                    self.training
                    and torch.is_grad_enabled()
                    and _sam_mod_block_checkpoint_enabled()
                )

                if block_is_global:
                    if use_sam_ckpt:
                        def _global_routed_block(
                            x_in,
                            weights_in,
                            _blk=blk,
                            _keep_mask=active_mask,
                            _context_mode=vanilla_mod_context_mode,
                        ):
                            return query_aware_mod_global_block_forward(
                                blk=_blk,
                                x=x_in,
                                keep_mask=_keep_mask,
                                context_mode=_context_mode,
                                router_weights=weights_in,
                            )
                        x = torch_checkpoint(
                            _global_routed_block, x, vanilla_weights, use_reentrant=False
                        )
                    else:
                        x = query_aware_mod_global_block_forward(
                            blk=blk,
                            x=x,
                            keep_mask=active_mask,
                            context_mode=vanilla_mod_context_mode,
                            router_weights=vanilla_weights,
                        )
                else:
                    if use_sam_ckpt:
                        def _window_routed_block(
                            x_in,
                            weights_in,
                            _blk=blk,
                            _keep_mask=active_mask,
                            _context_mode=vanilla_mod_context_mode,
                        ):
                            return vanilla_mod_window_block_forward(
                                blk=_blk,
                                x=x_in,
                                keep_mask=_keep_mask,
                                context_mode=_context_mode,
                                router_weights=weights_in,
                            )
                        x = torch_checkpoint(
                            _window_routed_block, x, vanilla_weights, use_reentrant=False
                        )
                    else:
                        x = vanilla_mod_window_block_forward(
                            blk=blk,
                            x=x,
                            keep_mask=active_mask,
                            context_mode=vanilla_mod_context_mode,
                            router_weights=vanilla_weights,
                        )

                keep_per_image = active_mask.sum(dim=1)
                skip_per_image = N - keep_per_image
                residual_skip_tokens = skip_per_image
                dense_fallback_tokens = torch.zeros_like(keep_per_image)

                if vanilla_mod_context_mode == "all":
                    heavy_q_tokens = keep_per_image
                    heavy_kv_tokens = torch.full_like(keep_per_image, N)
                else:
                    heavy_q_tokens = keep_per_image
                    heavy_kv_tokens = keep_per_image

                # Exact token counts per native SAM window.  These are logged so
                # FLOPs can use sum_w(k_w^2) rather than (mean k_w)^2.  The latter
                # underestimates attention cost when globally selected tokens are
                # spatially clustered.
                window_keep_counts = None
                if not block_is_global:
                    Ws = int(blk.window_size)
                    keep_hw_for_stats = active_mask.reshape(B, H, W, 1).to(dtype=x.dtype)
                    keep_windows_for_stats, _ = window_partition_with_pad_value(
                        keep_hw_for_stats, Ws, pad_value=0.0
                    )
                    window_keep_counts = (
                        keep_windows_for_stats.reshape(B, -1, Ws * Ws)
                        .sum(dim=-1)
                        .detach()
                    )

                query_mod_outputs.append(
                    {
                        "layer": layer_idx,
                        "scores": vanilla_scores.detach(),
                        "active_mask": active_mask.detach(),
                        "grid_size": (H, W),
                        "total_tokens": N,
                        "keep_tokens": keep_per_image.detach(),
                        "skip_tokens": skip_per_image.detach(),
                        "heavy_q_tokens": heavy_q_tokens.detach(),
                        "heavy_kv_tokens": heavy_kv_tokens.detach(),
                        "residual_skip_tokens": residual_skip_tokens.detach(),
                        "dense_fallback_tokens": dense_fallback_tokens.detach(),
                        "route_rate": route_rate,
                        "capacity": float(vanilla_mod_capacity),
                        "query_mod": True,
                        "routing_type": "vanilla_mod_lora",
                        "context_mode": vanilla_mod_context_mode,
                        "gate_mode": gate_mode,
                        "global_block": block_is_global,
                        "window_size": blk.window_size,
                        "window_keep_counts": window_keep_counts,
                        "router_called": True,
                    }
                )
                continue

            # Query-aware MoD router call. The router is conditioned directly on
            # the LISA <SEG> embedding, so the token scores are query-specific.
            if use_query_mod and layer_idx in router_layers:
                tokens = x.reshape(B, N, C)
                cached_scores = query_mod_router(tokens, query_mod_token)
                cached_rate = float(query_mod_rates.get(layer_idx, 0.5))
                router_called = True

            apply_mod = (
                use_query_mod
                and layer_idx in mod_layers
                and cached_scores is not None
                and cached_rate is not None
            )

            if apply_mod:
                route_rate = float(cached_rate)

                if block_is_global:
                    active_mask = topk_keep_mask(cached_scores, route_rate)
                    x = query_aware_mod_global_block_forward(
                        blk=blk,
                        x=x,
                        keep_mask=active_mask,
                        context_mode=query_mod_context_mode,
                    )
                else:
                    x, active_mask = query_aware_mod_window_block_forward(
                        blk=blk,
                        x=x,
                        scores=cached_scores,
                        prune_rate=route_rate,
                        context_mode=query_mod_context_mode,
                    )

                keep_per_image = active_mask.sum(dim=1)
                skip_per_image = N - keep_per_image
                residual_skip_tokens = skip_per_image
                dense_fallback_tokens = torch.zeros_like(keep_per_image)

                if query_mod_context_mode == "all":
                    heavy_q_tokens = keep_per_image
                    heavy_kv_tokens = torch.full_like(keep_per_image, N)
                else:
                    heavy_q_tokens = keep_per_image
                    heavy_kv_tokens = keep_per_image

                score_detached = cached_scores.detach()

                if query_mod_debug_tokens:
                    rank = int(os.environ.get("RANK", "0"))
                    should_print_rank = query_mod_debug_all_ranks or rank == 0
                    should_print_step = (
                        self._query_mod_debug_counter % max(1, query_mod_debug_every) == 0
                    )

                    if should_print_rank and should_print_step:
                        print(
                            "[QueryAwareMoD DEBUG] "
                            f"rank={rank} "
                            f"call={self._query_mod_debug_counter} "
                            f"layer={layer_idx} "
                            f"router_called={router_called} "
                            f"global_block={block_is_global} "
                            f"window_size={blk.window_size} "
                            f"context_mode={query_mod_context_mode} "
                            f"N={N} "
                            f"route_rate={route_rate:.3f} "
                            f"keep={keep_per_image.detach().cpu().tolist()} "
                            f"skip={skip_per_image.detach().cpu().tolist()} "
                            f"heavy_q={heavy_q_tokens.detach().cpu().tolist()} "
                            f"heavy_kv={heavy_kv_tokens.detach().cpu().tolist()} "
                            f"residual_skip={residual_skip_tokens.detach().cpu().tolist()} "
                            f"dense_fallback={dense_fallback_tokens.detach().cpu().tolist()} "
                            f"score_mean={score_detached.mean().item():.4f} "
                            f"score_std={score_detached.std().item():.4f} "
                            f"score_min={score_detached.min().item():.4f} "
                            f"score_max={score_detached.max().item():.4f}",
                            flush=True,
                        )

                scores_for_loss = cached_scores if router_called else cached_scores.detach()

                query_mod_outputs.append(
                    {
                        "layer": layer_idx,
                        "scores": scores_for_loss,
                        "active_mask": active_mask,
                        "grid_size": (H, W),
                        "total_tokens": N,
                        "keep_tokens": keep_per_image.detach(),
                        "skip_tokens": skip_per_image.detach(),
                        "heavy_q_tokens": heavy_q_tokens.detach(),
                        "heavy_kv_tokens": heavy_kv_tokens.detach(),
                        "residual_skip_tokens": residual_skip_tokens.detach(),
                        "dense_fallback_tokens": dense_fallback_tokens.detach(),
                        "route_rate": route_rate,
                        "query_mod": True,
                        "context_mode": query_mod_context_mode,
                        "global_block": block_is_global,
                        "window_size": blk.window_size,
                        "router_called": router_called,
                    }
                )
            else:
                x = blk(x)

        dtype = x.dtype
        if dtype == torch.float16:
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                x = self.neck(x.permute(0, 3, 1, 2))
            x = x.to(dtype)
        else:
            x = self.neck(x.permute(0, 3, 1, 2))

        if return_query_mod:
            return x, query_mod_outputs

        return x

class Block(nn.Module):
    """Transformer blocks with support of window attention and residual propagation blocks"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        act_layer: Type[nn.Module] = nn.GELU,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks. If it equals 0, then
                use global attention.
            input_size (tuple(int, int) or None): Input resolution for calculating the relative
                positional parameter size.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )

        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(
            embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer
        )

        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

        x = self.attn(x)
        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x


class Attention(nn.Module):
    """Multi-head Attention block with relative position embeddings."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads.
            qkv_bias (bool):  If True, add a learnable bias to query, key, value.
            rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            input_size (tuple(int, int) or None): Input resolution for calculating the relative
                positional parameter size.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            assert (
                input_size is not None
            ), "Input size must be provided if using relative positional encoding."
            # initialize relative positional embeddings
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape

        # Memory-efficient exact path for large/global SAM attention.  Window
        # attention (typically 14x14) keeps the original implementation below.
        # This path is especially important for vanilla-MoD capacity=1.0, where
        # the routed layers intentionally fall back to full dense SAM compute.
        try:
            chunk_threshold = int(os.environ.get("SAM_DENSE_GLOBAL_ATTN_CHUNK_THRESHOLD", "1024"))
        except ValueError:
            chunk_threshold = 1024
        if (
            H * W >= chunk_threshold
            and _env_flag("SAM_MEMORY_EFFICIENT_GLOBAL_ATTN", True)
        ):
            x_seq = x.reshape(B, H * W, C)
            coords_h, coords_w = torch.meshgrid(
                torch.arange(H, device=x.device),
                torch.arange(W, device=x.device),
                indexing="ij",
            )
            coords = torch.stack([coords_h, coords_w], dim=-1).view(H * W, 2)
            out = selected_query_global_attention(
                attn_mod=self,
                x_q=x_seq,
                x_kv=x_seq,
                q_coords=coords,
                kv_coords=coords,
                full_hw=(H, W),
            )
            return out.reshape(B, H, W, C)

        # qkv with shape (3, B, nHead, H * W, C)
        qkv = (
            self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        )
        # q, k, v with shape (B * nHead, H * W, C)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(
                attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
            )

        attn = attn.softmax(dim=-1)
        x = (
            (attn @ v)
            .view(B, self.num_heads, H, W, -1)
            .permute(0, 2, 3, 1, 4)
            .reshape(B, H, W, -1)
        )
        x = self.proj(x)

        return x


def window_partition(
    x: torch.Tensor, window_size: int
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Partition into non-overlapping windows with padding if needed.
    Args:
        x (tensor): input tokens with [B, H, W, C].
        window_size (int): window size.

    Returns:
        windows: windows after partition with [B * num_windows, window_size, window_size, C].
        (Hp, Wp): padded height and width before partition
    """
    B, H, W, C = x.shape

    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w

    x = x.reshape(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )
    return windows, (Hp, Wp)


def window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: Tuple[int, int],
    hw: Tuple[int, int],
) -> torch.Tensor:
    """
    Window unpartition into original sequences and removing padding.
    Args:
        windows (tensor): input tokens with [B * num_windows, window_size, window_size, C].
        window_size (int): window size.
        pad_hw (Tuple): padded height and width (Hp, Wp).
        hw (Tuple): original height and width (H, W) before padding.

    Returns:
        x: unpartitioned sequences with [B, H, W, C].
    """
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.reshape(
        B, Hp // window_size, Wp // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(B, Hp, Wp, -1)

    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """
    Get relative positional embeddings according to the relative positions of
        query and key sizes.
    Args:
        q_size (int): size of query q.
        k_size (int): size of key k.
        rel_pos (Tensor): relative position embeddings (L, C).

    Returns:
        Extracted positional embeddings according to relative positions.
    """
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    # Interpolate rel pos if needed.
    if rel_pos.shape[0] != max_rel_dist:
        # Interpolate rel pos.
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    # Scale the coords with short length if shapes for q and k are different.
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)

    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(
    attn: torch.Tensor,
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: Tuple[int, int],
    k_size: Tuple[int, int],
) -> torch.Tensor:
    """
    Calculate decomposed Relative Positional Embeddings from :paper:`mvitv2`.
    https://github.com/facebookresearch/mvit/blob/19786631e330df9f3622e5402b4a419a263a2c80/mvit/models/attention.py   # noqa B950
    Args:
        attn (Tensor): attention map.
        q (Tensor): query q in the attention layer with shape (B, q_h * q_w, C).
        rel_pos_h (Tensor): relative position embeddings (Lh, C) for height axis.
        rel_pos_w (Tensor): relative position embeddings (Lw, C) for width axis.
        q_size (Tuple): spatial sequence size of query q with (q_h, q_w).
        k_size (Tuple): spatial sequence size of key k with (k_h, k_w).

    Returns:
        attn (Tensor): attention map with added relative positional embeddings.
    """
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)

    attn = (
        attn.view(B, q_h, q_w, k_h, k_w)
        + rel_h[:, :, :, :, None]
        + rel_w[:, :, :, None, :]
    ).view(B, q_h * q_w, k_h * k_w)

    return attn


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding.
    """

    def __init__(
        self,
        kernel_size: Tuple[int, int] = (16, 16),
        stride: Tuple[int, int] = (16, 16),
        padding: Tuple[int, int] = (0, 0),
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        """
        Args:
            kernel_size (Tuple): kernel size of the projection layer.
            stride (Tuple): stride of the projection layer.
            padding (Tuple): padding size of the projection layer.
            in_chans (int): Number of input image channels.
            embed_dim (int): Patch embedding dimension.
        """
        super().__init__()

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        # B C H W -> B H W C
        x = x.permute(0, 2, 3, 1)
        return x
