import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryAwareMoDRouter(nn.Module):
    """
    Pure query-aware MoD router.

    It predicts token-wise MoD routing scores for every SAM ViT image token using:
      - image patch tokens from SAM ViT
      - LISA/LLaVA <SEG> embedding

    Args:
        img_dim: SAM ViT token dimension.
                 ViT-B = 768, ViT-L = 1024, ViT-H = 1280
        seg_dim: LISA projected <SEG> dimension, usually 256.
        hidden_dim: internal router dimension.
    """

    def __init__(
        self,
        img_dim: int = 1280,
        seg_dim: int = 256,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.img_proj = nn.Linear(img_dim, hidden_dim)

        if seg_dim != hidden_dim:
            self.seg_proj = nn.Linear(seg_dim, hidden_dim)
        else:
            self.seg_proj = nn.Identity()

        self.query_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.qseg_self_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.qseg_to_img_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.img_to_qseg_attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.qseg_norm = nn.LayerNorm(hidden_dim)
        self.img_norm = nn.LayerNorm(hidden_dim)

        self.qseg_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.img_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, img_tokens: torch.Tensor, seg_token: torch.Tensor):
        """
        Args:
            img_tokens: [B, N, D_img]
            seg_token:  [B, D_seg] or [B, 1, D_seg]

        Returns:
            scores: [B, N] query-conditioned MoD routing scores
        """
        B, N, _ = img_tokens.shape

        if seg_token.dim() == 2:
            seg_token = seg_token.unsqueeze(1)

        img = self.img_proj(img_tokens)
        seg = self.seg_proj(seg_token)

        q = self.query_token.expand(B, -1, -1)
        qseg = torch.cat([q, seg], dim=1)

        qseg_delta, _ = self.qseg_self_attn(qseg, qseg, qseg)
        qseg = qseg + qseg_delta
        qseg = qseg + self.qseg_ffn(qseg)

        qseg_delta, _ = self.qseg_to_img_attn(
            query=self.qseg_norm(qseg),
            key=self.img_norm(img),
            value=self.img_norm(img),
        )
        qseg = qseg + qseg_delta

        img_delta, _ = self.img_to_qseg_attn(
            query=self.img_norm(img),
            key=self.qseg_norm(qseg),
            value=self.qseg_norm(qseg),
        )
        img = img + img_delta
        img = img + self.img_ffn(img)

        selector = qseg[:, 0, :]
        scores = torch.einsum("bnd,bd->bn", img, selector)

        return scores


def topk_keep_mask(scores: torch.Tensor, prune_rate: float):
    """
    Args:
        scores: [B, N]
        prune_rate: 0.5 means freeze 50%, keep 50%.

    Returns:
        keep_mask: [B, N] bool
    """
    B, N = scores.shape
    keep_num = max(1, int((1.0 - prune_rate) * N))

    topk_idx = scores.topk(keep_num, dim=1).indices
    keep_mask = torch.zeros_like(scores, dtype=torch.bool)
    keep_mask.scatter_(1, topk_idx, True)

    return keep_mask


def make_query_mod_target(gt_masks: torch.Tensor, grid_size):
    """
    Converts full-resolution GT masks into patch-level routing labels for auxiliary supervision.

    Args:
        gt_masks:
            [M, H, W] or [1, H, W] or [H, W]
            M can be multiple target masks for one image.
        grid_size:
            (H_patch, W_patch), e.g. (64, 64)

    Returns:
        routing_target: [1, N]
            1 if patch overlaps any GT target mask.
    """
    if gt_masks is None:
        return None

    if gt_masks.dim() == 2:
        gt_masks = gt_masks.unsqueeze(0)

    # Union multiple masks for one image.
    # QueryAwareMoD image encoder produces one query-aware image embedding per image,
    # so patch target should cover all masks requested for that image.
    union_mask = (gt_masks.float().sum(dim=0, keepdim=True) > 0).float()
    union_mask = union_mask.unsqueeze(0)  # [1, 1, H, W]

    patch_map = F.interpolate(
        union_mask,
        size=grid_size,
        mode="area",
    )

    routing_target = (patch_map.flatten(1) > 0).float()
    return routing_target


def query_mod_loss_fn(scores: torch.Tensor, routing_target: torch.Tensor):
    """
    Args:
        scores: [B, N]
        routing_target: [B, N]
    """
    routing_target = routing_target.to(device=scores.device, dtype=scores.dtype)

    bce = F.binary_cross_entropy_with_logits(scores, routing_target)

    probs = torch.sigmoid(scores)
    eps = 1e-6

    inter = (probs * routing_target).sum(dim=1)
    union = probs.sum(dim=1) + routing_target.sum(dim=1)

    dice = 1.0 - ((2.0 * inter + eps) / (union + eps))
    dice = dice.mean()

    return bce + dice