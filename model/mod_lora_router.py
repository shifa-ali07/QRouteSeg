import torch
import torch.nn as nn
from typing import Iterable, Optional


def parse_int_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [int(x.strip()) for x in value.split(',') if x.strip()]
    return [int(x) for x in value]


class SimpleMoDRouter(nn.Module):
    """
    Per-layer MoD router.

    Vanilla MoD mechanics:
      - receives the current token sequence at one transformer layer
      - predicts one scalar score per token
      - top-k tokens are processed by the block
      - remaining tokens are routed around the block

    Optional prompt conditioning:
      - conditioning='none': strict vanilla image-token-only router
      - conditioning='seg_add': add a projected LISA <SEG> embedding to each token
      - conditioning='seg_film': FiLM-style scale/shift from the <SEG> embedding

    No auxiliary GT-mask routing loss is used.
    """

    def __init__(
        self,
        img_dim: int = 1280,
        seg_dim: int = 256,
        conditioning: str = "none",
        hidden_dim: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.img_dim = int(img_dim)
        self.seg_dim = int(seg_dim)
        self.conditioning = str(conditioning)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        # Raposo et al. Eq. (1): r_i = w^T x_i for strict vanilla MoD.
        # Therefore the strict image-only linear router has no pre-LayerNorm
        # and no bias.  Prompt-conditioned / MLP router variants remain
        # available as explicit extensions and retain the previous pre-norm.
        self.strict_vanilla = self.conditioning == "none" and self.hidden_dim <= 0
        self.norm = nn.Identity() if self.strict_vanilla else nn.LayerNorm(img_dim)

        if self.conditioning == "none":
            self.seg_proj = None
        elif self.conditioning == "seg_add":
            self.seg_proj = nn.Linear(seg_dim, img_dim)
        elif self.conditioning == "seg_film":
            self.seg_proj = nn.Linear(seg_dim, img_dim * 2)
        else:
            raise ValueError(
                "conditioning must be one of: 'none', 'seg_add', 'seg_film'"
            )

        if self.hidden_dim > 0:
            self.scorer = nn.Sequential(
                nn.Linear(img_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, 1),
            )
        else:
            # Strict vanilla MoD uses a bias-free scalar projection.
            self.scorer = nn.Linear(img_dim, 1, bias=not self.strict_vanilla)

    def forward(self, img_tokens: torch.Tensor, seg_token: Optional[torch.Tensor] = None):
        """
        Args:
            img_tokens: [B, N, C]
            seg_token:  [B, Cseg] or [B, 1, Cseg], optional

        Returns:
            scores: [B, N]
        """
        x = self.norm(img_tokens)

        if self.conditioning != "none":
            if seg_token is None:
                raise ValueError(
                    "This router is prompt-conditioned but seg_token=None was passed. "
                    "Use --vanilla_mod_conditioning none for strict vanilla MoD."
                )
            if seg_token.dim() == 3:
                seg_token = seg_token.mean(dim=1)
            seg_token = seg_token.to(device=x.device, dtype=x.dtype)

            cond = self.seg_proj(seg_token)
            if self.conditioning == "seg_add":
                x = x + cond.unsqueeze(1)
            elif self.conditioning == "seg_film":
                gamma, beta = cond.chunk(2, dim=-1)
                x = x * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)

        return self.scorer(x).squeeze(-1)


class MoDRouterBank(nn.Module):
    """
    A separate cheap router for every routed SAM ViT layer.

    This addresses the vanilla MoD baseline requirement: routing is not shared
    across routed layers. Every MoD layer computes its own scores from
    its own current input sequence.
    """

    def __init__(
        self,
        layers: Iterable[int],
        img_dim: int = 1280,
        seg_dim: int = 256,
        conditioning: str = "none",
        hidden_dim: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.layers = tuple(parse_int_list(layers))
        if len(self.layers) == 0:
            raise ValueError("MoDRouterBank requires at least one routed layer.")
        self.img_dim = int(img_dim)
        self.seg_dim = int(seg_dim)
        self.conditioning = str(conditioning)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.strict_vanilla = self.conditioning == "none" and self.hidden_dim <= 0
        self.routers = nn.ModuleDict(
            {
                str(layer): SimpleMoDRouter(
                    img_dim=img_dim,
                    seg_dim=seg_dim,
                    conditioning=conditioning,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                for layer in self.layers
            }
        )

    def forward(
        self,
        img_tokens: torch.Tensor,
        layer_idx: int,
        seg_token: Optional[torch.Tensor] = None,
    ):
        key = str(int(layer_idx))
        if key not in self.routers:
            raise KeyError(f"No MoD router exists for layer {layer_idx}.")
        return self.routers[key](img_tokens, seg_token=seg_token)


# Backward-compatible alias in case older code imports VanillaMoDRouter.
VanillaMoDRouter = MoDRouterBank


def topk_keep_mask_from_capacity(scores: torch.Tensor, capacity: float) -> torch.Tensor:
    """
    Select a single GLOBAL top-k over the full image-token sequence.

    ``capacity`` is the fraction of the N image tokens that receive full block
    compute.  The token budget is computed as round(capacity * N), so for a
    64x64 SAM grid and capacity=0.125 the budget is exactly 512/4096 tokens.
    """
    B, N = scores.shape
    capacity = max(0.0, min(1.0, float(capacity)))
    keep_num = int(round(capacity * N))

    if keep_num <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    if keep_num >= N:
        return torch.ones_like(scores, dtype=torch.bool)

    topk_idx = scores.topk(keep_num, dim=1).indices
    keep_mask = torch.zeros_like(scores, dtype=torch.bool)
    keep_mask.scatter_(1, topk_idx, True)
    return keep_mask
