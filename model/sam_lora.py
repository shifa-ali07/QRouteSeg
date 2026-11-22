from typing import Iterable, List, Sequence

import torch
import torch.nn as nn


def parse_int_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [int(x.strip()) for x in value.split(',') if x.strip()]
    return [int(x) for x in value]


def parse_str_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(',') if x.strip()]
    return [str(x) for x in value]


class LoRALinear(nn.Module):
    """
    Drop-in LoRA wrapper for nn.Linear.

    The original/base linear layer stays frozen. Only lora_A and lora_B are
    trainable. This is suitable for adapting frozen SAM ViT blocks after MoD
    changes the token computation path.
    """

    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear can only wrap nn.Linear modules.")
        if r <= 0:
            raise ValueError("LoRA rank r must be > 0.")

        self.base_layer = base_layer
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.dropout = nn.Dropout(float(dropout))

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_A = nn.Linear(in_features, self.r, bias=False)
        self.lora_B = nn.Linear(self.r, out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)

        for p in self.base_layer.parameters():
            p.requires_grad = False
        for p in self.lora_A.parameters():
            p.requires_grad = True
        for p in self.lora_B.parameters():
            p.requires_grad = True

    @property
    def weight(self):
        # Allows code that accesses module.weight to continue working.
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    @property
    def in_features(self):
        return self.base_layer.in_features

    @property
    def out_features(self):
        return self.base_layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        update = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base + update


def _replace_linear(parent: nn.Module, child_name: str, r: int, alpha: int, dropout: float) -> bool:
    child = getattr(parent, child_name, None)
    if child is None:
        return False
    if isinstance(child, LoRALinear):
        return False
    if not isinstance(child, nn.Linear):
        return False
    setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
    return True


def apply_sam_lora_to_image_encoder(
    image_encoder: nn.Module,
    layers: Iterable[int],
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Sequence[str] = ("attn.qkv", "attn.proj", "mlp.lin1", "mlp.lin2"),
) -> List[str]:
    """
    Add LoRA only to selected SAM ViT image-encoder blocks.

    Args:
        image_encoder: SAM ImageEncoderViT instance with .blocks
        layers: 1-indexed SAM ViT block ids, e.g. 16,17,...,32
        target_modules: subset of attn.qkv, attn.proj, mlp.lin1, mlp.lin2

    Returns:
        list of patched module names.
    """
    if r <= 0:
        return []

    layer_set = set(parse_int_list(layers))
    targets = set(parse_str_list(target_modules))
    patched = []

    if not hasattr(image_encoder, "blocks"):
        raise AttributeError("image_encoder has no .blocks attribute.")

    for idx, block in enumerate(image_encoder.blocks, start=1):
        if idx not in layer_set:
            continue

        if "attn.qkv" in targets and hasattr(block, "attn"):
            if _replace_linear(block.attn, "qkv", r, alpha, dropout):
                patched.append(f"blocks.{idx}.attn.qkv")

        if "attn.proj" in targets and hasattr(block, "attn"):
            if _replace_linear(block.attn, "proj", r, alpha, dropout):
                patched.append(f"blocks.{idx}.attn.proj")

        if "mlp.lin1" in targets and hasattr(block, "mlp"):
            if _replace_linear(block.mlp, "lin1", r, alpha, dropout):
                patched.append(f"blocks.{idx}.mlp.lin1")

        if "mlp.lin2" in targets and hasattr(block, "mlp"):
            if _replace_linear(block.mlp, "lin2", r, alpha, dropout):
                patched.append(f"blocks.{idx}.mlp.lin2")

    return patched
