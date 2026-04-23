"""Load timm pretrained weights into our VisionTransformer; optional pos-embed resampling."""

from __future__ import annotations

from typing import Any

import timm
import torch
from timm.layers.pos_embed import resample_abs_pos_embed

from src.config import Config
from src.models.vit import VisionTransformer, vit_small_patch16


def _timm_pretrained_state_dict(timm_name: str) -> dict[str, torch.Tensor]:
    model = timm.create_model(timm_name, pretrained=True)
    return model.state_dict()


def resample_pos_embed_for_model(
    posemb: torch.Tensor, model: VisionTransformer
) -> torch.Tensor:
    """Resize timm positional embedding to match ``model`` patch grid (CLS prefix preserved)."""
    gh, gw = model.patch_embed.grid_size
    # old grid from pretrained weights is inferred from posemb length
    num_prefix = 1
    num_patches_old = posemb.shape[1] - num_prefix
    old_h = old_w = int(num_patches_old**0.5)
    if old_h * old_w != num_patches_old:
        raise ValueError(f"Bad pos_embed length {posemb.shape[1]}")
    return resample_abs_pos_embed(
        posemb,
        new_size=[gh, gw],
        old_size=[old_h, old_w],
        num_prefix_tokens=num_prefix,
        interpolation="bicubic",
        antialias=True,
    )


def load_pretrained_timm(model: VisionTransformer, cfg: Config) -> dict[str, Any]:
    """Load backbone weights from timm; re-init ``head`` for ``cfg.model.num_classes``."""
    timm_name = cfg.model.timm_name
    ref_sd = _timm_pretrained_state_dict(timm_name)
    model_sd = model.state_dict()
    loaded: list[str] = []

    for name, param in model_sd.items():
        if name == "head.weight" or name == "head.bias":
            continue
        if name == "pos_embed":
            pe = ref_sd[name].to(param.device, dtype=param.dtype)
            if pe.shape != param.shape:
                pe = resample_pos_embed_for_model(pe, model)
            param.data.copy_(pe.to(param.dtype))
            loaded.append(name)
            continue
        if name in ref_sd and ref_sd[name].shape == param.shape:
            param.data.copy_(ref_sd[name].to(param.device, dtype=param.dtype))
            loaded.append(name)
        else:
            raise KeyError(f"Missing or shape mismatch for parameter {name}")

    return {"loaded_keys": loaded, "timm_name": timm_name}


def parity_check(
    timm_name: str = "vit_small_patch16_224",
    *,
    device: torch.device | None = None,
    atol: float = 1e-5,
) -> float:
    """Load random-init custom ViT (1000 classes) with timm state dict; return max |logit diff|."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = timm.create_model(timm_name, pretrained=False).to(device).eval()
    mine = vit_small_patch16(num_classes=1000, img_size=224).to(device).eval()
    sd = ref.state_dict()
    mine.load_state_dict(sd, strict=True)
    g = torch.Generator(device=device)
    g.manual_seed(0)
    x = torch.randn(2, 3, 224, 224, generator=g, device=device)
    with torch.no_grad():
        y_ref = ref(x)
        y_mine = mine(x)
    diff = (y_ref - y_mine).abs().max().item()
    if diff > atol:
        raise RuntimeError(f"Parity check failed: max diff {diff} > atol {atol}")
    return diff


