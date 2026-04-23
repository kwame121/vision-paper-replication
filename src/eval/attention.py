"""Lightweight interpretability: CLS-to-patch cosine map (not raw MHSA weights)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


@torch.no_grad()
def save_cls_patch_cosine_heatmap(
    model: torch.nn.Module,
    images: torch.Tensor,
    out_path: Path,
) -> None:
    """Save a single heatmap for the first image in ``images`` (B,3,H,W)."""
    model.eval()
    device = next(model.parameters()).device
    x = images[:1].to(device)
    feat = model.forward_features(x)
    cls = feat[:, 0, :]
    patches = feat[:, 1:, :]
    cls_n = F.normalize(cls, dim=-1)
    p_n = F.normalize(patches, dim=-1)
    sim = (cls_n.unsqueeze(1) * p_n).sum(-1)
    g = int(sim.shape[1] ** 0.5)
    grid = sim.reshape(1, g, g).float().cpu().numpy()[0]
    h, w = x.shape[-2], x.shape[-1]
    up = torch.tensor(grid).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(up, size=(h, w), mode="bicubic", align_corners=False).squeeze().numpy()

    img = x[0].detach().cpu()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    vis = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    ax.imshow(vis)
    ax.imshow(up, cmap="magma", alpha=0.45)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
