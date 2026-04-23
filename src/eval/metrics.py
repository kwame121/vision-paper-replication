from __future__ import annotations

import torch


@torch.no_grad()
def accuracy_top1_top5(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Return mean top-1 and top-5 accuracy (percent) for a batch."""
    batch_size = targets.size(0)
    maxk = min(5, logits.size(1))
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    top1 = correct[:1].any(0).float().mean().mul_(100.0).item()
    top5 = correct[:maxk].any(0).float().mean().mul_(100.0).item()
    return top1, top5
