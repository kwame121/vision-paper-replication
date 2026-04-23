from __future__ import annotations

import csv
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from torch import amp
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import Config
from src.data.cifar100 import build_dataloaders, build_train_val_test_dataloaders
from src.eval.metrics import accuracy_top1_top5
from src.models.vit import vit_small_patch16
from src.models.weights import load_pretrained_timm


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_backbone_requires_grad(model: nn.Module, requires: bool) -> None:
    for name, p in model.named_parameters():
        if name.startswith("head."):
            p.requires_grad = True
        else:
            p.requires_grad = requires


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: amp.GradScaler | None,
    device: torch.device,
    criterion: nn.Module,
    use_amp: bool,
    grad_accum_steps: int,
) -> float:
    model.train()
    running = 0.0
    n = 0
    optimizer.zero_grad(set_to_none=True)
    for i, (xb, yb) in enumerate(tqdm(loader, desc="train", leave=False)):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        ctx = (
            amp.autocast("cuda", enabled=use_amp)
            if device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            logits = model(xb)
            loss = criterion(logits, yb) / grad_accum_steps
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (i + 1) % grad_accum_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        running += loss.item() * xb.size(0) * grad_accum_steps
        n += xb.size(0)
    return running / max(n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    top1_sum = 0.0
    top5_sum = 0.0
    n = 0
    for xb, yb in tqdm(loader, desc="eval", leave=False):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        ctx = (
            amp.autocast("cuda", enabled=use_amp)
            if device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            logits = model(xb)
        a1, a5 = accuracy_top1_top5(logits, yb)
        bs = xb.size(0)
        top1_sum += a1 * bs
        top5_sum += a5 * bs
        n += bs
    return top1_sum / max(n, 1e-9), top5_sum / max(n, 1e-9)


def fit(cfg: Config) -> dict[str, float]:
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.train.use_amp and device.type == "cuda"
    scaler = (
        amp.GradScaler("cuda", enabled=True)
        if (device.type == "cuda" and use_amp)
        else None
    )

    train_loader, val_loader, test_loader = build_train_val_test_dataloaders(cfg)

    model = vit_small_patch16(
        num_classes=cfg.model.num_classes,
        img_size=cfg.data.image_size,
    ).to(device)
    load_pretrained_timm(model, cfg)

    baseline_top1, baseline_top5 = evaluate(model, test_loader, device, use_amp)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)

    cfg.train.results_dir.mkdir(parents=True, exist_ok=True)
    cfg.train.epoch_log_dir.mkdir(parents=True, exist_ok=True)
    cfg.train.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    epoch_log_path = cfg.train.epoch_log_dir / f"{cfg.train.run_name}_epochs.log"
    with epoch_log_path.open("w", encoding="utf-8") as logf:
        logf.write("epoch,train_loss,val_top1,val_top5,lr,best_val_top1\n")

    best_top1 = -1.0
    best_path = cfg.train.checkpoint_dir / f"{cfg.train.run_name}_best.pt"

    for epoch in range(cfg.train.epochs):
        if cfg.train.head_warmup_epochs > 0 and epoch < cfg.train.head_warmup_epochs:
            _set_backbone_requires_grad(model, False)
        else:
            _set_backbone_requires_grad(model, True)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            criterion,
            use_amp,
            cfg.train.grad_accum_steps,
        )
        scheduler.step()
        val_top1, val_top5 = evaluate(model, val_loader, device, use_amp)
        if val_top1 > best_top1:
            best_top1 = val_top1
            torch.save(
                {
                    "model": model.state_dict(),
                    "run_name": cfg.train.run_name,
                    "epoch": epoch,
                    "val_top1": val_top1,
                    "image_size": cfg.data.image_size,
                    "num_classes": cfg.model.num_classes,
                },
                best_path,
            )
        lr = optimizer.param_groups[0]["lr"]
        epoch_line = (
            f"epoch={epoch + 1}/{cfg.train.epochs} "
            f"train_loss={train_loss:.4f} "
            f"val_top1={val_top1:.2f} "
            f"val_top5={val_top5:.2f} "
            f"lr={lr:.6g} "
            f"best_val_top1={best_top1:.2f}"
        )
        print(epoch_line)
        with epoch_log_path.open("a", encoding="utf-8") as logf:
            logf.write(
                f"{epoch + 1},{train_loss:.6f},{val_top1:.4f},{val_top5:.4f},{lr:.8f},{best_top1:.4f}\n"
            )

    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(best_ckpt["model"])
    finetuned_top1, finetuned_top5 = evaluate(model, test_loader, device, use_amp)

    metrics_path = cfg.train.results_dir / "metrics.csv"
    write_header = not metrics_path.exists()
    with metrics_path.open("a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(
                [
                    "run_name",
                    "baseline_top1",
                    "baseline_top5",
                    "finetuned_top1",
                    "finetuned_top5",
                    "best_val_top1",
                    "final_test_top1",
                    "final_test_top5",
                    "epochs",
                    "lr",
                    "image_size",
                    "batch_size",
                ]
            )
        w.writerow(
            [
                cfg.train.run_name,
                f"{baseline_top1:.4f}",
                f"{baseline_top5:.4f}",
                f"{finetuned_top1:.4f}",
                f"{finetuned_top5:.4f}",
                f"{best_top1:.4f}",
                f"{finetuned_top1:.4f}",
                f"{finetuned_top5:.4f}",
                cfg.train.epochs,
                cfg.train.lr,
                cfg.data.image_size,
                cfg.data.batch_size,
            ]
        )

    return {
        "baseline_top1": baseline_top1,
        "baseline_top5": baseline_top5,
        "finetuned_top1": finetuned_top1,
        "finetuned_top5": finetuned_top5,
        "best_val_top1": best_top1,
        "epoch_log_path": str(epoch_log_path),
        "best_checkpoint": str(best_path),
    }


def smoke(cfg: Config) -> None:
    """One batch train + eval shape check."""
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = build_dataloaders(cfg)
    xb, yb = next(iter(train_loader))
    xb = xb.to(device)
    yb = yb.to(device)
    model = vit_small_patch16(
        num_classes=cfg.model.num_classes,
        img_size=cfg.data.image_size,
    ).to(device)
    logits = model(xb)
    assert logits.shape == (xb.size(0), cfg.model.num_classes)
    loss = nn.CrossEntropyLoss()(logits, yb)
    loss.backward()
    print("smoke ok", logits.shape, float(loss))
