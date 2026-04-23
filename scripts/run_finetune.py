"""CLI: smoke test, timm parity check, or full CIFAR-100 fine-tune."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, DataConfig, ModelConfig, TrainConfig
from src.eval.attention import save_cls_patch_cosine_heatmap
from src.models.weights import parity_check
from src.train.finetune import fit, smoke


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ViT-S/16 CIFAR-100 fine-tuning")
    p.add_argument("--smoke", action="store_true", help="One-batch shape and backward check")
    p.add_argument("--parity", action="store_true", help="Numerical parity vs timm (no download)")
    p.add_argument("--attention", action="store_true", help="Save CLS-patch cosine heatmap after train")
    p.add_argument("--data_root", type=Path, default=Path("datasets"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--head_warmup_epochs", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        data=DataConfig(),
        model=ModelConfig(),
        train=TrainConfig(),
    )
    if args.data_root is not None:
        cfg.data.data_root = args.data_root
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.image_size is not None:
        cfg.data.image_size = args.image_size
    if args.run_name is not None:
        cfg.train.run_name = args.run_name
    if args.head_warmup_epochs is not None:
        cfg.train.head_warmup_epochs = args.head_warmup_epochs

    if args.parity:
        d = parity_check()
        print("parity ok, max_diff", d)
        return
    if args.smoke:
        smoke(cfg)
        return

    metrics = fit(cfg)
    print(metrics)

    if args.attention:
        import torch

        from src.data.cifar100 import build_dataloaders
        from src.models.vit import vit_small_patch16
        from src.models.weights import load_pretrained_timm

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, test_loader = build_dataloaders(cfg)
        model = vit_small_patch16(
            num_classes=cfg.model.num_classes,
            img_size=cfg.data.image_size,
        ).to(device)
        load_pretrained_timm(model, cfg)
        ckpt = cfg.train.checkpoint_dir / f"{cfg.train.run_name}_best.pt"
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        model.eval()
        images, _ = next(iter(test_loader))
        out = cfg.train.results_dir / f"{cfg.train.run_name}_cls_patch_cosine.png"
        save_cls_patch_cosine_heatmap(model, images, out)
        print("saved", out)


if __name__ == "__main__":
    main()
