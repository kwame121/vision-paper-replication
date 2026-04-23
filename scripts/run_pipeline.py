"""Run train + validation + final test in one command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, DataConfig, ModelConfig, TrainConfig
from src.train.finetune import fit


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ViT-S/16 train-val-test pipeline")
    p.add_argument("--data_root", type=Path, default=Path("datasets"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=None)
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--head_warmup_epochs", type=int, default=None)
    p.add_argument("--val_split", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(data=DataConfig(), model=ModelConfig(), train=TrainConfig())
    cfg.data.data_root = args.data_root
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.eval_batch_size is not None:
        cfg.data.eval_batch_size = args.eval_batch_size
    if args.image_size is not None:
        cfg.data.image_size = args.image_size
    if args.run_name is not None:
        cfg.train.run_name = args.run_name
    if args.head_warmup_epochs is not None:
        cfg.train.head_warmup_epochs = args.head_warmup_epochs
    if args.val_split is not None:
        cfg.data.val_split = args.val_split

    metrics = fit(cfg)
    print("\nPipeline complete")
    print(f"best checkpoint: {metrics['best_checkpoint']}")
    print(f"epoch log: {metrics['epoch_log_path']}")
    print(f"metrics csv: {cfg.train.results_dir / 'metrics.csv'}")
    print(metrics)


if __name__ == "__main__":
    main()

