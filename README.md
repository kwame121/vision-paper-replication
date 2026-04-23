# Vision Transformer (ViT-S/16) — CIFAR-100 fine-tuning

PyTorch implementation aligned with `timm` `vit_small_patch16_224` for pretrained weight transfer, plus CIFAR-100 data loaders and fine-tuning.

## Setup

```bash
pip install -r requirements.txt
```

## Checks

```bash
set PYTHONPATH=.
python scripts/run_finetune.py --parity
python scripts/run_finetune.py --smoke
```

## Train

```bash
set PYTHONPATH=.
python scripts/run_finetune.py --epochs 10 --batch_size 32 --run_name my_run
```

Optional: `--attention` saves a CLS–patch cosine heatmap under `results/` after training (uses best checkpoint if present).

## Full Train/Val/Test Pipeline

```bash
set PYTHONPATH=.
python scripts/run_pipeline.py --epochs 10 --batch_size 32 --run_name my_run --val_split 0.1
```

- Epoch metrics are printed to console and written to `results/<run_name>_epochs.log`.
- Summary metrics append to `results/metrics.csv`.
- Best weights are saved to `checkpoints/<run_name>_best.pt`.
- Model selection uses validation split; final reporting uses the test set.

## Layout

- `src/config.py` — dataclass config
- `src/data/cifar100.py` — CIFAR-100 ETL / loaders
- `src/models/vit.py` — ViT-S/16
- `src/models/weights.py` — timm pretrained load + pos-embed resampling
- `src/train/finetune.py` — AMP fine-tune loop
- `src/eval/metrics.py`, `src/eval/attention.py` — metrics and optional figure
