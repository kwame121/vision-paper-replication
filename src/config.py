from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    data_root: Path = Path("datasets")
    image_size: int = 224
    num_workers: int = 0
    batch_size: int = 32
    eval_batch_size: int = 128
    val_split: float = 0.1


@dataclass
class ModelConfig:
    timm_name: str = "vit_small_patch16_224"
    num_classes: int = 100
    patch_size: int = 16
    embed_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    head_warmup_epochs: int = 0
    seed: int = 42
    results_dir: Path = Path("results")
    epoch_log_dir: Path = Path("results")
    checkpoint_dir: Path = Path("checkpoints")
    run_name: str = "vit_s_cifar100"
    use_amp: bool = True
    grad_accum_steps: int = 1


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
