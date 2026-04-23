from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, *, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    train_loader, _, test_loader = build_train_val_test_dataloaders(cfg)
    return train_loader, test_loader


def build_train_val_test_dataloaders(
    cfg: Config,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    data_cfg = cfg.data
    root = str(data_cfg.data_root.resolve())
    train_tf = build_transforms(data_cfg.image_size, is_train=True)
    eval_tf = build_transforms(data_cfg.image_size, is_train=False)

    train_aug_ds = datasets.CIFAR100(
        root=root, train=True, download=True, transform=train_tf
    )
    train_eval_ds = datasets.CIFAR100(
        root=root, train=True, download=False, transform=eval_tf
    )
    test_ds = datasets.CIFAR100(
        root=root, train=False, download=True, transform=eval_tf
    )

    pin = torch.cuda.is_available()
    g = torch.Generator()
    g.manual_seed(cfg.train.seed)
    split_gen = torch.Generator()
    split_gen.manual_seed(cfg.train.seed)

    total_train = len(train_aug_ds)
    val_size = int(total_train * data_cfg.val_split)
    val_size = max(1, min(val_size, total_train - 1))
    train_size = total_train - val_size
    train_indices, val_indices = torch.utils.data.random_split(
        range(total_train),
        [train_size, val_size],
        generator=split_gen,
    )
    train_ds = Subset(train_aug_ds, train_indices.indices)
    val_ds = Subset(train_eval_ds, val_indices.indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg.batch_size,
        shuffle=True,
        num_workers=data_cfg.num_workers,
        pin_memory=pin,
        persistent_workers=data_cfg.num_workers > 0,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg.eval_batch_size,
        shuffle=False,
        num_workers=data_cfg.num_workers,
        pin_memory=pin,
        persistent_workers=data_cfg.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=data_cfg.eval_batch_size,
        shuffle=False,
        num_workers=data_cfg.num_workers,
        pin_memory=pin,
        persistent_workers=data_cfg.num_workers > 0,
    )
    return train_loader, val_loader, test_loader
