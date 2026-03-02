from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass
class DataConfig:
    data_root: str
    img_size: int
    batch_size: int
    num_workers: int
    augmentation: Dict


def build_transforms(cfg: DataConfig, train: bool = True):
    aug = cfg.augmentation
    if train:
        t = [transforms.Resize((cfg.img_size, cfg.img_size))]
        if aug.get("random_resized_crop", False):
            t = [transforms.RandomResizedCrop(cfg.img_size, scale=(0.8, 1.0))]
        if aug.get("horizontal_flip", False):
            t.append(transforms.RandomHorizontalFlip())
        if aug.get("vertical_flip", False):
            t.append(transforms.RandomVerticalFlip())
        if aug.get("rotation_degrees", 0) > 0:
            t.append(transforms.RandomRotation(aug["rotation_degrees"]))
        t.append(transforms.ToTensor())
        t.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
        if aug.get("random_erasing", False):
            t.append(transforms.RandomErasing())
        return transforms.Compose(t)
    else:
        return transforms.Compose([
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])


def build_datasets(cfg: DataConfig):
    root = Path(cfg.data_root)
    train_ds = datasets.ImageFolder(root / "train", transform=build_transforms(cfg, train=True))
    val_ds = datasets.ImageFolder(root / "val", transform=build_transforms(cfg, train=False))
    return train_ds, val_ds


def build_loaders(cfg: DataConfig):
    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_ds, val_ds, train_loader, val_loader


def build_specialist_subsets(
    train_ds,
    val_ds,
    target_class: str,
    train_limit_target: int,
    train_limit_other: int,
    val_limit_other: int,
) -> Tuple[Subset, Subset]:
    class_to_idx = train_ds.class_to_idx
    if target_class not in class_to_idx:
        raise ValueError(f"Target class {target_class} not in dataset classes")
    target_idx = class_to_idx[target_class]

    def select_indices(ds, limit_target, limit_other):
        idxs_target = []
        idxs_other = []
        for i, (_, y) in enumerate(ds.samples):
            if y == target_idx:
                idxs_target.append(i)
            else:
                idxs_other.append(i)
        # deterministic order (sorted by index)
        idxs_target = idxs_target[:limit_target] if limit_target else idxs_target
        # sample one per class for others
        if limit_other is not None:
            # limit_other per other class
            per_class_counts = {c: 0 for c in range(len(ds.classes)) if c != target_idx}
            selected_other = []
            for i in idxs_other:
                _, y = ds.samples[i]
                if per_class_counts[y] < limit_other:
                    per_class_counts[y] += 1
                    selected_other.append(i)
            idxs_other = selected_other
        return idxs_target + idxs_other

    train_indices = select_indices(train_ds, train_limit_target, train_limit_other)
    val_indices = select_indices(val_ds, None, val_limit_other)

    return Subset(train_ds, train_indices), Subset(val_ds, val_indices)
