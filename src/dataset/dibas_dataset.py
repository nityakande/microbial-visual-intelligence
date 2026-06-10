"""
DIBaS Dataset Loader — Digital Image of Bacterial Species
Dataset: http://misztal.edu.pl/software/databases/dibas/
33 bacterial species, ~660 microscopy images (20 per class)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Augmentation pipelines ──────────────────────────────────────────────────

def get_train_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=45, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.GridDistortion(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# ── Dataset ─────────────────────────────────────────────────────────────────

class DIBaSDataset(Dataset):
    """
    DIBaS microscopy dataset for bacterial species classification.

    Folder structure expected:
        data/raw/DIBaS/
            Acinetobacter_baumanii/
                image_001.jpg
                ...
            Actinomyces_israelii/
                ...
            ...
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        image_size: int = 224,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size

        self.transform = (
            get_train_transforms(image_size)
            if split == "train"
            else get_val_transforms(image_size)
        )

        # Collect all image paths + labels
        self.class_names = sorted([
            d.name for d in self.root_dir.iterdir() if d.is_dir()
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        image_paths, labels = [], []
        for cls in self.class_names:
            cls_dir = self.root_dir / cls
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
                for fp in cls_dir.glob(ext):
                    image_paths.append(fp)
                    labels.append(self.class_to_idx[cls])

        image_paths = np.array(image_paths)
        labels = np.array(labels)

        # Stratified split: train / val / test
        sss1 = StratifiedShuffleSplit(
            n_splits=1, test_size=(1 - train_ratio), random_state=seed
        )
        train_idx, temp_idx = next(sss1.split(image_paths, labels))

        rel_val = val_ratio / (1 - train_ratio)
        sss2 = StratifiedShuffleSplit(
            n_splits=1, test_size=(1 - rel_val), random_state=seed
        )
        val_idx_rel, test_idx_rel = next(
            sss2.split(image_paths[temp_idx], labels[temp_idx])
        )
        val_idx = temp_idx[val_idx_rel]
        test_idx = temp_idx[test_idx_rel]

        idx_map = {"train": train_idx, "val": val_idx, "test": test_idx}
        self.image_paths = image_paths[idx_map[split]]
        self.labels = labels[idx_map[split]]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        label = int(self.labels[idx])
        augmented = self.transform(image=img)
        return augmented["image"], torch.tensor(label, dtype=torch.long)

    def get_class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for imbalanced training."""
        counts = np.bincount(self.labels, minlength=len(self.class_names))
        weights = 1.0 / np.maximum(counts, 1)
        weights /= weights.sum()
        return torch.tensor(weights, dtype=torch.float32)

    def get_sampler(self) -> WeightedRandomSampler:
        """WeightedRandomSampler to oversample minority classes."""
        class_w = self.get_class_weights()
        sample_w = class_w[self.labels]
        return WeightedRandomSampler(
            weights=sample_w, num_samples=len(sample_w), replacement=True
        )


# ── Dataloader factory ───────────────────────────────────────────────────────

def build_dataloaders(
    root_dir: str,
    image_size: int = 224,
    batch_size: int = 16,
    num_workers: int = 4,
    seed: int = 42,
) -> dict:
    """Returns {'train': DataLoader, 'val': DataLoader, 'test': DataLoader}."""
    loaders = {}
    for split in ("train", "val", "test"):
        ds = DIBaSDataset(root_dir, split=split, image_size=image_size, seed=seed)
        sampler = ds.get_sampler() if split == "train" else None
        shuffle = split == "train" and sampler is None
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
        print(f"[{split:>5}] {len(ds):4d} images | {len(loaders[split])} batches")
    return loaders
