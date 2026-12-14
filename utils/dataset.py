"""
Dataset / dataloaders for panicle crops. Each side-view image is an
independent sample paired with half the whole-panicle threshed count
(paper Dataset Sec.). 

CSV format (required columns):
  image_path   — path relative to root_dir
  seed_count   — integer seed count
  split        — train | val | test
  source       — institution/dataset label (optional, used by evaluate_by_source.py)

Extra images in the folder that are not listed in the CSV are silently ignored.

Normalization: ImageNet mean/std. 



"""

import os
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
#  Augmentation pipeline
# ─────────────────────────────────────────────────────────────────────────────

class PanicleAugmentation:
    """
    Parameters
    ----------
    img_size   : square resolution fed to the model
    mode       : 'train' (heavy aug) | 'val' / 'test' (resize + normalize only)
    erase_prob : probability of random erasing (set 0 for val/test)
    """

    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(
        self,
        img_size:   int   = 224,
        mode:       str   = "train",
        erase_prob: float = 0.5,
    ):
        normalize = transforms.Normalize(self._MEAN, self._STD)

        if mode == "train":
            self.pipeline = transforms.Compose([
                transforms.Resize((img_size + 32, img_size + 32)),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(30),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                normalize,
                transforms.RandomErasing(
                    p=erase_prob, scale=(0.02, 0.25), value="random"),
            ])
        else:
            self.pipeline = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                normalize,
            ])

    def __call__(self, img):
        return self.pipeline(img)


# ─────────────────────────────────────────────────────────────────────────────
#  Labeled dataset
# ─────────────────────────────────────────────────────────────────────────────

class PanicleSeedDataset(Dataset):
    """
    Loads labeled panicle images from a CSV annotation file.

    Parameters
    ----------
    root_dir   : root directory; image_path in CSV is relative to this
    annotation : path to CSV with columns image_path, seed_count, split[, source]
    split      : which split to load ('train' | 'val' | 'test')
    transform  : PanicleAugmentation instance or any callable
    """

    def __init__(
        self,
        root_dir:   str,
        annotation: str,
        split:      str,
        transform:  Optional[object] = None,
    ):
        self.root_dir  = Path(root_dir)
        self.transform = transform

        df = pd.read_csv(annotation)
        required = {"image_path", "seed_count"}
        missing  = required - set(df.columns)
        if missing:
            raise KeyError(
                f"Annotation CSV missing required columns: {missing}")

        df["seed_count"] = df["seed_count"].astype(float)

        if "split" in df.columns:
            self.df = df[df["split"] == split].reset_index(drop=True)
        else:
            self.df = df.reset_index(drop=True)

    # Convenience attribute used by training script for normalization
    @property
    def counts(self):
        return self.df["seed_count"].values.tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = self.root_dir / row["image_path"]
        img      = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        count = torch.tensor(row["seed_count"], dtype=torch.float32)
        return img, count, row["image_path"]


# ─────────────────────────────────────────────────────────────────────────────
#  Convenience builder
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(
    root_dir:   str,
    annotation: str,
    batch_size: int = 32,
    img_size:   int = 224,
    num_workers: int = 4,
):
    """Returns dict of DataLoaders for train / val / test splits."""
    loaders = {}
    for split in ("train", "val", "test"):
        ds = PanicleSeedDataset(
            root_dir   = root_dir,
            annotation = annotation,
            split      = split,
            transform  = PanicleAugmentation(
                img_size   = img_size,
                mode       = split,
                erase_prob = 0.5 if split == "train" else 0.0,
            ),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size  = batch_size,
            shuffle     = (split == "train"),
            num_workers = num_workers,
            pin_memory  = True,
            drop_last   = (split == "train"),
        )
    return loaders
