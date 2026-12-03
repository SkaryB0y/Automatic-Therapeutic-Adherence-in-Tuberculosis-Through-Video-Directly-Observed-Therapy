"""
Kaggle Pill Detection Dataset Loader


class x_center y_center width height

Values are normalized between [0,1].
"""

from pathlib import Path
from typing import Tuple, List

import torch
from torch.utils.data import Dataset
from torchvision.io import read_image


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------


class KagglePillSegmentationDataset(Dataset):
    """
    PyTorch Dataset for Kaggle pill detection dataset
    """

    def __init__(
        self,
        dataset_root: Path,
        split: str = "train",
        transform=None,
    ):

        self.dataset_root = Path(dataset_root)
        self.transform = transform

        if split not in ["train", "val"]:
            raise ValueError("split must be 'train' or 'val'")

        self.image_dir = self.dataset_root / "images" / split
        self.label_dir = self.dataset_root / "labels" / split

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(f"Label directory not found: {self.label_dir}")

        self.images = sorted(list(self.image_dir.glob("*")))

        if len(self.images) == 0:
            raise RuntimeError("No images found in dataset")

    # ---------------------------------------------------------

    def __len__(self):
        return len(self.images)

    # ---------------------------------------------------------

    def _load_labels(self, label_path: Path, img_w: int, img_h: int):

        boxes = []
        labels = []

        if not label_path.exists():
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.int64),
            )

        with open(label_path, "r") as f:

            for line in f.readlines():

                cls, x, y, w, h = map(float, line.strip().split())

                # YOLO → Pascal VOC conversion
                x1 = (x - w / 2) * img_w
                y1 = (y - h / 2) * img_h
                x2 = (x + w / 2) * img_w
                y2 = (y + h / 2) * img_h

                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls))

        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels)

    # ---------------------------------------------------------

    def __getitem__(self, idx):

        img_path = self.images[idx]

        image = read_image(str(img_path)).float() / 255.0

        _, img_h, img_w = image.shape

        label_path = self.label_dir / f"{img_path.stem}.txt"

        boxes, labels = self._load_labels(label_path, img_w, img_h)

        target = {
            "boxes": boxes,
            "labels": labels,
        }

        if self.transform:
            image = self.transform(image)

        return image, target


# ---------------------------------------------------------
# Collate function for detection models
# ---------------------------------------------------------


def collate_fn(batch):

    images = []
    targets = []

    for img, target in batch:
        images.append(img)
        targets.append(target)

    return images, targets


# ---------------------------------------------------------
# Utility builder
# ---------------------------------------------------------


def build_kaggle_pill_datasets(dataset_root: Path, transform_train=None, transform_val=None):

    train_dataset = KagglePillSegmentationDataset(
        dataset_root,
        split="train",
        transform=transform_train,
    )

    val_dataset = KagglePillSegmentationDataset(
        dataset_root,
        split="val",
        transform=transform_val,
    )

    return train_dataset, val_dataset