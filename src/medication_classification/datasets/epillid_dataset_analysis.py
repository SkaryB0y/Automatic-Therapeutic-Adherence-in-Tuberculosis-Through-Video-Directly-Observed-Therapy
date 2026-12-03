"""
ePillID Dataset Loader (Research Version)

Features
--------
- Official 5-fold cross-validation support
- Automatic train/validation split
- Shared label encoder (train/val consistency)
- Class imbalance statistics
- BalancedBatchSampler for long-tail datasets
- Optional in-memory image caching
- Optional disk caching for fast reloads
- Debug mode for quick experiments
- Container-safe path handling
"""

from pathlib import Path
from typing import Optional, Dict, Tuple, List
from collections import Counter, defaultdict

import random
import pandas as pd
import torch

from torchvision.io import read_image
from torch.utils.data import Dataset, Sampler


# -------------------------------------------------------
# Dataset
# -------------------------------------------------------


class EPillIDDataset(Dataset):
    """
    PyTorch Dataset for ePillID pill classification
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        data_root: Path,
        transform=None,
        cache_images: bool = False,
        disk_cache: bool = False,
        debug_samples: Optional[int] = None,
        label_to_id: Optional[Dict[str, int]] = None,
    ):

        self.data_root = Path(data_root)
        self.transform = transform
        self.cache_images = cache_images
        self.disk_cache = disk_cache

        df = dataframe.reset_index(drop=True)

        # Debug mode
        if debug_samples is not None:
            df = df.sample(debug_samples, random_state=42).reset_index(drop=True)

        # Absolute image paths
        df["abs_path"] = df["image_path"].apply(
            lambda p: self.data_root / "classification_data" / p
        )

        # Validate images exist
        missing = df["abs_path"].apply(lambda p: not p.exists()).sum()
        if missing > 0:
            raise RuntimeError(f"{missing} images missing from dataset")

        # Shared label encoder
        if label_to_id is None:
            unique_labels = sorted(df["label"].unique())
            self.label_to_id = {label: i for i, label in enumerate(unique_labels)}
        else:
            self.label_to_id = label_to_id

        self.id_to_label = {v: k for k, v in self.label_to_id.items()}

        df["label_id"] = df["label"].map(self.label_to_id)

        self.df = df

        # RAM cache
        self.image_cache = {}

        # Disk cache
        self.cache_dir = self.data_root / "tensor_cache"

        if self.disk_cache:
            self.cache_dir.mkdir(exist_ok=True)

        if self.cache_images:
            print("Caching images in RAM...")
            for idx in range(len(self.df)):
                self.image_cache[idx] = self._load_image(idx)

    def _load_image(self, idx):

        row = self.df.iloc[idx]
        path = row["abs_path"]

        # Disk cache path
        if self.disk_cache:
            cache_file = self.cache_dir / f"{path.stem}.pt"

            if cache_file.exists():
                return torch.load(cache_file)

        # Fast load using torchvision
        image = read_image(str(path)).float() / 255.0

        # Save disk cache
        if self.disk_cache:
            torch.save(image, cache_file)

        return image

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        if self.cache_images:
            image = self.image_cache[idx]
        else:
            image = self._load_image(idx)

        label = self.df.iloc[idx]["label_id"]

        if self.transform:
            image = self.transform(image)

        return image, label

    # -------------------------------------------------------
    # Dataset utilities
    # -------------------------------------------------------

    def get_class_distribution(self) -> Dict[int, int]:
        counts = Counter(self.df["label_id"])
        return dict(counts)

    def print_class_statistics(self):

        counts = self.get_class_distribution()

        num_classes = len(counts)
        num_samples = len(self.df)

        min_samples = min(counts.values())
        max_samples = max(counts.values())
        mean_samples = sum(counts.values()) / num_classes

        print("Dataset statistics")
        print("------------------")
        print(f"Samples      : {num_samples}")
        print(f"Classes      : {num_classes}")
        print(f"Min samples  : {min_samples}")
        print(f"Max samples  : {max_samples}")
        print(f"Mean samples : {mean_samples:.2f}")


# -------------------------------------------------------
# Balanced Batch Sampler
# -------------------------------------------------------


class BalancedBatchSampler(Sampler):

    """
    Samples balanced batches:
    N classes × M samples per class
    """

    def __init__(
        self,
        labels: List[int],
        n_classes: int,
        n_samples: int,
    ):

        self.labels = labels
        self.labels_set = list(set(labels))
        self.label_to_indices = defaultdict(list)

        for idx, label in enumerate(labels):
            self.label_to_indices[label].append(idx)

        for label in self.labels_set:
            random.shuffle(self.label_to_indices[label])

        self.n_classes = n_classes
        self.n_samples = n_samples
        self.batch_size = n_classes * n_samples

    def __iter__(self):

        while True:

            classes = random.sample(self.labels_set, self.n_classes)

            batch = []

            for cls in classes:

                indices = self.label_to_indices[cls]

                if len(indices) < self.n_samples:
                    indices = random.choices(indices, k=self.n_samples)
                else:
                    indices = random.sample(indices, self.n_samples)

                batch.extend(indices)

            yield batch

    def __len__(self):
        return len(self.labels) // self.batch_size


# -------------------------------------------------------
# Fold utilities
# -------------------------------------------------------


def load_epillid_dataframe(data_root: Path, fold_index: int) -> pd.DataFrame:
    """
    Loads one of the 5 fold files.

    Supports files with or without .csv extension.
    """

    folds_dir = (
        Path(data_root)
        / "folds"
        / "pilltypeid_nih_sidelbls0.01_metric_5folds"
        / "base"
    )

    base_name = f"pilltypeid_nih_sidelbls0.01_metric_5folds_{fold_index}"

    fold_file = folds_dir / base_name
    fold_file_csv = folds_dir / f"{base_name}.csv"

    if fold_file.exists():
        target = fold_file
    elif fold_file_csv.exists():
        target = fold_file_csv
    else:
        raise FileNotFoundError(
            f"Fold file not found. Checked:\n{fold_file}\n{fold_file_csv}"
        )

    print(f"Loading fold file: {target.name}")

    df = pd.read_csv(target)

    # Prevent pandas dtype issues with paths
    df["image_path"] = df["image_path"].astype(str)

    return df


def create_train_val_split(
    data_root: Path,
    val_fold: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    dfs = []

    for fold in range(5):
        df = load_epillid_dataframe(data_root, fold)
        df["fold"] = fold
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)

    val_mask = full_df["fold"] == val_fold
    train_mask = ~val_mask

    train_df = full_df.loc[train_mask]
    val_df = full_df.loc[val_mask]

    return train_df, val_df


def build_label_encoder(df: pd.DataFrame):

    unique_labels = sorted(df["label"].unique())

    label_to_id = {label: i for i, label in enumerate(unique_labels)}

    return label_to_id


# -------------------------------------------------------
# Dataset builder
# -------------------------------------------------------


def build_epillid_datasets(
    data_root: Path,
    val_fold: int,
    transform_train=None,
    transform_val=None,
    cache_images: bool = False,
    disk_cache: bool = False,
    debug_samples: Optional[int] = None,
):

    train_df, val_df = create_train_val_split(data_root, val_fold)

    full_df = pd.concat([train_df, val_df])
    label_to_id = build_label_encoder(full_df)

    train_dataset = EPillIDDataset(
        train_df,
        data_root,
        transform=transform_train,
        cache_images=cache_images,
        disk_cache=disk_cache,
        debug_samples=debug_samples,
        label_to_id=label_to_id,
    )

    val_dataset = EPillIDDataset(
        val_df,
        data_root,
        transform=transform_val,
        cache_images=cache_images,
        disk_cache=disk_cache,
        debug_samples=debug_samples,
        label_to_id=label_to_id,
    )

    return train_dataset, val_dataset


# -------------------------------------------------------
# Sampler builder
# -------------------------------------------------------


def build_balanced_sampler(dataset, n_classes=16, n_samples=4):

    labels = dataset.df["label_id"].tolist()

    sampler = BalancedBatchSampler(
        labels,
        n_classes=n_classes,
        n_samples=n_samples,
    )

    return sampler