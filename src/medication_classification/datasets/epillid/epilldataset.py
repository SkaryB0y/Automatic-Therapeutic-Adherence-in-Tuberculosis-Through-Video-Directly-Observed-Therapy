"""
epilldataset.py — EPillID dataset and dataloader utilities.

TWO DATASET CLASSES
─────────────────────────────────────────────────────────────────────────────
EPillDataset          — training and standard classification evaluation.
                        Returns (image_tensor, label) pairs.
                        Uses the "label" column (0..N-1 per split).

EPillRetrievalDataset — retrieval evaluation (gallery and query sets).
                        Returns (image_tensor, retrieval_label, image_path).
                        Uses the "retrieval_label" column (0..N-1 per
                        retrieval split) so gallery and query share the
                        same label space for Recall@K computation.

COLUMN CONVENTIONS (from cleaned.csv / split CSVs)
─────────────────────────────────────────────────────────────────────────────
  class_id            — primary class identifier (NDC labeler-product)
  label               — integer label 0..N-1 for the current split
  retrieval_label     — integer label 0..N-1 within retrieval eval split
  is_ref              — True = NIH reference scan, False = consumer photo
  retrieval_eligible  — True = class has both NIH ref + consumer images
"""

import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from pathlib import Path
from typing import Any, Literal
import pandas as pd

DATA_ROOT = Path("/workspace/data/medication_classification/classification/ePillID_data")

# Primary class column — NDC labeler-product key
CLASS_COL = "class_id"

# ImageNet normalization — required for all pretrained timm models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Default input size — EfficientNetV2-M native resolution.
# MobileNetV4: 256, Swin-Base: 224.
# Passed explicitly via build_dataloader(input_size=...).
INPUT_SIZE = 300

# Valid split names — used to cast loop variables for the type checker
SplitName = Literal["train", "val", "test"]


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────

def get_train_transform(input_size: int = INPUT_SIZE) -> transforms.Compose:
    """
    Training augmentation for fine-grained pill classification.

    Design decisions:
      - RandomCrop from slightly oversized resize: avoids zooming out,
        which would lose imprint text detail
      - 180 degree rotation: pills have no canonical orientation
      - ColorJitter: bridges the domain gap between NIH scans (controlled
        lighting) and consumer photos (variable lighting, colour cast)
      - RandomErasing AFTER ToTensor: simulates partial occlusion
        and fingerprints on the pill surface
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((input_size + 32, input_size + 32)),
        transforms.RandomCrop(input_size),
        transforms.RandomRotation(degrees=180),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.05,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def get_val_transform(input_size: int = INPUT_SIZE) -> transforms.Compose:
    """
    Validation / test / retrieval transform — deterministic, no augmentation.

    Gallery and query embeddings must always use this transform so that
    cosine similarity scores are stable and reproducible across eval runs.
    """
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((input_size, input_size)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Training dataset
# ─────────────────────────────────────────────────────────────────────────────

class EPillDataset(Dataset):
    """
    Standard training / classification dataset.

    FIX — return type annotation:
      __getitem__ is typed as -> tuple[Any, int] rather than
      -> tuple[Tensor, int] because the transform pipeline runs inside
      __getitem__ and returns a PIL image, numpy array, or Tensor
      depending on which transforms are applied. The DataLoader collation
      step is what converts the individual items into batched Tensors.
      Annotating the return as Tensor would be a lie to the type checker.

    Args:
        df:              DataFrame from a split CSV.
        transform:       torchvision transform pipeline.
        retrieval_only:  If True, keep only rows where
                         retrieval_eligible == True.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
        retrieval_only: bool = False,
    ) -> None:
        if retrieval_only:
            if "retrieval_eligible" not in df.columns:
                raise ValueError(
                    "retrieval_only=True requires 'retrieval_eligible' column. "
                    "Re-run split_dataset.py to regenerate the CSVs."
                )
            df = df[df["retrieval_eligible"] == True].copy()

        self.transform = transform
        self.length    = len(df)

        # Cache as numpy arrays — avoids O(n) pandas iloc in __getitem__
        self.labels    = df["label"].values.astype(np.int64)
        self.paths     = df["image_path"].values.astype(str)
        self.class_ids = df[CLASS_COL].values.astype(str)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        # Return type is tuple[Any, int] — not tuple[Tensor, int] —
        # because the image is only a Tensor after DataLoader collation.
        # Individual __getitem__ calls return whatever the final transform
        # produces (Tensor after ToTensor + Normalize, but typed as Any
        # to match what torchvision transforms actually declare).
        rel_path = self.paths[idx].replace("\\", "/")
        img_path = (DATA_ROOT / rel_path).resolve()

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(
                f"Failed to read image at index {idx}: {img_path}\n"
                f"DATA_ROOT={DATA_ROOT}"
            )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, int(self.labels[idx])


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval evaluation dataset
# ─────────────────────────────────────────────────────────────────────────────

class EPillRetrievalDataset(Dataset):
    """
    Dataset for retrieval evaluation — gallery or query set.

    Returns (image, retrieval_label, image_path).

    The eval loop uses these three values to:
      1. Embed all gallery images  → gallery_embeddings [N_gallery, D]
      2. Embed all query images    → query_embeddings   [N_query,   D]
      3. Compute cosine similarity                      [N_query, N_gallery]
      4. For each query, find the nearest gallery neighbour
      5. Compare retrieved label to ground-truth → Recall@K

    Uses "retrieval_label" not "label" — both gallery and query CSVs
    share the same 0..N-1 label space within a retrieval split.

    Args:
        df:        DataFrame from a retrieval CSV — one of:
                     gallery_full.csv, gallery_1shot.csv,
                     gallery_2shot.csv, query.csv
        transform: Always use get_val_transform() here.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
    ) -> None:
        if "retrieval_label" not in df.columns:
            raise ValueError(
                "'retrieval_label' column not found. "
                "Re-run build_retrieval_splits.py to regenerate the CSVs."
            )

        self.transform  = transform
        self.length     = len(df)
        self.ret_labels = df["retrieval_label"].values.astype(np.int64)
        self.paths      = df["image_path"].values.astype(str)
        self.class_ids  = df[CLASS_COL].values.astype(str)
        self.is_ref     = df["is_ref"].values.astype(bool)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> tuple[Any, int, str]:
        # Same rationale as EPillDataset — image typed as Any, not Tensor,
        # because collation happens in the DataLoader, not here.
        rel_path = self.paths[idx].replace("\\", "/")
        img_path = (DATA_ROOT / rel_path).resolve()

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(
                f"Failed to read retrieval image at index {idx}: {img_path}"
            )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, int(self.ret_labels[idx]), self.paths[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Samplers
# ─────────────────────────────────────────────────────────────────────────────

def build_weighted_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    """
    Weighted sampler to counteract EPillID class imbalance.

    Most ref-only classes have exactly 2 images; retrieval-eligible
    classes have 2–19. Without weighting, high-frequency classes
    dominate training batches.

    Weight = 1 / class_frequency so every class contributes equally
    across an epoch regardless of image count.

    NOTE: Always pair with drop_last=True in the DataLoader when training
    with ArcFace — a partial final batch may contain classes with zero
    samples, destabilising the margin computation.
    """
    labels         = torch.tensor(df["label"].values, dtype=torch.long)
    counts         = torch.bincount(labels).clamp(min=1)
    weights        = 1.0 / counts.float()
    sample_weights = weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=len(sample_weights),
        replacement=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factories
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloader(
    csv_path:       str | Path,
    split:          SplitName,
    batch_size:     int  = 32,
    num_workers:    int  = 4,
    input_size:     int  = INPUT_SIZE,
    pin_memory:     bool = True,
    retrieval_only: bool = False,
) -> DataLoader:
    """
    Standard training / evaluation DataLoader from a split CSV.

    VRAM budget (RTX 3070 Ti, 8GB):
      EfficientNetV2-M  300px  batch=16  grad_accum=2  ~7.5 GB
      MobileNetV4-Large 256px  batch=32  grad_accum=1  ~5.0 GB
      Swin-Base         224px  batch=24  grad_accum=2  ~7.0 GB

    Args:
        csv_path:       Path to train.csv / val.csv / test.csv
        split:          "train", "val", or "test"
        batch_size:     Images per batch
        num_workers:    DataLoader workers (set 0 to debug)
        input_size:     Spatial resolution fed to transforms
        pin_memory:     Pin CPU memory for faster GPU transfer
        retrieval_only: Filter to retrieval_eligible rows only
    """
    df        = pd.read_csv(csv_path)
    transform = (
        get_train_transform(input_size)
        if split == "train"
        else get_val_transform(input_size)
    )
    dataset = EPillDataset(df, transform=transform, retrieval_only=retrieval_only)

    if split == "train":
        if retrieval_only and "retrieval_eligible" in df.columns:
            sampler_df = df[df["retrieval_eligible"] == True].copy()
        else:
            sampler_df = df
        sampler   = build_weighted_sampler(sampler_df)
        shuffle   = False   # mutually exclusive with sampler
        drop_last = True    # critical for ArcFace stability
    else:
        sampler   = None
        shuffle   = False
        drop_last = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
    )


def build_retrieval_dataloader(
    csv_path:    str | Path,
    batch_size:  int  = 64,
    num_workers: int  = 4,
    input_size:  int  = INPUT_SIZE,
    pin_memory:  bool = True,
) -> DataLoader:
    """
    DataLoader for retrieval evaluation — gallery or query set.

    Always deterministic (no shuffle, no augmentation).
    Larger default batch_size (64) because no gradients are computed.

    Typical usage in an eval loop:
        gallery_loader = build_retrieval_dataloader(retrieval_dir / "gallery_2shot.csv")
        query_loader   = build_retrieval_dataloader(retrieval_dir / "query.csv")

        gallery_embs, gallery_labels = embed_all(model, gallery_loader, device)
        query_embs,   query_labels   = embed_all(model, query_loader,   device)

        r1 = recall_at_k(query_embs, gallery_embs, query_labels, gallery_labels, k=1)
        r5 = recall_at_k(query_embs, gallery_embs, query_labels, gallery_labels, k=5)
    """
    df      = pd.read_csv(csv_path)
    dataset = EPillRetrievalDataset(df, transform=get_val_transform(input_size))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,        # never drop — every query counts for Recall@K
        persistent_workers=(num_workers > 0),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dataset_len(loader: DataLoader) -> int:
    """
    Safely retrieve dataset length from a DataLoader.

    PyTorch's DataLoader.dataset is typed as Dataset[T], which does not
    expose __len__ in its stub. Casting to the concrete class narrows the
    type so the type checker can verify the call is safe.
    """
    ds = loader.dataset
    assert isinstance(ds, (EPillDataset, EPillRetrievalDataset)), \
        f"Unexpected dataset type: {type(ds)}"
    return len(ds)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    splits_dir    = DATA_ROOT / "splits"
    retrieval_dir = DATA_ROOT / "retrieval"

    print("=" * 60)
    print("TRAINING DATALOADERS")
    print("=" * 60)

    # FIX — Literal type: the loop variable `split` is typed as `str` by
    # Python's type inference. Passing it directly to build_dataloader()
    # which expects SplitName = Literal["train", "val", "test"] causes a
    # type error even though the runtime values are always valid.
    # Solution: assert + cast using get_args to validate at runtime and
    # narrow the type statically.
    from typing import cast, get_args

    valid_splits = get_args(SplitName)  # ("train", "val", "test") at runtime

    for split_str in ["train", "val", "test"]:
        csv_path = splits_dir / f"{split_str}.csv"
        if not csv_path.exists():
            print(f"\n[{split_str}] CSV not found — skipping")
            continue

        assert split_str in valid_splits, f"Invalid split: {split_str}"
        split = cast(SplitName, split_str)  # narrows str → Literal

        loader = build_dataloader(
            csv_path, split=split, batch_size=8, num_workers=0
        )
        imgs, labels = next(iter(loader))

        print(f"\n[{split}]")
        print(f"  Dataset size:   {_dataset_len(loader)}")
        print(f"  Batch shape:    {imgs.shape}")
        print(f"  Labels:         {labels.tolist()}")
        print(f"  Pixel range:    [{imgs.min():.3f}, {imgs.max():.3f}]")
        assert imgs.min() > -5 and imgs.max() < 5, "❌ Normalization wrong"
        print(f"  Normalization:  ✔")

    print("\n" + "=" * 60)
    print("RETRIEVAL DATALOADERS")
    print("=" * 60)

    for split_str in ["val", "test"]:
        ret_dir = retrieval_dir / split_str
        if not ret_dir.exists():
            print(f"\n[{split_str}] Retrieval dir not found — skipping")
            continue

        for gallery_csv in ["gallery_1shot.csv", "gallery_2shot.csv", "query.csv"]:
            csv_path = ret_dir / gallery_csv
            if not csv_path.exists():
                continue

            loader = build_retrieval_dataloader(
                csv_path, batch_size=8, num_workers=0
            )
            imgs, ret_labels, paths = next(iter(loader))

            name = gallery_csv.replace(".csv", "")
            print(f"\n[{split_str} / {name}]")
            print(f"  Dataset size:      {_dataset_len(loader)}")
            print(f"  Batch shape:       {imgs.shape}")
            print(f"  Retrieval labels:  {ret_labels.tolist()}")
            print(f"  Sample paths:      {[p.split('/')[-1] for p in paths]}")
            assert imgs.min() > -5 and imgs.max() < 5, "❌ Normalization wrong"
            print(f"  Normalization:     ✔")

    print("\n✔ All smoke tests passed")