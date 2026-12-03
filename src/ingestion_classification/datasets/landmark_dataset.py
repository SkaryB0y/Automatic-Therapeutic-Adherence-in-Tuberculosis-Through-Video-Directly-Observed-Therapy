"""
src/ingestion_classification/datasets/landmark_dataset.py

NTU RGB+D MediaPipe landmark dataset and derived-feature utilities shared by
all three model training scripts.

Annotation file (annotations_cross_subject.pkl) follows the PYSKL/MMAction2
convention:
    {
      "split": {"train": [frame_dir, ...], "val": [...], "test": [...]},
      "annotations": [
          {"frame_dir": "S001C001P001R001A001", "label": 0, "total_frames": 300},
          ...
      ]
    }

Labels are 0-indexed NTU action labels (0 = A001 = drink water, 1 = A002 =
eat meal/snack, …, 119 = A120).

Label remapping
---------------
  ntu120:
    NTU 0–119             → 0–119  (no remapping; all 120 action classes)

  3-class:
    NTU 0 (drink water)   → 2  (drinking)
    NTU 1 (eat meal)      → 1  (eating)
    *                     → 0  (background)

  binary:
    NTU {0, 1}            → 1  (intake)
    *                     → 0  (background)

  binary_direct:
    label is already the final 0/1 intake target (e.g. VDOT clips, labeled
    directly from ground-truth "Intake Performed" rather than an NTU action
    id) — passed through unchanged, no remap table involved.

Dataset __getitem__ returns
---------------------------
  x : (C=3, T=window_size, V=23) float32 joint-stream tensor
  y : int   remapped class label

Derived-feature helpers
-----------------------
  compute_bone_stream(x) → (N, C, T, V) bone tensors  (2s-AGCN)
  generate_heatmaps(x)   → (N, V, T, H, W) heatmap volumes  (PoseC3D)
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ingestion_classification.graph import BONE_PARENTS, FLIP_PAIRS, N_NODES

# ── Label mappings ─────────────────────────────────────────────────────────────
NTU_TO_3CLASS: dict[int, int] = {0: 2, 1: 1}   # drink→2, eat→1, rest→0
NTU_INTAKE    : set[int]       = {0, 1}
N_CLASSES_NTU120: int          = 120


def _map_label(ntu_label: int, label_mode: str) -> int:
    """Map a raw NTU 0-indexed action label to the target class index."""
    if label_mode == "ntu120":
        return ntu_label
    if label_mode == "binary":
        return 1 if ntu_label in NTU_INTAKE else 0
    if label_mode == "binary_direct":
        return int(ntu_label)   # already a final 0/1 label, pass through
    return NTU_TO_3CLASS.get(ntu_label, 0)   # 3class default

# ── Heatmap settings (for PoseC3D) ────────────────────────────────────────────
HEATMAP_SIZE  = 48      # H = W in pixels
HEATMAP_SIGMA = 3.0     # Gaussian spread (pixels)
HEATMAP_RANGE = 3.0     # norm_xy ∈ [-RANGE, +RANGE] → pixel [0, H/W]


# ── Dataset ────────────────────────────────────────────────────────────────────

class NTUMediaPipeDataset(Dataset):
    """
    Parameters
    ----------
    data_root   : directory containing per-clip .npy files of shape (T, 23, 3)
    ann_file    : path to annotations_cross_subject.pkl
    split       : "train" | "val" | "test"
    window_size : temporal window extracted per sample (default 144)
    label_mode  : "ntu120" | "3class" | "binary"
    augment     : random temporal crop + horizontal flip (train split only)
    """

    def __init__(
        self,
        data_root:   str | Path,
        ann_file:    str | Path,
        split:       Literal["train", "val", "test"],
        window_size: int = 144,
        label_mode:  Literal["ntu120", "3class", "binary", "binary_direct"] = "3class",
        augment:     bool = False,
    ):
        self.data_root   = Path(data_root)
        self.window_size = window_size
        self.label_mode  = label_mode
        self.augment     = augment

        with open(ann_file, "rb") as fh:
            data = pickle.load(fh)

        split_set = set(data["split"][split])
        ann_map   = {a["frame_dir"]: a for a in data["annotations"]}

        self.samples: list[tuple[Path, int]] = []
        skipped = 0
        for frame_dir in sorted(split_set):
            npy = self.data_root / f"{frame_dir}.npy"
            if not npy.exists() or frame_dir not in ann_map:
                skipped += 1
                continue
            self.samples.append((npy, ann_map[frame_dir]["label"]))

        print(f"[NTUMediaPipeDataset/{split}] {len(self.samples):,} samples "
              f"({skipped} missing .npy skipped)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        npy_path, ntu_label = self.samples[idx]
        lm = np.load(str(npy_path)).astype(np.float32)   # (T, V=23, C=3)
        lm = self._window(lm)

        if self.augment and random.random() < 0.5:
            lm = self._flip(lm)

        # (T, V, C) → (C, T, V)
        x = torch.from_numpy(lm.transpose(2, 0, 1))
        y = _map_label(ntu_label, self.label_mode)
        return x, y

    # ── Private ────────────────────────────────────────────────────────────────

    def _window(self, lm: np.ndarray) -> np.ndarray:
        T, V, C = lm.shape
        W = self.window_size
        if T <= W:
            out = np.zeros((W, V, C), dtype=np.float32)
            out[:T] = lm
            return out
        start = random.randint(0, T - W) if self.augment else (T - W) // 2
        return lm[start: start + W]

    def _flip(self, lm: np.ndarray) -> np.ndarray:
        out = lm.copy()
        out[:, :, 0] *= -1              # negate norm_x
        for a, b in FLIP_PAIRS:
            out[:, [a, b]] = out[:, [b, a]]
        return out


# ── Derived-feature helpers ────────────────────────────────────────────────────

def compute_bone_stream(x: torch.Tensor) -> torch.Tensor:
    """
    Compute bone (directed-edge) features for 2s-AGCN.

    x       : (N, C, T, V)  joint-stream batch
    Returns   (N, C, T, V)  bone[v] = joint[v] - joint[parent[v]]
    Root node (v=0) → bone = 0.
    """
    parents = torch.tensor(BONE_PARENTS, dtype=torch.long, device=x.device)
    return x - x[:, :, :, parents]


def generate_heatmaps(
    x:           torch.Tensor,
    H:           int   = HEATMAP_SIZE,
    W:           int   = HEATMAP_SIZE,
    sigma:       float = HEATMAP_SIGMA,
    coord_range: float = HEATMAP_RANGE,
) -> torch.Tensor:
    """
    Convert landmark batch to pseudo-heatmap volumes for PoseC3D.

    x       : (N, C=3, T, V)   norm_x, norm_y, conf per node
    Returns   (N, V, T, H, W)  per-landmark 2D Gaussian heatmaps

    Coordinate mapping:
      norm_xy ∈ [-coord_range, +coord_range] → pixel [0, 1] (then to H/W)
    Landmarks with conf = 0 produce a zero heatmap.
    """
    N, C, T, V = x.shape
    device = x.device

    # Grid in [0, 1]
    gy = torch.linspace(0, 1, H, device=device)
    gx = torch.linspace(0, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")   # (H, W)

    # Convert normalised coords to [0, 1]
    px   = (x[:, 0] + coord_range) / (2 * coord_range)        # (N, T, V)
    py   = (x[:, 1] + coord_range) / (2 * coord_range)
    conf = x[:, 2]                                             # (N, T, V)

    sigma_01 = sigma / H

    heatmaps = torch.zeros(N, V, T, H, W, device=device)
    for v in range(V):
        cx = px[:, :, v]    # (N, T)
        cy = py[:, :, v]
        c  = conf[:, :, v]  # (N, T)

        dx = grid_x[None, None] - cx[..., None, None]   # (N, T, H, W)
        dy = grid_y[None, None] - cy[..., None, None]
        g  = torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma_01 ** 2))
        heatmaps[:, v] = g * c[..., None, None]

    return heatmaps                                            # (N, V, T, H, W)


# ── Class-weight utility ───────────────────────────────────────────────────────

def compute_class_weights(
    dataset: NTUMediaPipeDataset,
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Inverse-frequency class weights to compensate for label imbalance.

    Returns
    -------
    weights : (n_classes,) float32 tensor  — pass to Trainer / FocalLoss
    counts  : (n_classes,) int64 ndarray   — pass to trainer.log_class_info()
    """
    if dataset.label_mode == "ntu120":
        n_cls = N_CLASSES_NTU120
    elif dataset.label_mode in ("binary", "binary_direct"):
        n_cls = 2
    else:
        n_cls = 3
    counts = np.zeros(n_cls, dtype=np.float64)
    for _, ntu_label in dataset.samples:
        counts[_map_label(ntu_label, dataset.label_mode)] += 1
    w = counts.sum() / (n_cls * np.maximum(counts, 1))
    print(f"[dataset] class counts : {counts.astype(int)}")
    print(f"[dataset] class weights: {w.round(2)}")
    return torch.FloatTensor(w), counts


# ── DataLoader factory ─────────────────────────────────────────────────────────

def build_loader(
    data_root:   str | Path,
    ann_file:    str | Path,
    split:       Literal["train", "val", "test"],
    window_size: int = 144,
    label_mode:  Literal["ntu120", "3class", "binary", "binary_direct"] = "3class",
    batch_size:  int = 32,
    num_workers: int = 4,
) -> tuple[DataLoader, NTUMediaPipeDataset]:
    ds = NTUMediaPipeDataset(
        data_root=data_root, ann_file=ann_file,
        split=split, window_size=window_size,
        label_mode=label_mode, augment=(split == "train"),
    )

    # For imbalanced modes (3class / binary) use WeightedRandomSampler so every
    # training batch has a controlled class ratio instead of ~98% background.
    # NTU120 is skipped because the 120-class distribution is roughly uniform.
    sampler = None
    if split == "train" and label_mode != "ntu120":
        class_w, _ = compute_class_weights(ds)
        sample_w   = [
            class_w[_map_label(ntu_label, label_mode)].item()
            for _, ntu_label in ds.samples
        ]
        sampler = WeightedRandomSampler(
            sample_w, num_samples=len(ds), replacement=True
        )

    loader = DataLoader(
        ds,
        batch_size  = batch_size,
        sampler     = sampler,
        shuffle     = (split == "train" and sampler is None),
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = (split == "train"),
    )
    return loader, ds
