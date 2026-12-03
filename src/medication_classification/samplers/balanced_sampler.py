"""
src/medication_classification/samplers/balanced_sampler.py

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Implements BalancedBatchSampler — a PyTorch batch sampler that yields
batches of exactly n_classes × n_samples indices, where each batch
contains exactly n_samples images from each of n_classes distinct classes.

This is the N-way K-shot sampling pattern used in metric learning:
  N = n_classes = number of classes per batch
  K = n_samples = number of images per class per batch

WHY THIS MATTERS FOR ARCFACE AND SUPCON
─────────────────────────────────────────────────────────────────────────────
ArcFace: batch size must be constant across all batches. ArcFace's
  weight matrix indexing performs a gather operation on the label tensor.
  A short batch (e.g. 14 instead of 16) with labels in [0, n_classes-1]
  is fine for ArcFace itself, but the gradient accumulation logic in
  Trainer divides loss by grad_accum_steps — inconsistent batch sizes
  cause inconsistent effective batch sizes and unstable training.

SupCon: needs at least 2 samples per class in the batch to form
  positive pairs. A batch where one class has only 1 representative
  produces mask.sum(1) == 0 for that sample → NaN loss.

Both requirements are satisfied by guaranteeing every yielded batch
has exactly n_classes × n_samples samples with exactly n_samples
per class.

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/samplers/balanced_sampler.py
"""

import random
from collections import defaultdict
from typing import Iterator

import numpy as np
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler):
    """
    Yields batches of exactly n_classes × n_samples indices.

    Each batch contains exactly n_samples images from each of n_classes
    distinct classes chosen uniformly at random from all available classes.

    Args:
        labels:    Array or list of integer class labels for the dataset.
                   Length must equal len(dataset).
        n_classes: Number of distinct classes per batch (N-way).
        n_samples: Number of images per class per batch (K-shot).
                   Minimum 2 when using SupCon loss (needs positive pairs).
                   Minimum 1 for ArcFace only.
        seed:      Random seed for reproducibility. Default None.

    Example:
        sampler = BalancedBatchSampler(
            labels=dataset.labels,
            n_classes=16,
            n_samples=2,
        )
        loader = DataLoader(dataset, batch_sampler=sampler)
        # Every batch: 16 classes × 2 samples = 32 images
        # Every batch is guaranteed to be exactly 32 images
    """

    def __init__(
        self,
        labels:    list[int] | np.ndarray,
        n_classes: int,
        n_samples: int,
        seed:      int | None = None,
    ) -> None:
        self.n_classes    = n_classes
        self.n_samples    = n_samples
        self.batch_size   = n_classes * n_samples
        self.seed         = seed

        # Build label → [indices] mapping
        # ── FIX: store the FULL original index list per class.
        # During __iter__ we always sample from this complete list
        # with replacement so classes are never exhausted.
        label_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            label_to_indices[int(label)].append(idx)

        self.label_to_indices: dict[int, list[int]] = dict(label_to_indices)
        self.labels_set: list[int] = sorted(self.label_to_indices.keys())
        self.n_labels   = len(self.labels_set)
        self.dataset_len = len(labels)

        # Validate that we have enough classes to form a batch
        if self.n_labels < n_classes:
            raise ValueError(
                f"Dataset has {self.n_labels} unique classes but "
                f"n_classes={n_classes} was requested. "
                f"Reduce n_classes to at most {self.n_labels}."
            )

        # Warn if any class has fewer samples than n_samples.
        # These classes will be sampled with replacement — not an error,
        # but worth knowing during development.
        thin_classes = [
            cls for cls, idxs in self.label_to_indices.items()
            if len(idxs) < n_samples
        ]
        if thin_classes:
            print(
                f"[BalancedBatchSampler] {len(thin_classes)} classes have "
                f"fewer than {n_samples} samples — will use replacement "
                f"sampling for these classes."
            )

    def __iter__(self) -> Iterator[list[int]]:
        """
        Yield batches of exactly batch_size = n_classes × n_samples indices.

        Each call to __iter__ produces a fresh epoch with its own random state.
        Classes are chosen uniformly at random without replacement per batch,
        but across batches all classes appear with equal probability.

        FIX — replacement sampling:
          For each selected class, sample n_samples indices from its
          complete original index list WITH replacement. This guarantees
          batch_size is always exactly n_classes × n_samples regardless
          of how many images the class has.

          Without replacement would exhaust classes after one appearance
          (most EPillID classes have only 2 images with n_samples=2).

        FIX — no class removal:
          Classes are never removed from the sampling pool. Every batch
          draws n_classes from the full set of available classes.
          The epoch terminates after __len__ batches, not when classes
          run out.
        """
        rng = random.Random(self.seed)

        n_batches = len(self)

        for _ in range(n_batches):
            # Sample n_classes from the full class set without replacement
            # (within one batch, each class appears at most once)
            selected_classes = rng.sample(self.labels_set, self.n_classes)

            batch: list[int] = []
            for cls in selected_classes:
                indices = self.label_to_indices[cls]

                # FIX: always sample with replacement from the full class list.
                # random.choices uses replacement — safe for any class size.
                # For classes with >= n_samples images this is equivalent to
                # sampling without replacement in expectation.
                sampled = rng.choices(indices, k=self.n_samples)
                batch.extend(sampled)

            # Batch is always exactly batch_size — no conditional check needed
            yield batch

    def __len__(self) -> int:
        """
        Number of batches per epoch.

        Computed as: dataset_length // batch_size
        This ensures the DataLoader iterates for a duration proportional
        to the full dataset, regardless of class imbalance.

        With 27,574 training images and batch_size=32:
          27,574 // 32 = 861 batches per epoch
        """
        return self.dataset_len // self.batch_size