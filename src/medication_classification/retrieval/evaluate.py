"""
src/medication_classification/retrieval/evaluate.py

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Standalone retrieval evaluation functions.

Computes Recall@K by comparing query embeddings (consumer photos) against
gallery embeddings (NIH reference scans) using cosine similarity.

These functions are used in two places:
  1. Trainer._evaluate() — called every eval_every epochs during training
  2. build_index.py / scripts — called after training for final evaluation

WHAT WAS WRONG BEFORE
─────────────────────────────────────────────────────────────────────────────
Previous evaluate.py:
  - Missing cv2 import (would crash on first call)
  - Row-by-row iteration — 546 separate GPU forward passes
  - Used "pilltype_id" column — wrong for new CSVs
  - No batching — GPU at ~5% utilisation

Current:
  - Fully batched via embed_dataset()
  - Uses "retrieval_label" column (correct for retrieval CSVs)
  - Returns a structured EvalResult with R@1, R@5, per-class breakdown
  - Saves results to CSV for comparison across model checkpoints

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/retrieval/evaluate.py
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from medication_classification.retrieval.embedder import embed_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    """
    Structured container for retrieval evaluation results.

    Attributes:
        recall_at_1:     Recall@1 over all query images.
        recall_at_5:     Recall@5 over all query images.
        n_query:         Total number of query images evaluated.
        n_gallery:       Total number of gallery images.
        n_classes:       Number of unique classes in the eval set.
        per_class_r1:    Dict mapping class label → Recall@1 for that class.
                         Useful for identifying which pill types are hardest.
        model_name:      Model identifier for logging.
        gallery_name:    Gallery CSV name (e.g. "gallery_2shot").
        split:           Split name ("val" or "test").
    """
    recall_at_1:   float
    recall_at_5:   float
    n_query:       int
    n_gallery:     int
    n_classes:     int
    per_class_r1:  dict[int, float] = field(default_factory=dict)
    model_name:    str = ""
    gallery_name:  str = ""
    split:         str = ""

    def print_summary(self) -> None:
        print(f"\n{'─'*50}")
        print(f"Retrieval Evaluation — {self.split} / {self.gallery_name}")
        print(f"  Model:      {self.model_name}")
        print(f"  Gallery:    {self.n_gallery} images")
        print(f"  Query:      {self.n_query} images")
        print(f"  Classes:    {self.n_classes}")
        print(f"  Recall@1:   {self.recall_at_1:.4f}  ({self.recall_at_1*100:.2f}%)")
        print(f"  Recall@5:   {self.recall_at_5:.4f}  ({self.recall_at_5*100:.2f}%)")

        if self.per_class_r1:
            r1_values = list(self.per_class_r1.values())
            hardest   = sorted(self.per_class_r1.items(), key=lambda x: x[1])[:5]
            print(f"\n  Per-class R@1:  min={min(r1_values):.2f}  "
                  f"max={max(r1_values):.2f}  "
                  f"mean={sum(r1_values)/len(r1_values):.2f}")
            print(f"  Hardest classes (label → R@1):")
            for label, r1 in hardest:
                print(f"    class {label:4d} → {r1:.2f}")
        print(f"{'─'*50}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "split":       self.split,
            "gallery":     self.gallery_name,
            "model":       self.model_name,
            "recall@1":    round(self.recall_at_1, 6),
            "recall@5":    round(self.recall_at_5, 6),
            "n_query":     self.n_query,
            "n_gallery":   self.n_gallery,
            "n_classes":   self.n_classes,
        }

    def save_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.to_dict().keys())
            if write_header:
                writer.writeheader()
            writer.writerow(self.to_dict())


# ─────────────────────────────────────────────────────────────────────────────
# Core recall computation
# ─────────────────────────────────────────────────────────────────────────────

def recall_at_k(
    query_embs:     np.ndarray,   # [N_query,   emb_dim]
    gallery_embs:   np.ndarray,   # [N_gallery, emb_dim]
    query_labels:   np.ndarray,   # [N_query]
    gallery_labels: np.ndarray,   # [N_gallery]
    k: int = 1,
) -> float:
    """
    Compute Recall@k using batched cosine similarity.

    Both embedding arrays must be L2-normalised (which the model's
    forward() guarantees) so cosine similarity = dot product.

    The computation is done in float32 on CPU to avoid GPU memory
    pressure when gallery + query are large. For very large galleries
    (10k+ images) consider chunked computation.

    Args:
        query_embs:     L2-normalised query embeddings.
        gallery_embs:   L2-normalised gallery embeddings.
        query_labels:   Integer class labels for queries.
        gallery_labels: Integer class labels for gallery images.
        k:              Number of top results to check.

    Returns:
        Recall@k as float in [0.0, 1.0].
    """
    q = torch.from_numpy(query_embs).float()    # [N_query,   D]
    g = torch.from_numpy(gallery_embs).float()  # [N_gallery, D]
    ql = torch.from_numpy(query_labels).long()
    gl = torch.from_numpy(gallery_labels).long()

    # cosine_sim[i, j] = similarity between query i and gallery image j
    cosine_sim = torch.matmul(q, g.T)                   # [N_query, N_gallery]

    # top_k_indices[i] = indices of k most similar gallery images for query i
    k_clamped    = min(k, cosine_sim.shape[1])
    top_k_idx    = cosine_sim.topk(k_clamped, dim=1).indices   # [N_query, k]

    # retrieved_labels[i, j] = label of the j-th retrieved gallery image
    retrieved    = gl[top_k_idx]                         # [N_query, k]

    # correct[i] = True if query label appears anywhere in top-k retrieved
    correct      = (retrieved == ql.unsqueeze(1)).any(dim=1)

    return correct.float().mean().item()


def per_class_recall_at_1(
    query_embs:     np.ndarray,
    gallery_embs:   np.ndarray,
    query_labels:   np.ndarray,
    gallery_labels: np.ndarray,
) -> dict[int, float]:
    """
    Compute Recall@1 broken down per class.

    Useful for diagnosing which pill types are hardest for the model —
    often reveals systematic confusion between visually similar pills
    (same shape/colour, different imprint).

    Returns:
        Dict mapping class label (int) → Recall@1 for that class.
    """
    q  = torch.from_numpy(query_embs).float()
    g  = torch.from_numpy(gallery_embs).float()
    ql = torch.from_numpy(query_labels).long()
    gl = torch.from_numpy(gallery_labels).long()

    cosine_sim  = torch.matmul(q, g.T)
    top1_idx    = cosine_sim.argmax(dim=1)
    top1_labels = gl[top1_idx]
    correct     = (top1_labels == ql)

    result: dict[int, float] = {}
    for cls in ql.unique().tolist():
        mask         = ql == cls
        result[cls]  = correct[mask].float().mean().item()

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Full evaluation pipeline
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_retrieval(
    model:          nn.Module,
    gallery_loader: DataLoader,
    query_loader:   DataLoader,
    device:         torch.device,
    use_amp:        bool = True,
    model_name:     str  = "",
    gallery_name:   str  = "",
    split:          str  = "val",
    compute_per_class: bool = False,
) -> EvalResult:
    """
    Run full retrieval evaluation: embed gallery + query, compute Recall@K.

    This is the correct evaluation pattern:
      gallery = NIH reference scans  (what we match against)
      query   = consumer photos      (what we try to identify)

    The two sets are embedded SEPARATELY, then compared. This is
    structurally impossible to confuse with self-similarity.

    Args:
        model:             Embedding model.
        gallery_loader:    DataLoader over gallery CSV.
        query_loader:      DataLoader over query CSV.
        device:            torch.device.
        use_amp:           Use AMP for faster inference.
        model_name:        For logging / EvalResult.
        gallery_name:      For logging / EvalResult (e.g. "gallery_2shot").
        split:             "val" or "test".
        compute_per_class: Also compute per-class Recall@1 (slower).

    Returns:
        EvalResult with R@1, R@5, and optional per-class breakdown.
    """
    # --- Embed gallery (NIH refs) ---
    gallery_embs, gallery_labels = embed_dataset(
        model, gallery_loader, device, use_amp=use_amp
    )

    # --- Embed query (consumer photos) ---
    query_embs, query_labels = embed_dataset(
        model, query_loader, device, use_amp=use_amp
    )

    # --- Recall@K ---
    r1 = recall_at_k(query_embs, gallery_embs, query_labels, gallery_labels, k=1)
    r5 = recall_at_k(query_embs, gallery_embs, query_labels, gallery_labels, k=5)

    # --- Per-class breakdown (optional — adds ~20% compute time) ---
    per_class: dict[int, float] = {}
    if compute_per_class:
        per_class = per_class_recall_at_1(
            query_embs, gallery_embs, query_labels, gallery_labels
        )

    return EvalResult(
        recall_at_1  = r1,
        recall_at_5  = r5,
        n_query      = len(query_labels),
        n_gallery    = len(gallery_labels),
        n_classes    = len(np.unique(query_labels)),
        per_class_r1 = per_class,
        model_name   = model_name,
        gallery_name = gallery_name,
        split        = split,
    )