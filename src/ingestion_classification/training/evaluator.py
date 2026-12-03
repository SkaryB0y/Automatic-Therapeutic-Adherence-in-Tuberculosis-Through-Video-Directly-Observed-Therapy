"""
src/ingestion_classification/training/evaluator.py

Batched test-set evaluation for all three ingestion models.
Mirror of trainer.py: Trainer handles training, Evaluator handles held-out testing.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

CLASS_NAMES: dict[str, list[str]] = {
    "ntu120": [str(i) for i in range(120)],
    "3class": ["background", "eating", "drinking"],
    "binary": ["background", "intake"],
    "binary_direct": ["background", "intake"],
}

# Suffix appended to run-dir names for each label mode.
_RUN_SUFFIX: dict[str, str] = {
    "ntu120": "_ntu120",
    "binary": "_binary",
    "3class": "",          # plain timestamp — no suffix
}


def find_best_pt(experiments_dir: Path, model_key: str, label_mode: str) -> Path | None:
    """Return best.pt from the most recent experiment run for this model/mode.

    Run directories are named <timestamp>[_binary|_ntu120]. The lexicographically
    latest matching directory is returned so new runs automatically take precedence.
    """
    model_dir = experiments_dir / model_key
    if not model_dir.exists():
        return None

    suffix = _RUN_SUFFIX.get(label_mode, "")
    other_suffixes = {s for s in _RUN_SUFFIX.values() if s and s != suffix}

    def _matches(d: Path) -> bool:
        name = d.name
        if suffix:
            return name.endswith(suffix)
        return not any(name.endswith(s) for s in other_suffixes)

    candidates = sorted(d for d in model_dir.iterdir() if d.is_dir() and _matches(d))
    if not candidates:
        return None

    best_pt = candidates[-1] / "best.pt"
    return best_pt if best_pt.exists() else None


def load_weights(model: nn.Module, path: Path, device: torch.device) -> None:
    """Load state dict from best.pt ('model_state' key) or .pth ('model' key)."""
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state", ckpt.get("model", ckpt))
    model.load_state_dict(state)


def compute_f1(cm: np.ndarray) -> tuple[list[float], float]:
    """Per-class F1 scores and macro-F1 from a confusion matrix."""
    n = cm.shape[0]
    f1s = []
    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p  = tp / max(tp + fp, 1)
        r  = tp / max(tp + fn, 1)
        f1s.append(2 * p * r / max(p + r, 1e-9))
    return f1s, float(np.mean(f1s))


@torch.no_grad()
def evaluate(
    model:      nn.Module,
    loader:     DataLoader,
    forward_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    device:     torch.device,
    n_classes:  int,
    label_mode: str,
    use_amp:    bool,
) -> dict:
    model.eval()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    t0 = time.time()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = forward_fn(model, x)
        preds = logits.argmax(1)
        for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
            cm[t, p] += 1
    elapsed = time.time() - t0

    n_test        = int(cm.sum())
    overall       = float(cm.diagonal().sum()) / max(n_test, 1)
    support       = cm.sum(axis=1)
    per_class_acc = (cm.diagonal() / np.maximum(support, 1)).tolist()
    f1_per, f1_macro = compute_f1(cm)
    names = CLASS_NAMES.get(label_mode, [str(i) for i in range(n_classes)])

    return {
        "label_mode":       label_mode,
        "n_test":           n_test,
        "overall_acc":      round(overall, 6),
        "per_class": [
            {
                "class":    names[i],
                "accuracy": round(per_class_acc[i], 6),
                "f1":       round(f1_per[i], 6),
                "support":  int(support[i]),
                "correct":  int(cm[i, i]),
            }
            for i in range(n_classes)
        ],
        "confusion_matrix": cm.tolist(),
        "f1_macro":         round(f1_macro, 6),
        "eval_time_s":      round(elapsed, 2),
        "ms_per_sample":    round(elapsed * 1000 / max(n_test, 1), 3),
    }


def save_result(result: dict, results_dir: Path, model_key: str, label_mode: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{model_key}_test_{label_mode}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    return out_path


def save_summary(summary_rows: list[dict], results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    # Union of all keys in insertion order — 3-class and binary rows have
    # different per-class columns (acc_eating vs acc_intake) so we can't
    # use only the first row's keys. restval="" fills absent fields.
    seen: set[str] = set()
    fieldnames: list[str] = []
    for row in summary_rows:
        for k in row:
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    csv_path = results_dir / "test_results_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(summary_rows)
    return csv_path


def remap_ntu120_logits(logits: torch.Tensor, target_mode: str) -> torch.Tensor:
    """Collapse 120-class NTU logits into the 3-class or binary label space.

    NTU label 0 = drink water → 3-class: drinking (2), binary: intake (1)
    NTU label 1 = eat meal    → 3-class: eating (1),   binary: intake (1)
    all others                → background (0)

    Returns a probability tensor in the target space so the standard
    evaluate() loop can consume it without any other changes.
    """
    probs = torch.softmax(logits, dim=1)       # (N, 120)

    if target_mode == "binary":
        intake     = probs[:, [0, 1]].sum(dim=1, keepdim=True)  # (N, 1)
        background = 1.0 - intake                                 # (N, 1)
        return torch.cat([background, intake], dim=1)             # (N, 2)

    # 3class: [background=0, eating=1, drinking=2]
    eating     = probs[:, [1]]              # NTU label 1 = eat meal
    drinking   = probs[:, [0]]             # NTU label 0 = drink water
    background = 1.0 - eating - drinking
    return torch.cat([background, eating, drinking], dim=1)       # (N, 3)
