"""
src/ingestion_classification/inference/classifier.py

Sliding-window inference for ingestion detection models.

All three models (ST-GCN++, PoseC3D, 2s-AGCN) share the same sliding-window
strategy:
  - window_size = 144 frames, stride = 24 frames
  - Centre-weighted averaging (raised-cosine weights): windows near the
    temporal centre of the sequence contribute more than edge windows
  - frame_scores[t] = mean intake probability across all windows covering t

Class definitions
-----------------
  3-class : CLASSES = ["background", "eating", "drinking"], intake = P(eating) + P(drinking)
            -> intake_class_indices=[1, 2] (the default)
  binary  : CLASSES = ["background", "intake"], intake = P(intake)
            -> intake_class_indices=[1]
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

CLASSES    = ["background", "eating", "drinking"]
EAT_IDX    = 1
DRINK_IDX  = 2
N_CLASSES  = len(CLASSES)
WINDOW_SIZE = 144
STRIDE      = 24


def sliding_window_classify(
    landmarks:           np.ndarray,
    model:               nn.Module,
    device:              torch.device,
    forward_fn:          Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None,
    window_size:         int = WINDOW_SIZE,
    stride:              int = STRIDE,
    intake_class_indices: Sequence[int] = (EAT_IDX, DRINK_IDX),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run sliding-window inference on a landmark sequence.

    Parameters
    ----------
    landmarks  : (T, V, C) float32 — normalised MediaPipe output (V=27, C=3)
    model      : trained model in eval mode
    device     : torch device
    forward_fn : optional callable(model, x) → logits
                 Default: model(x)  where x is (1, C, T_win, V).
                 Override for PoseC3D (heatmap generation) or 2s-AGCN (bone).
    window_size, stride  : sliding-window parameters
    intake_class_indices : class indices summed to form the intake
                 probability — [1, 2] for a 3-class (background/eating/
                 drinking) model, [1] for a binary (background/intake) model.

    Returns
    -------
    avg_probs    : (num_classes,) float32 — centre-weighted average
    frame_scores : (T,)          float32 — per-frame intake probability
    """
    if forward_fn is None:
        forward_fn = lambda m, x: m(x)

    T = landmarks.shape[0]

    # ── Build windows ──────────────────────────────────────────────────────────
    if T <= window_size:
        padded = np.zeros((window_size, landmarks.shape[1], landmarks.shape[2]),
                          dtype=np.float32)
        padded[:T] = landmarks
        windows   = [padded]
        positions = [(0, T)]
    else:
        starts = list(range(0, T - window_size + 1, stride))
        last   = T - window_size
        if last not in starts:
            starts.append(last)
        windows   = [landmarks[s: s + window_size] for s in starts]
        positions = [(s, s + window_size) for s in starts]

    # ── Per-window inference ───────────────────────────────────────────────────
    all_probs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for w in windows:
            # (T_win, V, C) → (1, C, T_win, V)
            x = torch.FloatTensor(w.transpose(2, 0, 1)).unsqueeze(0).to(device)
            logits = forward_fn(model, x)
            probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
            all_probs.append(probs)

    # ── Centre-weighted average ────────────────────────────────────────────────
    n_win = len(all_probs)
    if n_win == 1:
        weights = np.array([1.0])
    else:
        idx     = np.arange(n_win, dtype=np.float32)
        raw     = 0.5 * (1.0 - np.cos(np.pi * idx / (n_win - 1)))
        weights = 0.1 + 0.9 * raw          # floor at 0.1 so no window is ignored
        weights /= weights.sum()

    avg_probs = np.average(all_probs, axis=0, weights=weights).astype(np.float32)

    # ── Per-frame intake scores ────────────────────────────────────────────────
    frame_scores = np.zeros(T, dtype=np.float32)
    frame_counts = np.zeros(T, dtype=np.float32)
    for (s, e), probs in zip(positions, all_probs):
        intake = float(sum(probs[i] for i in intake_class_indices))
        end    = min(e, T)
        frame_scores[s:end] += intake
        frame_counts[s:end] += 1.0

    mask = frame_counts > 0
    frame_scores[mask] /= frame_counts[mask]

    return avg_probs, frame_scores
