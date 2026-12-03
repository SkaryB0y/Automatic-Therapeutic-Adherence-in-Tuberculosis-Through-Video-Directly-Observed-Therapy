"""
src/ingestion_classification/losses/focal.py

Focal loss (Lin et al., 2017) with optional per-class alpha weighting.
Used by all three training scripts to handle the severe class imbalance in
NTU RGB+D re-labelling (~1.7% eating/drinking vs ~98% background).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Parameters
    ----------
    gamma           : focusing exponent — 2.0 recommended (per spec)
    weight          : per-class weight tensor; use compute_class_weights() output
    reduction       : "mean" | "sum"
    label_smoothing : smoothing factor ε applied to cross-entropy targets (0 = off)
    """

    def __init__(
        self,
        gamma:           float = 2.0,
        weight:          torch.Tensor | None = None,
        reduction:       str = "mean",
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma           = gamma
        self.reduction       = reduction
        self.label_smoothing = label_smoothing
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None   # type: ignore[assignment]

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (N, C) raw model output
        targets : (N,)   integer class labels
        """
        ce   = F.cross_entropy(logits, targets,
                               weight=self.weight, reduction="none",
                               label_smoothing=self.label_smoothing)   # (N,)
        pt   = torch.exp(-ce)
        loss = (1.0 - pt) ** self.gamma * ce

        return loss.mean() if self.reduction == "mean" else loss.sum()
