"""
src/medication_classification/losses/supcon.py

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Implements Supervised Contrastive Loss (SupCon) for metric learning.

SupCon learns by comparing pairs of embeddings within a batch:
  - Pulls embeddings of the same class (positives) closer together
  - Pushes embeddings of different classes (negatives) apart

It is used as a WARMUP loss during the first freeze_epochs of training
before switching to ArcFace. The warmup builds a rough global structure
in the embedding space — clusters form before the angular margin is enforced.

HOW SUPCON WORKS
─────────────────────────────────────────────────────────────────────────────
For each anchor embedding i in a batch of B samples:

  1. Build a positive mask: mask[i,j] = 1 if label[j] == label[i] AND j != i
     (same class as anchor, but not the anchor itself)

  2. Compute pairwise cosine similarities scaled by temperature:
     logits[i,j] = dot(emb_i, emb_j) / temperature

  3. For anchor i, the loss is:
     -mean over positives j of:
       logits[i,j] - log(sum over all k≠i of exp(logits[i,k]))

     Intuitively: maximise similarity to positives relative to all negatives.

  4. Average over all anchors.

TEMPERATURE
─────────────────────────────────────────────────────────────────────────────
temperature=0.07 (default) is the value from the original SupCon paper.
Lower temperature = sharper distribution = harder training signal.
For warmup purposes 0.07 is appropriate — it encourages well-separated
clusters from the start.

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/losses/supcon.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.

    Used as a warmup loss before ArcFace. Trains the embedding space
    to cluster same-class samples together without requiring a fixed
    class centroid matrix (unlike ArcFace).

    Args:
        temperature: Logit scaling factor. Lower = harder training signal.
                     Default 0.07 from the original paper.

    Input:
        features: L2-normalised embeddings, shape [B, emb_dim].
                  Must be on the unit hypersphere — call F.normalize()
                  in the model's forward() before passing here.
        labels:   Integer class labels, shape [B].

    Returns:
        Scalar loss tensor.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,   # [B, emb_dim] — L2-normalised
        labels:   torch.Tensor,   # [B]
    ) -> torch.Tensor:
        device = features.device
        B      = features.shape[0]

        # ── Step 1: Build positive pair mask ──────────────────────────────
        # mask[i,j] = 1 if label[i] == label[j] AND i != j
        # Shape: [B, B]
        labels_col = labels.view(-1, 1)                        # [B, 1]
        same_class = torch.eq(labels_col, labels_col.T).float()  # [B, B]

        # Exclude self-comparisons (diagonal)
        not_self   = 1.0 - torch.eye(B, device=device)
        mask       = same_class * not_self                     # [B, B]

        # ── Step 2: Pairwise cosine similarities scaled by temperature ────
        # features are already L2-normalised so matmul = cosine similarity
        logits = torch.matmul(features, features.T) / self.temperature  # [B, B]

        # ── Step 3: Numerically stable log-softmax over non-self pairs ────
        # Subtract max for numerical stability (standard log-sum-exp trick)
        logits_max, _ = logits.max(dim=1, keepdim=True)
        logits        = logits - logits_max.detach()           # [B, B]

        # Mask out self-comparisons from the denominator
        exp_logits = torch.exp(logits) * not_self              # [B, B]

        # log P(j | i) = logits[i,j] - log(sum_k≠i exp(logits[i,k]))
        log_prob = logits - torch.log(
            exp_logits.sum(dim=1, keepdim=True) + 1e-12        # [B, 1]
        )                                                       # [B, B]

        # ── Step 4: Mean log-probability over positive pairs ──────────────
        # Numerator: sum of log_prob at positive positions
        pos_log_prob = (mask * log_prob).sum(dim=1)            # [B]

        # Denominator: number of positive pairs per anchor
        n_positives  = mask.sum(dim=1)                         # [B]
        n_positives_safe = n_positives.clamp(min=1)
        mean_log_prob_pos = pos_log_prob / n_positives_safe    # [B]

        # ── Step 5: Average only over anchors that have at least one positive
        valid_mask = (n_positives > 0).float()                 # [B]
        n_valid    = valid_mask.sum().clamp(min=1)

        loss = -(mean_log_prob_pos * valid_mask).sum() / n_valid

        return loss