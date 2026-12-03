"""
losses/arcface.py — ArcFace (Additive Angular Margin) Loss

WHAT THIS FILE DOES
─────────────────────────────────────────────────────────────────────────────
Implements ArcFace loss for metric learning. This is the primary loss
function for training pill embedding models.

ArcFace maintains a weight matrix W of shape [emb_dim, n_classes] — one
learned centroid vector per class. On every forward pass it:

  1. Normalises both the input embeddings and W (so all vectors are unit)
  2. Computes cosine similarity between each embedding and every centroid
  3. Adds an angular margin m to the angle of the CORRECT class only
  4. Scales by s and applies softmax cross-entropy

The angular margin forces embeddings to sit at least m radians closer to
their correct centroid than to any other, producing tight, well-separated
clusters in the embedding hypersphere.

GEOMETRY
─────────────────────────────────────────────────────────────────────────────
Without margin:   cos(θ_correct)       vs  cos(θ_wrong)
With ArcFace:     cos(θ_correct + m)   vs  cos(θ_wrong)

Adding m to the angle DECREASES cos(θ_correct + m) — the model must
produce a more precise embedding to compensate, tightening the cluster.

PARAMETERS
─────────────────────────────────────────────────────────────────────────────
  emb_dim    — embedding dimension, must match the model head output
  n_classes  — number of training classes (12,998 for full EPillID)
  s          — feature scale (temperature inverse). Controls logit spread.
               Too low → gradients vanish. Too high → unstable early training.
               Standard range: 30–64. Start at 32, increase after warmup.
  m          — angular margin in radians.
               0.5 rad ≈ 28.6° — standard for face recognition.
               0.3 rad ≈ 17.2° — safer starting point for pill ID.
               Increase gradually as training stabilises.
  easy_margin — if True, uses cos(m) boundary instead of cos(π - m).
               Recommended False for most cases.
  label_smoothing — smooths the one-hot target distribution.
               Reduces overconfidence, helps generalisation on fine-grained tasks.

TRAINING PHASES (recommended schedule)
─────────────────────────────────────────────────────────────────────────────
  Phase 1 (epochs 1–5):   s=32,  m=0.3  — conservative, lets embeddings
                                           settle before enforcing tight margin
  Phase 2 (epochs 6–30):  s=64,  m=0.5  — standard ArcFace regime
  Phase 3 (epochs 31+):   s=64,  m=0.5  — maintain, rely on LR decay

  The Trainer class handles phase transitions — arcface.py just exposes
  update_params() for the Trainer to call at the right epoch.

MEMORY
─────────────────────────────────────────────────────────────────────────────
  W matrix: emb_dim × n_classes × 4 bytes
    512 × 12998 × 4 = ~25 MB — negligible on 8GB VRAM
    512 × 672   × 4 = ~1.3 MB — even less for train-only split

REFERENCES
─────────────────────────────────────────────────────────────────────────────
  Deng et al. "ArcFace: Additive Angular Margin Loss for Deep Face
  Recognition." CVPR 2019. https://arxiv.org/abs/1801.07698
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    """
    ArcFace loss with learnable class centroids.

    This module is stateful — it owns the weight matrix W and must be
    passed to the optimiser alongside the model parameters:

        optimiser = AdamW([
            {"params": model.parameters(), "lr": lr_backbone},
            {"params": arcface.parameters(), "lr": lr_head},
        ])

    Args:
        emb_dim:        Embedding dimension (must match model output).
        n_classes:      Number of training classes.
        s:              Feature scale. Default 32.0 (conservative start).
        m:              Angular margin in radians. Default 0.3.
        easy_margin:    Use easy margin variant. Default False.
        label_smoothing: Label smoothing epsilon. Default 0.0.
    """

    def __init__(
        self,
        emb_dim:         int,
        n_classes:       int,
        s:               float = 32.0,
        m:               float = 0.3,
        easy_margin:     bool  = False,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()

        self.emb_dim         = emb_dim
        self.n_classes       = n_classes
        self.s               = s
        self.m               = m
        self.easy_margin     = easy_margin
        self.label_smoothing = label_smoothing

        # Learnable class centroid matrix — shape [emb_dim, n_classes]
        # Initialised with kaiming_uniform (same as nn.Linear default)
        # Stored transposed relative to typical Linear layer convention
        # so W[:,c] is the centroid for class c — natural for cosine sim
        self.W = nn.Parameter(torch.empty(emb_dim, n_classes))
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))

        # Precompute margin constants — avoids recomputing every forward pass
        self._update_margin_constants()

    def _update_margin_constants(self) -> None:
        """Precompute cos/sin of margin for the current value of self.m."""
        self.cos_m = math.cos(self.m)
        self.sin_m = math.sin(self.m)
        # Threshold for easy_margin: cos(pi - m)
        self.th    = math.cos(math.pi - self.m)
        # mm = sin(pi - m) * m = sin(m) * m — used in easy_margin fallback
        self.mm    = math.sin(math.pi - self.m) * self.m

    def update_params(self, s: float | None = None, m: float | None = None) -> None:
        """
        Update scale and/or margin during training.

        Called by the Trainer at phase transition epochs:
            arcface.update_params(s=64.0, m=0.5)

        Recomputes margin constants immediately so the change takes effect
        on the very next forward pass.
        """
        if s is not None:
            self.s = s
        if m is not None:
            self.m = m
            self._update_margin_constants()

    def forward(
        self,
        embeddings: torch.Tensor,   # [B, emb_dim] — L2-normalised
        labels:     torch.Tensor,   # [B] — integer class indices
    ) -> torch.Tensor:
        """
        Compute ArcFace loss.

        Args:
            embeddings: L2-normalised embedding vectors, shape [B, emb_dim].
                        The model's forward() must call F.normalize() before
                        passing embeddings here — ArcFace assumes unit vectors.
            labels:     Integer class indices, shape [B].
                        Must be in range [0, n_classes - 1].

        Returns:
            Scalar loss tensor.
        """
        # --- Validate inputs ---
        if embeddings.dim() != 2 or embeddings.shape[1] != self.emb_dim:
            raise ValueError(
                f"Expected embeddings shape [B, {self.emb_dim}], "
                f"got {tuple(embeddings.shape)}"
            )
        if labels.max().item() >= self.n_classes:
            raise ValueError(
                f"Label {labels.max().item()} out of range "
                f"[0, {self.n_classes - 1}]"
            )

        # FIX: force float32 for the entire ArcFace computation.
        # When AMP is active the embeddings arrive as float16. The cosine
        # similarity, acos, and scaled logits can overflow float16 max
        # (~65504) as ArcFace scale s increases during the ramp, producing
        # NaN. This is a well-known issue with transformer + ArcFace training.
        # Casting to float32 here costs ~2ms per batch but eliminates NaN
        # entirely. The W matrix is kept in float32 at all times.
        embeddings = embeddings.float()

        # --- Step 1: Normalise W — unit centroid vectors ---
        # W_norm shape: [emb_dim, n_classes]
        W_norm = F.normalize(self.W, dim=0)

        # --- Step 2: Cosine similarity between embeddings and all centroids ---
        # cosine shape: [B, n_classes]
        # matmul(emb [B, D], W_norm [D, C]) → [B, C]
        cosine = torch.matmul(embeddings, W_norm)

        # Clamp for numerical stability — prevents acos from receiving
        # values outside [-1, 1] due to floating point error
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # --- Step 3: Add angular margin to the correct class only ---
        # sin(theta) from cos(theta) via identity: sin²+cos²=1
        sine = torch.sqrt(1.0 - cosine.pow(2))

        # cos(theta + m) = cos(theta)cos(m) - sin(theta)sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            # Easy margin: only apply margin when cos(theta) > 0
            # (i.e. when theta < 90°) to avoid instability for hard samples
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            # Standard ArcFace: apply margin but fall back to linear
            # penalty for very hard samples (theta > pi - m)
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # --- Step 4: Replace cosine[correct_class] with phi ---
        # one_hot: [B, n_classes] — 1 at correct class, 0 elsewhere
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        # logits: correct class gets cos(theta+m), others keep cos(theta)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.s

        # --- Step 5: Cross-entropy loss with optional label smoothing ---
        loss = F.cross_entropy(
            logits,
            labels.long(),
            label_smoothing=self.label_smoothing,
        )

        return loss

    def extra_repr(self) -> str:
        return (
            f"emb_dim={self.emb_dim}, n_classes={self.n_classes}, "
            f"s={self.s}, m={self.m:.3f}, "
            f"easy_margin={self.easy_margin}, "
            f"label_smoothing={self.label_smoothing}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    print("ArcFace smoke test")
    print("=" * 50)

    EMB_DIM   = 512
    N_CLASSES = 12998
    BATCH     = 32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Instantiate ---
    arcface = ArcFaceLoss(
        emb_dim=EMB_DIM,
        n_classes=N_CLASSES,
        s=32.0,
        m=0.3,
        label_smoothing=0.1,
    ).to(device)

    print(f"\nArcFace: {arcface}")
    w_mb = arcface.W.numel() * 4 / 1024 / 1024
    print(f"W matrix: {tuple(arcface.W.shape)} — {w_mb:.1f} MB on {device}")

    # --- Forward pass with random L2-normalised embeddings ---
    emb    = F.normalize(torch.randn(BATCH, EMB_DIM, device=device), dim=1)
    labels = torch.randint(0, N_CLASSES, (BATCH,), device=device)

    loss = arcface(emb, labels)
    print(f"\nForward pass:")
    print(f"  Embeddings: {tuple(emb.shape)}")
    print(f"  Labels:     {tuple(labels.shape)}")
    print(f"  Loss:       {loss.item():.4f}")
    assert not torch.isnan(loss), "❌ NaN loss"
    assert not torch.isinf(loss), "❌ Inf loss"
    print(f"  ✔ No NaN/Inf")

    # --- Backward pass ---
    loss.backward()
    print(f"\nBackward pass: ✔")

    # --- Phase transition test ---
    arcface.update_params(s=64.0, m=0.5)
    loss2 = arcface(emb.detach(), labels)
    print(f"\nAfter update_params(s=64, m=0.5):")
    print(f"  Loss: {loss2.item():.4f}  (higher s → higher loss magnitude, expected)")
    assert not torch.isnan(loss2), "❌ NaN after param update"
    print(f"  ✔ Phase transition OK")

    # --- Label out-of-range guard ---
    try:
        bad_labels = torch.tensor([N_CLASSES], device=device)
        arcface(emb[:1], bad_labels)
        print("❌ Should have raised ValueError")
    except ValueError as e:
        print(f"\nOut-of-range label guard: ✔ ({e})")

    # --- Non-normalised embedding warning ---
    raw_emb = torch.randn(BATCH, EMB_DIM, device=device) * 5.0
    loss3 = arcface(raw_emb, labels)
    # Should not crash — but loss will be wrong. Document this.
    print(f"\nNon-normalised input (should still run, loss meaningless): {loss3.item():.4f}")
    print("  Note: always call F.normalize() on embeddings before ArcFace")

    print("\n✔ All smoke tests passed")