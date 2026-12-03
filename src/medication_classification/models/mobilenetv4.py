"""
src/medication_classification/models/mobilenetv4.py

MODEL CHOICE
─────────────────────────────────────────────────────────────────────────────
mobilenetv4_conv_medium.e250_r384_in12k

  Params:       8.4M   (vs 20M for EfficientNetV2-S)
  Pretraining:  ImageNet-12k (large-scale, better transfer than in1k)
  num_features: 960
  Input:        224×224 (native 384 but matches our dataset resolution)
  VRAM:         ~2.5 GB at batch 32 — very comfortable on 8GB

Why this variant over the others:
  - in12k pretraining is the strongest available for this architecture
  - _conv_medium is the right size for 2-7 images/class few-shot regime
  - _conv_large (e500_r256_in1k) has no 12k pretraining available
  - _hybrid variants use attention layers — slower and not needed for retrieval
  - e250_r384_in12k trains for 250 epochs at 384px — well-converged weights

STRUCTURE (same pattern as EfficientNetV2-S)
─────────────────────────────────────────────────────────────────────────────
  conv_stem  — initial stem conv
  bn1        — stem batch norm
  blocks     — nn.Sequential of 5 MobileNetV4 stages
  global_pool, conv_head, norm_head, act2, flatten, classifier  — removed (num_classes=0)

EMBEDDING HEAD
─────────────────────────────────────────────────────────────────────────────
  Linear(960, 512) → BN → ReLU → Dropout(0.3)
  → Linear(512, 512) → BN → L2 normalize

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/models/mobilenetv4.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Any

TIMM_MODEL_NAME = "mobilenetv4_conv_medium.e250_r384_in12k"
DEFAULT_EMB_DIM  = 512


class MobileNetV4Embedding(nn.Module):
    """
    MobileNetV4-Conv-Medium backbone with BN-stabilised embedding head.

    Args:
        emb_dim:       Output embedding dimension. Default 512.
        pretrained:    ImageNet-12k pretrained weights. Default True.
        drop_rate:     Dropout rate in head. Default 0.3.
        frozen_blocks: MBConv stages to freeze beyond the stem. Default 2.
    """

    def __init__(
        self,
        emb_dim:       int   = DEFAULT_EMB_DIM,
        pretrained:    bool  = True,
        drop_rate:     float = 0.3,
        frozen_blocks: int   = 2,
    ) -> None:
        super().__init__()

        self.emb_dim = emb_dim

        self.backbone = timm.create_model(
            TIMM_MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
        )

        # Probe the true output dimension with a single dummy forward.
        # With num_classes=0, MobileNetV4 keeps conv_head active (960->1280),
        # so num_features=960 is wrong. The dummy forward is cheap (no grad)
        # and runs only once at model construction time.
        self.backbone.eval()
        with torch.no_grad():
            _out = self.backbone(torch.zeros(1, 3, 224, 224))
        in_features = _out.shape[1]
        print(f'[MobileNetV4] Backbone output dim: {in_features}')

        children_names = [name for name, _ in self.backbone.named_children()]
        print(f"[MobileNetV4] Backbone children: {children_names}")

        self._freeze_early_blocks(frozen_blocks)

        self.head = nn.Sequential(
            nn.Linear(in_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate),
            nn.Linear(emb_dim, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )
        self._init_head()

    def _init_head(self) -> None:
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _freeze_early_blocks(self, n_blocks: int) -> None:
        """Freeze conv_stem, bn1, and the first n_blocks stages."""
        frozen_parts: list[str] = []

        for part_name in ("conv_stem", "bn1"):
            part = getattr(self.backbone, part_name, None)
            if part is not None:
                for p in part.parameters():
                    p.requires_grad = False
                frozen_parts.append(part_name)

        blocks = getattr(self.backbone, "blocks", None)
        if blocks is not None and n_blocks > 0:
            for i in range(min(n_blocks, len(blocks))):
                for p in blocks[i].parameters():
                    p.requires_grad = False
                frozen_parts.append(f"blocks[{i}]")

        n_frozen_t = sum(1 for p in self.backbone.parameters() if not p.requires_grad)
        n_total_t  = sum(1 for p in self.backbone.parameters())
        frozen_v   = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        total_v    = sum(p.numel() for p in self.backbone.parameters())
        print(
            f"[MobileNetV4] Frozen {n_frozen_t}/{n_total_t} tensors "
            f"= {frozen_v:,}/{total_v:,} values "
            f"({frozen_v / total_v * 100:.0f}%) — {frozen_parts}"
        )

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters and clear CUDA cache."""
        for p in self.backbone.parameters():
            p.requires_grad = True
        n_t = sum(1 for p in self.backbone.parameters())
        n_v = sum(p.numel() for p in self.backbone.parameters())
        print(f"[MobileNetV4] Unfroze all {n_t} tensors ({n_v:,} values)")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            alloc_gb  = torch.cuda.memory_allocated() / 1024**3
            reserv_gb = torch.cuda.memory_reserved()  / 1024**3
            print(f"[MobileNetV4] CUDA cache cleared — {alloc_gb:.2f}/{reserv_gb:.2f} GB")

    def get_param_groups(
        self,
        lr_backbone: float = 1e-5,
        lr_head:     float = 1e-4,
    ) -> list[dict[str, Any]]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params     = list(self.head.parameters())
        return [
            {"params": backbone_params, "lr": lr_backbone, "name": "backbone"},
            {"params": head_params,     "lr": lr_head,     "name": "head"},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: ImageNet-normalised [B, 3, H, W]. Use 224×224 for EPillID.
        Returns:
            L2-normalised embedding [B, emb_dim].
        """
        features   = self.backbone(x)
        embeddings = self.head(features)
        return F.normalize(embeddings, p=2, dim=1)

    def get_embedding_dim(self) -> int:
        return self.emb_dim

    def extra_repr(self) -> str:
        n_b = sum(p.numel() for p in self.backbone.parameters())
        n_h = sum(p.numel() for p in self.head.parameters())
        n_f = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        return (
            f"emb_dim={self.emb_dim}, "
            f"backbone={n_b:,} ({n_f:,} frozen), head={n_h:,}"
        )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = MobileNetV4Embedding(
        emb_dim=512, pretrained=False, frozen_blocks=2
    ).to(device)

    print(f"\n{model.extra_repr()}")

    batch = torch.randn(16, 3, 224, 224, device=device)
    emb   = model(batch)
    assert emb.shape == (16, 512)
    assert torch.allclose(emb.norm(dim=1), torch.ones(16, device=device), atol=1e-5)
    print(f"\nForward 224×224 batch=16: {tuple(emb.shape)}  norms~=1.0  OK")

    if device.type == "cuda":
        mem_gb = torch.cuda.memory_allocated() / 1024**3
        print(f"VRAM used: {mem_gb:.2f} GB")

    model.unfreeze_backbone()
    assert sum(p.numel() for p in model.backbone.parameters() if not p.requires_grad) == 0
    print("Unfreeze: OK\nAll smoke tests passed")