"""
src/medication_classification/models/swin.py

MODEL CHOICE
─────────────────────────────────────────────────────────────────────────────
swin_small_patch4_window7_224.ms_in22k

  Params:       48.8M  (vs 20M EfficientNetV2-S, 8.4M MobileNetV4)
  Pretraining:  ImageNet-22k (strongest available — 14M images, 22k classes)
  num_features: 768    (direct output, no hidden projection)
  Input:        224×224 native — matches dataset exactly
  VRAM:         ~5.5 GB at batch 32 after unfreeze — needs grad checkpoint

Why this variant:
  - swin_tiny is undertrained for fine-grained retrieval (28M params)
  - swin_base/large exceed 8GB after unfreeze without grad checkpoint
  - swin_small + in22k is the best quality/VRAM tradeoff on RTX 3070 Ti
  - SwinV2 variants require 192px input, need resolution change at fine-tune

STRUCTURE — different from CNN models
─────────────────────────────────────────────────────────────────────────────
  patch_embed   — splits image into 4×4 patches, projects to embed_dim=96
  layers        — nn.ModuleList of 4 Swin Transformer stages
                  layers[0]: 2 blocks, embed_dim=96,  window_size=7
                  layers[1]: 2 blocks, embed_dim=192, window_size=7
                  layers[2]: 18 blocks, embed_dim=384, window_size=7
                  layers[3]: 2 blocks, embed_dim=768, window_size=7
  norm          — final LayerNorm
  head          — removed (num_classes=0)

FREEZE STRATEGY
─────────────────────────────────────────────────────────────────────────────
  frozen_blocks=2 freezes patch_embed + layers[0] + layers[1]
  This covers ~30% of parameters by value.

  Note: Swin uses LayerNorm not BatchNorm, so the _freeze_backbone_bn()
  call in Trainer is a no-op for this model (it checks isinstance BatchNorm).
  Swin's LayerNorm does not have the same running-stat instability issue
  as BatchNorm — it normalises per sample, not per batch, so no BN freeze
  is needed.

FILE PATH
─────────────────────────────────────────────────────────────────────────────
  src/medication_classification/models/swin.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Any

TIMM_MODEL_NAME = "swin_small_patch4_window7_224.ms_in22k"
DEFAULT_EMB_DIM  = 512


class SwinEmbedding(nn.Module):
    """
    Swin Transformer Small backbone with BN-stabilised embedding head.

    Args:
        emb_dim:       Output embedding dimension. Default 512.
        pretrained:    ImageNet-22k pretrained weights. Default True.
        drop_rate:     Dropout rate in head. Default 0.3.
        frozen_blocks: Swin stages to freeze beyond patch_embed. Default 2.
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

        # num_features=768 is the direct output — confirmed by dummy forward
        in_features = self.backbone.num_features  # 768

        children_names = [name for name, _ in self.backbone.named_children()]
        print(f"[Swin-S] Backbone children: {children_names}")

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
        """
        Freeze patch_embed and the first n_blocks Swin stages.

        Swin structure:
          patch_embed  — always frozen (equivalent to conv_stem)
          layers[0]    — stage 1, embed_dim=96,  2 transformer blocks
          layers[1]    — stage 2, embed_dim=192, 2 transformer blocks
          layers[2]    — stage 3, embed_dim=384, 18 transformer blocks  ← most params
          layers[3]    — stage 4, embed_dim=768, 2 transformer blocks

        With frozen_blocks=2: patch_embed + layers[0] + layers[1] (~15% params)
        With frozen_blocks=3: + layers[2] (~80% params — very conservative)
        Default 2 is recommended: freezes early feature extraction while
        allowing the deep stages (where most params live) to adapt.
        """
        frozen_parts: list[str] = []

        # Always freeze patch_embed (the patch projection layer)
        patch_embed = getattr(self.backbone, "patch_embed", None)
        if patch_embed is not None:
            for p in patch_embed.parameters():
                p.requires_grad = False
            frozen_parts.append("patch_embed")

        # Freeze first n_blocks entries of backbone.layers (nn.ModuleList)
        layers = getattr(self.backbone, "layers", None)
        if layers is not None and n_blocks > 0:
            for i in range(min(n_blocks, len(layers))):
                for p in layers[i].parameters():
                    p.requires_grad = False
                frozen_parts.append(f"layers[{i}]")

        n_frozen_t = sum(1 for p in self.backbone.parameters() if not p.requires_grad)
        n_total_t  = sum(1 for p in self.backbone.parameters())
        frozen_v   = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        total_v    = sum(p.numel() for p in self.backbone.parameters())
        print(
            f"[Swin-S] Frozen {n_frozen_t}/{n_total_t} tensors "
            f"= {frozen_v:,}/{total_v:,} values "
            f"({frozen_v / total_v * 100:.0f}%) — {frozen_parts}"
        )

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters and clear CUDA cache."""
        for p in self.backbone.parameters():
            p.requires_grad = True
        n_t = sum(1 for p in self.backbone.parameters())
        n_v = sum(p.numel() for p in self.backbone.parameters())
        print(f"[Swin-S] Unfroze all {n_t} tensors ({n_v:,} values)")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            alloc_gb  = torch.cuda.memory_allocated() / 1024**3
            reserv_gb = torch.cuda.memory_reserved()  / 1024**3
            print(f"[Swin-S] CUDA cache cleared — {alloc_gb:.2f}/{reserv_gb:.2f} GB")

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
            x: ImageNet-normalised [B, 3, 224, 224].
               Swin requires exactly 224×224 — window attention is size-dependent.
        Returns:
            L2-normalised embedding [B, emb_dim].
        """
        features   = self.backbone(x)       # [B, 768]
        embeddings = self.head(features)    # [B, 512]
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

    model = SwinEmbedding(
        emb_dim=512, pretrained=False, frozen_blocks=2
    ).to(device)

    print(f"\n{model.extra_repr()}")

    batch = torch.randn(4, 3, 224, 224, device=device)
    emb   = model(batch)
    assert emb.shape == (4, 512)
    assert torch.allclose(emb.norm(dim=1), torch.ones(4, device=device), atol=1e-5)
    print(f"\nForward 224×224 batch=4: {tuple(emb.shape)}  norms~=1.0  OK")

    if device.type == "cuda":
        mem_gb = torch.cuda.memory_allocated() / 1024**3
        print(f"VRAM used: {mem_gb:.2f} GB")

    model.unfreeze_backbone()
    assert sum(p.numel() for p in model.backbone.parameters() if not p.requires_grad) == 0
    print("Unfreeze: OK\nAll smoke tests passed")