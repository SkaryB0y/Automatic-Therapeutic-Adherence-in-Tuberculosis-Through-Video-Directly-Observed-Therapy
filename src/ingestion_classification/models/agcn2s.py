"""
src/ingestion_classification/models/agcn2s.py

Two-Stream Adaptive Graph Convolutional Network (2s-AGCN) for 23-node
MediaPipe skeletons.

Architecture follows MMAction2's AGCN so that compatible inner-block layers
can be transferred from an NTU pretrained checkpoint.

Streams
-------
  Joint stream : raw (x, y, conf) per node
  Bone  stream : (dst − src) difference vectors per node
                 computed by ingestion_classification.datasets.landmark_dataset
                 .compute_bone_stream()

Both streams are fused by adding their final logits (score-level fusion).

Layer naming follows MMAction2's convention:
    MMAction2 key: joint_stream.l1.tcn.0.weight
    Our key:       joint_stream.l1.tcn.0.weight

Incompatible layers (randomly initialised):
    data_bn        23×3 ≠ 25×3
    l1.gcn         first block adaptive graph (node-count mismatch)
    gcn.A          adjacency buffers (23×23 ≠ 25×25)
    gcn.B          adaptive B parameter (same size mismatch)
    fc             3 classes vs 60/120

Input  : joint (N, 3, T, 23), bone (N, 3, T, 23)
Output : (N, num_classes)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ingestion_classification.graph import A_NORM, N_NODES, IN_CH

N_CLASSES = 3

_BLOCK_CFG = [
    (IN_CH,  64,  1),
    (64,     64,  1),
    (64,     64,  1),
    (64,     64,  1),
    (64,     128, 2),   # stride-2
    (128,    128, 1),
    (128,    128, 1),
    (128,    256, 2),   # stride-2
    (256,    256, 1),
    (256,    256, 1),
]

SKIP_PATTERNS: list[str] = [
    "data_bn",
    "l1.gcn",
    "gcn.A",
    "gcn.B",
    "fc.",
]


# ── Adaptive Graph Convolution ─────────────────────────────────────────────────

class AdaptiveGraphConv(nn.Module):
    """
    AGCN spatial graph convolution (Shi et al., 2019) with three adjacency
    components:
      A : fixed normalised skeleton adjacency (registered buffer)
      B : data-adaptive global parameter
      C : per-sample attention (channel → node attention map)
    """

    def __init__(self, in_ch: int, out_ch: int, A: np.ndarray):
        super().__init__()
        V = A.shape[0]
        self.register_buffer("A", torch.FloatTensor(A))
        self.B    = nn.Parameter(torch.zeros(V, V))
        self.W    = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.C    = nn.Conv2d(in_ch, V,      kernel_size=1)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape
        A_eff = self.A + self.B                       # (V, V)
        attn  = torch.sigmoid(self.C(x)).mean(dim=2)  # (N, V, V) — avg over T
        y     = self.W(x)                             # (N, out_ch, T, V)
        y     = torch.einsum("nctv,vw->nctw", y, A_eff)
        y     = torch.einsum("nctv,nvw->nctw", y, attn)
        return self.relu(self.bn(y))


# ── AGCN Block ────────────────────────────────────────────────────────────────

class AGCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, A: np.ndarray, stride: int = 1):
        super().__init__()
        self.gcn  = AdaptiveGraphConv(in_ch, out_ch, A)
        self.tcn  = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=(9, 1),
                      stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_ch),
            nn.Dropout2d(0.3),
        )
        if in_ch == out_ch and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_ch),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))


# ── Single-stream AGCN backbone ───────────────────────────────────────────────

class AGCN(nn.Module):
    """
    10-block single-stream AGCN backbone.
    Layers are named l1…l10 to match MMAction2's AGCN checkpoint convention.
    """

    def __init__(self, num_classes: int, in_ch: int = IN_CH):
        super().__init__()
        A = A_NORM
        self.data_bn = nn.BatchNorm1d(in_ch * N_NODES)

        self.l1  = AGCNBlock(IN_CH, 64,  A)
        self.l2  = AGCNBlock(64,   64,  A)
        self.l3  = AGCNBlock(64,   64,  A)
        self.l4  = AGCNBlock(64,   64,  A)
        self.l5  = AGCNBlock(64,   128, A, stride=2)
        self.l6  = AGCNBlock(128,  128, A)
        self.l7  = AGCNBlock(128,  128, A)
        self.l8  = AGCNBlock(128,  256, A, stride=2)
        self.l9  = AGCNBlock(256,  256, A)
        self.l10 = AGCNBlock(256,  256, A)

        self.fc = nn.Linear(256, num_classes)
        self._blocks = [self.l1, self.l2, self.l3, self.l4, self.l5,
                        self.l6, self.l7, self.l8, self.l9, self.l10]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()
        for block in self._blocks:
            x = block(x)
        x = x.mean(dim=[2, 3])
        return self.fc(x)


# ── Two-stream AGCN ────────────────────────────────────────────────────────────

class TwoStreamAGCN(nn.Module):
    """
    Joint stream + Bone stream fused by logit addition.
    Named joint_stream / bone_stream to match MMAction2 checkpoint keys.
    """

    def __init__(self, num_classes: int = N_CLASSES, in_ch: int = IN_CH):
        super().__init__()
        self.joint_stream = AGCN(num_classes, in_ch)
        self.bone_stream  = AGCN(num_classes, in_ch)

    def forward(self, joint: torch.Tensor, bone: torch.Tensor) -> torch.Tensor:
        return self.joint_stream(joint) + self.bone_stream(bone)
