"""
src/ingestion_classification/models/stgcnpp.py

ST-GCN++ for 23-node MediaPipe skeletons.

Architecture follows PYSKL's STGCNPlusPlus so that compatible inner-block
layers can be transferred from the NTU RGB+D 120 pretrained checkpoint via
the name/shape matching loader in ingestion_classification.training.checkpoint.

Layer naming aligns with PYSKL's backbone convention (after stripping
"backbone." prefix):
    PYSKL key                          → our key
    backbone.data_bn.weight            → data_bn.weight
    backbone.gcn.3.gcn.conv.weight     → gcn.3.gcn.conv.weight
    backbone.gcn.3.tcn.conv.weight     → gcn.3.tcn.conv.weight

Incompatible layers (randomly initialised):
    data_bn            23×3 = 69  (PYSKL: 25×3×M = 150)
    gcn.0.gcn          input block (domain-specific distribution)
    gcn.*.gcn.PA       partition adjacency  (23 ≠ 25 nodes)
    fc                 3 classes  (PYSKL: 120)

Input  : (N, C=3, T, V=23)
Output : (N, num_classes)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ingestion_classification.graph import A_PARTS, N_NODES, IN_CH, N_SUBSETS

BASE_CH   = 64
N_CLASSES = 3

_BLOCK_CFG = [
    (IN_CH,       BASE_CH,     1),
    (BASE_CH,     BASE_CH,     1),
    (BASE_CH,     BASE_CH,     1),
    (BASE_CH,     BASE_CH,     1),
    (BASE_CH,     BASE_CH,     1),
    (BASE_CH,     BASE_CH * 2, 2),   # 64→128, stride 2
    (BASE_CH * 2, BASE_CH * 2, 1),
    (BASE_CH * 2, BASE_CH * 2, 1),
    (BASE_CH * 2, BASE_CH * 4, 2),   # 128→256, stride 2
    (BASE_CH * 4, BASE_CH * 4, 1),
]

# Patterns used by the checkpoint loader to mark layers for random init
SKIP_PATTERNS: list[str] = [
    "data_bn",
    "gcn.0.gcn",
    "gcn.PA",
    "fc.",
]


class UnitGCN(nn.Module):
    """
    Graph convolution with K=3 spatial subsets (PYSKL unit_gcn style).

    PA   : learnable attention on the fixed K-partition adjacency
    conv : Conv2d(in_ch, out_ch × K, 1)  →  split & aggregate per subset
    """

    def __init__(self, in_ch: int, out_ch: int, A: np.ndarray):
        super().__init__()
        K = A.shape[0]
        self.K     = K
        self.register_buffer("A", torch.FloatTensor(A))
        self.PA    = nn.Parameter(torch.zeros(K, N_NODES, N_NODES))
        self.conv  = nn.Conv2d(in_ch, out_ch * K, kernel_size=1)
        self.bn    = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape
        A    = self.A + self.PA * self.alpha              # (K, V, V)
        y    = self.conv(x)                               # (N, out_ch*K, T, V)
        out_ch = y.shape[1] // self.K
        y    = y.view(N, self.K, out_ch, T, V)
        y    = torch.einsum("nkctv,kvw->nctw", y, A)     # (N, out_ch, T, V)
        return self.relu(self.bn(y))


class UnitTCN(nn.Module):
    """Temporal convolution (PYSKL unit_tcn style)."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 9, stride: int = 1):
        super().__init__()
        pad       = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=(kernel_size, 1),
                              stride=(stride, 1), padding=(pad, 0))
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class STGCNPlusPlusBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, A: np.ndarray, stride: int = 1):
        super().__init__()
        self.gcn  = UnitGCN(in_ch, out_ch, A)
        self.tcn  = UnitTCN(out_ch, out_ch, stride=stride)
        self.relu = nn.ReLU(inplace=True)

        if in_ch == out_ch and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))


class STGCNPlusPlus(nn.Module):
    """
    10-block ST-GCN++ for ingestion detection (23-node MediaPipe skeleton).

    Parameters
    ----------
    num_classes : number of output classes (3 for 3-class, 2 for binary)
    """

    def __init__(self, num_classes: int = N_CLASSES,
                 num_nodes: int = N_NODES, in_ch: int = IN_CH):
        super().__init__()
        A = A_PARTS                              # (3, 23, 23)
        self.data_bn = nn.BatchNorm1d(in_ch * num_nodes)
        self.gcn     = nn.ModuleList([
            STGCNPlusPlusBlock(c_in, c_out, A, stride=s)
            for c_in, c_out, s in _BLOCK_CFG
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(BASE_CH * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()  # (N,C,T,V)
        for block in self.gcn:
            x = block(x)
        x = self.pool(x).view(N, -1)
        return self.fc(x)
