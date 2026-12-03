"""
src/ingestion_classification/models/posec3d.py

PoseC3D for 23-node MediaPipe skeletons.

Implements a SlowOnly-R50 backbone that accepts keypoint pseudo-heatmap
volumes (K, T, H, W) — one heatmap channel per landmark, stacked over time.
The heatmap generation from landmark arrays lives in
ingestion_classification.datasets.landmark_dataset.generate_heatmaps().

Inner ResNet layers (layer1–layer4) are shape-compatible with PYSKL's
SlowOnly-R50 checkpoint regardless of the number of keypoints K, so they
transfer via the checkpoint loader in ingestion_classification.training.checkpoint.

Incompatible layers (randomly initialised):
    conv1   K=23 here vs 17/25 in PYSKL checkpoints
    fc      3 classes vs 120

Input  : (N, K=23, T, H=48, W=48)  — keypoint heatmap volume
Output : (N, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ingestion_classification.graph import N_NODES, IN_CH

IN_CH_HEATMAP = N_NODES   # one heatmap channel per landmark
N_CLASSES     = 3

SKIP_PATTERNS: list[str] = [
    "conv1",
    "fc.",
]


# ── 3D ResNet building blocks ─────────────────────────────────────────────────

class Conv3dBN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size=(1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0)):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn   = nn.BatchNorm3d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class Bottleneck3D(nn.Module):
    """
    ResNet-50 bottleneck inflated to 3D (temporal + spatial convolutions).
    Follows PYSKL SlowOnly: (1,3,3) spatial conv + (3,1,1) temporal conv.
    """
    expansion = 4

    def __init__(self, in_ch: int, mid_ch: int,
                 stride: tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = Conv3dBN(in_ch,  mid_ch, kernel_size=(1, 1, 1))
        self.conv2 = Conv3dBN(mid_ch, mid_ch,
                              kernel_size=(3, 3, 3),
                              stride=(1, stride[1], stride[2]),
                              padding=(1, 1, 1))
        self.conv3 = Conv3dBN(mid_ch, out_ch, kernel_size=(1, 1, 1))
        self.relu  = nn.ReLU(inplace=True)

        self.downsample = None
        if in_ch != out_ch or stride != (1, 1, 1):
            self.downsample = Conv3dBN(
                in_ch, out_ch, kernel_size=(1, 1, 1),
                stride=(1, stride[1], stride[2]),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


def _make_layer(in_ch: int, mid_ch: int, n_blocks: int,
                spatial_stride: int = 1) -> nn.Sequential:
    out_ch = mid_ch * Bottleneck3D.expansion
    layers = [Bottleneck3D(in_ch, mid_ch,
                           stride=(1, spatial_stride, spatial_stride))]
    for _ in range(1, n_blocks):
        layers.append(Bottleneck3D(out_ch, mid_ch))
    return nn.Sequential(*layers)


# ── Full PoseC3D model ─────────────────────────────────────────────────────────

class PoseC3D(nn.Module):
    """
    SlowOnly-R50 backbone for keypoint heatmap volume input.

    The temporal dimension is NOT strided so all frames contribute to the
    final global average pooling, matching PYSKL's configuration for skeleton
    action recognition.
    """

    def __init__(self, num_classes: int = N_CLASSES,
                 in_ch: int = IN_CH_HEATMAP,
                 use_checkpointing: bool = True):
        super().__init__()
        # Gradient checkpointing recomputes layer1-4 activations during backward
        # instead of caching them — same math/gradients, much lower peak VRAM,
        # at the cost of ~20-30% slower steps. Only applies in training mode.
        self.use_checkpointing = use_checkpointing
        self.conv1   = Conv3dBN(in_ch, 64,
                                kernel_size=(1, 7, 7),
                                stride=(1, 2, 2),
                                padding=(0, 3, 3))
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3),
                                   stride=(1, 2, 2),
                                   padding=(0, 1, 1))
        # Inner layers: channel counts match PYSKL → shape-compatible
        self.layer1  = _make_layer(64,   64,  n_blocks=3)
        self.layer2  = _make_layer(256,  128, n_blocks=4, spatial_stride=2)
        self.layer3  = _make_layer(512,  256, n_blocks=6, spatial_stride=2)
        self.layer4  = _make_layer(1024, 512, n_blocks=3, spatial_stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=0.3)
        self.fc      = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, K, T, H, W)
        x = self.relu(self.conv1(x))
        x = self.maxpool(x)
        if self.use_checkpointing and self.training:
            x = checkpoint(self.layer1, x, use_reentrant=False)
            x = checkpoint(self.layer2, x, use_reentrant=False)
            x = checkpoint(self.layer3, x, use_reentrant=False)
            x = checkpoint(self.layer4, x, use_reentrant=False)
        else:
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
        x = self.avgpool(x).view(x.shape[0], -1)
        return self.fc(self.dropout(x))
