"""
src/ingestion_classification/inference/model_loader.py

Model-construction + checkpoint-loading registry for the ingestion serving
stack (docker/ingestion/app/classify_main.py). Adapted from
scripts/ingestion_classification/run_multimodel_experiments.py's REGISTRY —
that file's forward functions are the proven-correct reference for how each
architecture's two-stream/heatmap preprocessing works; this module gives
them a proper src/ home so the FastAPI app can import them instead of
duplicating the dispatch logic.

Usage:
    from ingestion_classification.inference.model_loader import load_ingestion_model

    model, forward_fn = load_ingestion_model("agcn2s", weights_path, num_classes=2, device=device)
    logits = forward_fn(model, x)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from ingestion_classification.models.stgcnpp import STGCNPlusPlus
from ingestion_classification.models.agcn2s import TwoStreamAGCN
from ingestion_classification.models.posec3d import PoseC3D
from ingestion_classification.datasets.landmark_dataset import (
    compute_bone_stream, generate_heatmaps, HEATMAP_SIZE,
)
from ingestion_classification.training.evaluator import load_weights

ForwardFn = Callable[[nn.Module, torch.Tensor], torch.Tensor]


def _stgcnpp_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x)


def _agcn2s_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x, compute_bone_stream(x))


def _posec3d_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(generate_heatmaps(x, H=HEATMAP_SIZE, W=HEATMAP_SIZE))


MODEL_REGISTRY: dict[str, dict] = {
    "stgcnpp": {
        "display": "ST-GCN++",
        "cls":     STGCNPlusPlus,
        "forward": _stgcnpp_fwd,
    },
    "agcn2s": {
        "display": "2s-AGCN",
        "cls":     TwoStreamAGCN,
        "forward": _agcn2s_fwd,
    },
    "posec3d": {
        "display": "PoseC3D",
        "cls":     PoseC3D,
        "forward": _posec3d_fwd,
    },
}


def load_ingestion_model(
    model_name:   str,
    weights_path: Path,
    num_classes:  int,
    device:       torch.device,
) -> tuple[nn.Module, ForwardFn]:
    """
    Construct the named architecture, load its checkpoint, and return it
    alongside the forward function that handles its input preprocessing
    (two-stream bone computation for 2s-AGCN, heatmap generation for
    PoseC3D — ST-GCN++ takes the raw joint tensor directly).

    Args:
        model_name:   "stgcnpp" | "agcn2s" | "posec3d"
        weights_path: checkpoint path (best.pt or {model}_mediapipe_*.pth)
        num_classes:  2 for binary (background/intake), 3 for eating/drinking split
        device:       torch device

    Returns:
        (model, forward_fn) — model in eval mode.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Supported: {list(MODEL_REGISTRY)}"
        )
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    entry = MODEL_REGISTRY[model_name]
    model = entry["cls"](num_classes=num_classes).to(device)
    load_weights(model, weights_path, device)
    model.eval()

    return model, entry["forward"]
