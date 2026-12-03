"""
scripts/ingestion_classification/sweep_ensemble_weights_binary.py

Sweeps the full 3-model weight simplex (ST-GCN++ · 2s-AGCN · PoseC3D) for the
weighted-softmax ensemble strategy on the BINARY (background/intake) task —
the task actually served in production (stgcnpp_service/agcn2s_service/
posec3d_service), unlike sweep_ensemble_weights.py's 3-class sweep.

Loads the exact checkpoints those services deploy
(/workspace/weights/{model}_mediapipe_intake_binary.pth) via
ingestion_classification.inference.model_loader.load_ingestion_model() — the
same loader classify_main.py uses — rather than run_multimodel_experiments.py's
find_best_pt() directory search, so this sweep is guaranteed to evaluate the
literal models running live, not a possibly-different experiment artifact.

Runs each model's inference pass exactly once (24,840 test clips) and
evaluates every simplex grid point from the cached probabilities — no
retraining, no re-inference per grid point. Reuses collect_probs()/
collect_gt()/strategy_ensemble() from run_multimodel_experiments.py (all
architecture/class-count agnostic) and simplex_grid()/pareto_frontier() from
analysis_utils.py (also generic) — only the 3-class-specific build_result()/
run_ensemble_from_probs() needed binary equivalents, added here.

Results saved to:
  /workspace/experiments/ingestion/multimodel/ensemble_sweep_binary/results.json

Usage:
  docker compose run --rm stgcnpp_train python scripts/sweep_ensemble_weights_binary.py
  docker compose run --rm stgcnpp_train python scripts/sweep_ensemble_weights_binary.py --step 0.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

# stgcnpp_train mounts ./scripts/ingestion_classification at /workspace/scripts,
# so this import finds run_multimodel_experiments.py the same way
# sweep_ensemble_weights.py already does.
from run_multimodel_experiments import collect_gt, collect_probs, strategy_ensemble
import run_multimodel_experiments as rme

from ingestion_classification.inference.model_loader import load_ingestion_model
from ingestion_classification.datasets.landmark_dataset import build_loader
from ingestion_classification.training.evaluator import compute_f1
from ingestion_classification.analysis_utils import (
    MODEL_KEYS, DISPLAY, pc, norm_weights, simplex_grid, pareto_frontier, is_corner,
)

DATA_ROOT       = Path("/workspace/data")
ANN_FILE        = DATA_ROOT / "annotations_cross_subject.pkl"
WEIGHTS_DIR     = Path("/workspace/weights")
EXPERIMENTS_DIR = Path("/workspace/experiments/ingestion")
SWEEP_DIR       = EXPERIMENTS_DIR / "multimodel" / "ensemble_sweep_binary"

CLASS_NAMES = ["background", "intake"]


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Ensemble weight sweep for ingestion binary models")
    p.add_argument("--batch_size",   type=int, default=32)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--heatmap_size", type=int, default=48,
                   help="PoseC3D heatmap H=W — must match training (default 48)")
    p.add_argument("--step",         type=float, default=0.05,
                   help="Simplex grid resolution (default 0.05, 231 grid points). "
                        "Ignored if --custom_grid is set.")
    p.add_argument("--custom_grid",  type=str, default="",
                   help="Path to a JSON file containing a list of weight dicts "
                        '[{"stgcnpp": w1, "agcn2s": w2, "posec3d": w3}, ...]')
    return p.parse_args()


# ── Binary-task result builder (2-class analogue of run_multimodel_experiments.build_result) ──

def build_result_binary(
    config_name:   str,
    preds:         np.ndarray,
    gt_binary:     np.ndarray,
    ms_per_sample: float,
    extra:         dict | None = None,
) -> dict:
    cm = np.zeros((2, 2), dtype=np.int64)
    for t, p in zip(gt_binary, preds):
        cm[int(t), int(p)] += 1

    n_test  = int(cm.sum())
    overall = float(cm.diagonal().sum()) / max(n_test, 1)
    support = cm.sum(axis=1)
    acc     = cm.diagonal() / np.maximum(support, 1).astype(np.float64)
    f1_per, f1_macro = compute_f1(cm)

    result: dict = {
        "config_name": config_name,
        "label_mode":  "binary",
        "n_test":      n_test,
        "overall_acc": round(float(overall), 6),
        "per_class": [
            {
                "class":    CLASS_NAMES[i],
                "accuracy": round(float(acc[i]), 6),
                "f1":       round(float(f1_per[i]), 6),
                "support":  int(support[i]),
                "correct":  int(cm[i, i]),
            }
            for i in range(2)
        ],
        "confusion_matrix": cm.tolist(),
        "f1_macro":         round(float(f1_macro), 6),
        "ms_per_sample":    round(float(ms_per_sample), 3),
    }
    if extra:
        result.update(extra)
    return result


def run_binary_ensemble_from_probs(
    all_probs: dict[str, np.ndarray],
    all_ms:    dict[str, float],
    gt_binary: np.ndarray,
    weights:   dict[str, float],
) -> dict:
    ens_keys = ["stgcnpp_binary", "agcn2s_binary", "posec3d_binary"]
    preds = strategy_ensemble(
        [all_probs[k] for k in ens_keys],
        [weights["stgcnpp"], weights["agcn2s"], weights["posec3d"]],
    )
    ms      = sum(all_ms[k] for k in ens_keys)
    total_w = sum(weights.values())
    norm_w  = {k: round(v / total_w, 6) for k, v in weights.items()}
    return build_result_binary("ensemble", preds, gt_binary, ms, extra={
        "strategy": "ensemble",
        "models":   ["ST-GCN++ (binary)", "2s-AGCN (binary)", "PoseC3D (binary)"],
        "weights":  norm_w,
    })


# ── Load each deployed binary checkpoint, run inference once ──────────────────

def load_binary_probs(
    test_loader,
    device:  torch.device,
    use_amp: bool,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    probs: dict[str, np.ndarray] = {}
    ms:    dict[str, float]      = {}
    for key in MODEL_KEYS:
        tag = f"{key}_binary"
        weights_path = WEIGHTS_DIR / f"{key}_mediapipe_intake_binary.pth"
        model, forward_fn = load_ingestion_model(key, weights_path, num_classes=2, device=device)
        print(f"  [{tag}] loaded {weights_path.name}  → inferring...", end="", flush=True)
        p, m = collect_probs(model, forward_fn, test_loader, device, use_amp)
        probs[tag] = p
        ms[tag]    = m
        print(f"  {m:.2f} ms/sample")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return probs, ms


# ── Pareto criterion ────────────────────────────────────────────────────────────

def _recall_metrics(entry: dict) -> tuple[float, float]:
    """(background accuracy, intake accuracy/recall) — higher is better for both."""
    m = entry["metrics"]
    return (pc(m, "background")["accuracy"], pc(m, "intake")["accuracy"])


# ── Console table ──────────────────────────────────────────────────────────────

def print_sweep_table(entries: list[dict], pareto_ids: set[int]) -> None:
    col_w = [30, 8, 10, 8, 8, 8]
    fmt = ("  {:<" + str(col_w[0]) + "}  {:>" + str(col_w[1]) + "}"
           "  {:>" + str(col_w[2]) + "}  {:>" + str(col_w[3]) + "}"
           "  {:>" + str(col_w[4]) + "}  {:>" + str(col_w[5]) + "}")
    total_w = sum(col_w) + 2 * len(col_w) + 2
    sep = "  " + "-" * (total_w - 2)

    print(f"\n{'=' * total_w}")
    print("  ENSEMBLE WEIGHT SIMPLEX SWEEP — TEST SET  (binary: background / intake)")
    print("  Pareto frontier over (background accuracy, intake accuracy) —")
    print("  no single weighting privileged as the baseline to beat.")
    print(f"{'=' * total_w}")
    print(fmt.format(
        "Weights (stgcnpp / agcn2s / posec3d)",
        "Ovl Acc", "Intake Acc", "BG Acc", "MacroF1", "PARETO",
    ))
    print(sep)

    sorted_entries = sorted(
        enumerate(entries),
        key=lambda ie: pc(ie[1]["metrics"], "background")["accuracy"],
        reverse=True,
    )
    for idx, entry in sorted_entries:
        w = norm_weights(entry["weights"])
        m = entry["metrics"]
        corner = is_corner(entry["weights"])
        label = (f"{DISPLAY[corner]} (standalone)" if corner else
                 f"{w['stgcnpp']:.3f} / {w['agcn2s']:.3f} / {w['posec3d']:.3f}")
        flag = "  *   " if idx in pareto_ids else "      "
        print(fmt.format(
            label,
            f"{m['overall_acc']*100:.2f}%",
            f"{pc(m,'intake')['accuracy']*100:.1f}%",
            f"{pc(m,'background')['accuracy']*100:.2f}%",
            f"{m['f1_macro']*100:.2f}%",
            flag,
        ))
    print()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if not ANN_FILE.exists():
        raise FileNotFoundError(f"Annotation file not found: {ANN_FILE}")

    rme._HEATMAP_SIZE = args.heatmap_size

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\nDevice      : {device}")
    print(f"AMP         : {use_amp}")
    print(f"Heatmap size: {args.heatmap_size}")

    if args.custom_grid:
        grid_path = Path(args.custom_grid)
        if not grid_path.exists():
            raise FileNotFoundError(f"Custom grid file not found: {grid_path}")
        with open(grid_path) as fh:
            weight_grid: list[dict[str, float]] = json.load(fh)
        print(f"\nCustom grid: {len(weight_grid)} configurations from {grid_path}")
    else:
        weight_grid = simplex_grid(step=args.step, keys=MODEL_KEYS)
        print(f"\nSimplex grid (step={args.step}): {len(weight_grid)} configurations")

    kw = dict(data_root=DATA_ROOT, ann_file=ANN_FILE,
              batch_size=args.batch_size, num_workers=args.num_workers)
    test_loader, _ = build_loader(**kw, split="test", label_mode="binary")

    print("\nCollecting binary ground-truth labels...")
    gt_binary = collect_gt(test_loader)
    print(f"  {len(gt_binary):,} test clips")

    print("\n=== Binary model inference (one pass — probabilities reused for all weight combinations) ===")
    all_probs, all_ms = load_binary_probs(test_loader, device, use_amp)

    required = ["stgcnpp_binary", "agcn2s_binary", "posec3d_binary"]
    missing  = [k for k in required if k not in all_probs]
    if missing:
        raise RuntimeError(f"Missing probability arrays: {missing}")

    print(f"\n=== Evaluating {len(weight_grid)} weight combinations ===")
    entries: list[dict] = []
    for weights in weight_grid:
        metrics = run_binary_ensemble_from_probs(all_probs, all_ms, gt_binary, weights)
        entries.append({"weights": weights, "metrics": metrics})

    pareto = pareto_frontier(entries, _recall_metrics, higher_is_better=True)
    pareto_ids = {id(e) for e in pareto}
    pareto_idx = {i for i, e in enumerate(entries) if id(e) in pareto_ids}

    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SWEEP_DIR / "results.json"
    with open(out_path, "w") as fh:
        json.dump(entries, fh, indent=2)
    rel = out_path.relative_to(EXPERIMENTS_DIR.parent.parent)
    print(f"\nSaved {len(entries)} sweep entries → {rel}")

    print_sweep_table(entries, pareto_idx)

    print(f"=== Pareto-optimal frontier: {len(pareto)} of {len(entries)} configurations ===")
    best_f1_entry = max(entries, key=lambda e: e["metrics"]["f1_macro"])
    for entry in sorted(pareto, key=lambda e: e["metrics"]["f1_macro"], reverse=True):
        w = norm_weights(entry["weights"])
        m = entry["metrics"]
        marker = "  <- best macro F1" if entry is best_f1_entry else ""
        print(f"  stgcnpp={w['stgcnpp']:.3f}  agcn2s={w['agcn2s']:.3f}  "
              f"posec3d={w['posec3d']:.3f}  |  "
              f"bg={pc(m,'background')['accuracy']*100:.2f}%  "
              f"intake={pc(m,'intake')['accuracy']*100:.1f}%  "
              f"macroF1={m['f1_macro']*100:.2f}%{marker}")
    print()


if __name__ == "__main__":
    main()
