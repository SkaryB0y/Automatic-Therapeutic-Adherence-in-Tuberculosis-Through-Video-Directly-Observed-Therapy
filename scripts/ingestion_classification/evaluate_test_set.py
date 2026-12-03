"""
docker/ingestion/app/evaluate_test_set.py

Test-set evaluation entry point for all three ingestion models.
All evaluation logic lives in src/ingestion_classification/training/evaluator.py;
this script wires up model-specific forward functions and runs the evaluation.

Usage:
  docker compose run --rm stgcnpp_train python app/evaluate_test_set.py
  docker compose run --rm stgcnpp_train python app/evaluate_test_set.py --batch_size 64
  docker compose run --rm stgcnpp_train python app/evaluate_test_set.py --skip posec3d agcn2s
  docker compose run --rm stgcnpp_train python app/evaluate_test_set.py --heatmap_size 32

Results saved to:
  /workspace/experiments/ingestion/results/{model}_test_3class.json
  /workspace/experiments/ingestion/results/{model}_test_binary.json
  /workspace/experiments/ingestion/results/test_results_summary.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from ingestion_classification.models.stgcnpp            import STGCNPlusPlus
from ingestion_classification.models.agcn2s             import TwoStreamAGCN
from ingestion_classification.models.posec3d            import PoseC3D
from ingestion_classification.datasets.landmark_dataset import (
    build_loader, compute_bone_stream, generate_heatmaps,
)
from ingestion_classification.training.evaluator import (
    find_best_pt, load_weights, evaluate, save_result, save_summary,
    remap_ntu120_logits,
)

# ── Workspace paths ────────────────────────────────────────────────────────────
DATA_ROOT       = Path("/workspace/data")
ANN_FILE        = DATA_ROOT / "annotations_cross_subject.pkl"
EXPERIMENTS_DIR = Path("/workspace/experiments/ingestion")
RESULTS_DIR     = EXPERIMENTS_DIR / "results"

_HEATMAP_SIZE: int = 48   # overridden by --heatmap_size at startup

# ── Model-specific forward functions ──────────────────────────────────────────

def _stgcnpp_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x)

def _agcn2s_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x, compute_bone_stream(x))

def _posec3d_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(generate_heatmaps(x, H=_HEATMAP_SIZE, W=_HEATMAP_SIZE))


# ── NTU120 baseline registry ──────────────────────────────────────────────────
# Each entry loads the NTU120 checkpoint for that architecture and remaps its
# 120-class outputs into the 3-class / binary label spaces.  Provides a
# zero-shot baseline: trained on balanced data that includes eating+drinking,
# but never fine-tuned on the imbalanced ingestion task.
NTU120_BASELINES: dict[str, dict] = {
    "stgcnpp": {
        "display":        "ST-GCN++ (NTU120 baseline)",
        "cls":            lambda: STGCNPlusPlus(num_classes=120),
        "forward_3class": lambda m, x: remap_ntu120_logits(m(x), "3class"),
        "forward_binary": lambda m, x: remap_ntu120_logits(m(x), "binary"),
    },
    "agcn2s": {
        "display":        "2s-AGCN (NTU120 baseline)",
        "cls":            lambda: TwoStreamAGCN(num_classes=120),
        "forward_3class": lambda m, x: remap_ntu120_logits(
                              m(x, compute_bone_stream(x)), "3class"),
        "forward_binary": lambda m, x: remap_ntu120_logits(
                              m(x, compute_bone_stream(x)), "binary"),
    },
    "posec3d": {
        "display":        "PoseC3D (NTU120 baseline)",
        "cls":            lambda: PoseC3D(num_classes=120),
        "forward_3class": lambda m, x: remap_ntu120_logits(
                              m(generate_heatmaps(x, H=_HEATMAP_SIZE, W=_HEATMAP_SIZE)),
                              "3class"),
        "forward_binary": lambda m, x: remap_ntu120_logits(
                              m(generate_heatmaps(x, H=_HEATMAP_SIZE, W=_HEATMAP_SIZE)),
                              "binary"),
    },
}

# ── Model registry ─────────────────────────────────────────────────────────────
REGISTRY: dict[str, dict] = {
    "stgcnpp": {
        "display":    "ST-GCN++",
        "cls_3class": lambda: STGCNPlusPlus(num_classes=3),
        "cls_binary": lambda: STGCNPlusPlus(num_classes=2),
        "forward":    _stgcnpp_fwd,
    },
    "agcn2s": {
        "display":    "2s-AGCN",
        "cls_3class": lambda: TwoStreamAGCN(num_classes=3),
        "cls_binary": lambda: TwoStreamAGCN(num_classes=2),
        "forward":    _agcn2s_fwd,
    },
    "posec3d": {
        "display":    "PoseC3D",
        "cls_3class": lambda: PoseC3D(num_classes=3),
        "cls_binary": lambda: PoseC3D(num_classes=2),
        "forward":    _posec3d_fwd,
    },
}

# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Ingestion test-set evaluation")
    p.add_argument("--batch_size",   type=int,  default=32)
    p.add_argument("--num_workers",  type=int,  default=4)
    p.add_argument("--heatmap_size", type=int,  default=48,
                   help="Must match the value used during PoseC3D training (default 48)")
    p.add_argument("--skip",             nargs="*", default=[],
                   help="Model keys to skip: stgcnpp agcn2s posec3d")
    p.add_argument("--ntu120_baseline",  action="store_true",
                   help="Also evaluate NTU120 checkpoints remapped to 3-class/binary "
                        "as a zero-shot baseline comparison")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if not ANN_FILE.exists():
        raise FileNotFoundError(f"Annotation file not found: {ANN_FILE}")

    global _HEATMAP_SIZE
    _HEATMAP_SIZE = args.heatmap_size

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\nDevice  : {device}")
    print(f"AMP     : {use_amp}")
    print(f"Results : {RESULTS_DIR}")
    print(f"Date    : {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    kw = dict(data_root=DATA_ROOT, ann_file=ANN_FILE,
              batch_size=args.batch_size, num_workers=args.num_workers)
    test_3class, _ = build_loader(**kw, split="test", label_mode="3class")
    test_binary, _ = build_loader(**kw, split="test", label_mode="binary")

    summary_rows: list[dict] = []

    for key, cfg in REGISTRY.items():
        if key in args.skip:
            print(f"  Skipping {cfg['display']}")
            continue

        print(f"\n{'='*60}")
        print(f"  {cfg['display']}")
        print(f"{'='*60}")

        for label_mode, n_classes, loader, cls_key in [
            ("3class", 3, test_3class, "cls_3class"),
            ("binary", 2, test_binary, "cls_binary"),
        ]:
            wt_path = find_best_pt(EXPERIMENTS_DIR, key, label_mode)
            if wt_path is None:
                print(f"  [{label_mode}] no best.pt found under "
                      f"{EXPERIMENTS_DIR / key} — skipping")
                continue

            model = cfg[cls_key]().to(device)
            load_weights(model, wt_path, device)
            print(f"  [{label_mode}] loaded {wt_path.relative_to(EXPERIMENTS_DIR)}")

            result = evaluate(
                model, loader, cfg["forward"], device,
                n_classes, label_mode, use_amp,
            )
            result["model"]     = cfg["display"]
            result["model_key"] = key

            out_path = save_result(result, RESULTS_DIR, key, label_mode)
            print(f"  [{label_mode}] overall acc={result['overall_acc']:.4f}  "
                  f"F1={result['f1_macro']:.4f}  "
                  f"({result['ms_per_sample']:.1f}ms/sample)  → {out_path.name}")

            row: dict = {
                "model":         cfg["display"],
                "label_mode":    label_mode,
                "n_test":        result["n_test"],
                "overall_acc":   result["overall_acc"],
                "f1_macro":      result["f1_macro"],
                "ms_per_sample": result["ms_per_sample"],
            }
            for pc in result["per_class"]:
                row[f"acc_{pc['class']}"] = pc["accuracy"]
                row[f"f1_{pc['class']}"]  = pc["f1"]
            summary_rows.append(row)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── NTU120 baseline (opt-in) ──────────────────────────────────────────────
    if args.ntu120_baseline:
        print(f"\n{'='*60}")
        print(f"  NTU120 ZERO-SHOT BASELINES")
        print(f"{'='*60}")

        for key, cfg in NTU120_BASELINES.items():
            if key in args.skip:
                print(f"  Skipping {cfg['display']}")
                continue

            wt_path = find_best_pt(EXPERIMENTS_DIR, key, "ntu120")
            if wt_path is None:
                print(f"  {cfg['display']}: no NTU120 best.pt found — skipping")
                continue

            print(f"\n  {cfg['display']}")
            model = cfg["cls"]().to(device)
            load_weights(model, wt_path, device)

            for label_mode, n_classes, loader in [
                ("3class", 3, test_3class),
                ("binary", 2, test_binary),
            ]:
                forward_fn = cfg[f"forward_{label_mode}"]
                result = evaluate(
                    model, loader, forward_fn, device,
                    n_classes, label_mode, use_amp,
                )
                result["model"]     = cfg["display"]
                result["model_key"] = f"{key}_ntu120"

                out_path = save_result(result, RESULTS_DIR, f"{key}_ntu120", label_mode)
                print(f"  [{label_mode}] overall acc={result['overall_acc']:.4f}  "
                      f"F1={result['f1_macro']:.4f}  "
                      f"({result['ms_per_sample']:.1f}ms/sample)  → {out_path.name}")

                row: dict = {
                    "model":         cfg["display"],
                    "label_mode":    label_mode,
                    "n_test":        result["n_test"],
                    "overall_acc":   result["overall_acc"],
                    "f1_macro":      result["f1_macro"],
                    "ms_per_sample": result["ms_per_sample"],
                }
                for pc in result["per_class"]:
                    row[f"acc_{pc['class']}"] = pc["accuracy"]
                    row[f"f1_{pc['class']}"]  = pc["f1"]
                summary_rows.append(row)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if summary_rows:
        csv_path = save_summary(summary_rows, RESULTS_DIR)
        print(f"\nSummary saved to {csv_path}")

        print(f"\n{'='*80}")
        print(f"  INGESTION TEST-SET EVALUATION SUMMARY")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*80}")
        header = "  ".join(f"{k:<18}" for k in summary_rows[0].keys())
        print(header)
        print("-" * len(header))
        for row in summary_rows:
            print("  ".join(f"{str(v):<18}" for v in row.values()))
    else:
        print("\nNo results to save.")


if __name__ == "__main__":
    main()
