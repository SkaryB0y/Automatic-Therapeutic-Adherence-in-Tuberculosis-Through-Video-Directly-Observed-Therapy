"""
scripts/ingestion_classification/evaluate_vdot_test.py

Before/after test-set evaluation on the VDOT held-out test split, for all
three ingestion models. Reuses evaluator.py's internals (load_weights,
evaluate, save_result) exactly like evaluate_test_set.py does for the NTU
task, but evaluates two *specific* checkpoints per model — the original
production weights and the VDOT fine-tuned weights — rather than searching
experiments/ingestion/{model}/ for a run's best.pt, since here we want an
explicit, reproducible before/after comparison on data neither checkpoint's
own training loop selected a "best" epoch against.

Usage:
  python scripts/ingestion_classification/evaluate_vdot_test.py \\
      --data_root data/vdot_mediapipe_landmarks \\
      --ann_file  data/vdot_mediapipe_landmarks/annotations_vdot_binary.pkl

Results saved to:
  experiments/ingestion/results/{model}_test_vdot_before.json
  experiments/ingestion/results/{model}_test_vdot_after.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from ingestion_classification.models.stgcnpp            import STGCNPlusPlus
from ingestion_classification.models.agcn2s             import TwoStreamAGCN
from ingestion_classification.models.posec3d             import PoseC3D
from ingestion_classification.datasets.landmark_dataset import (
    build_loader, compute_bone_stream, generate_heatmaps,
)
from ingestion_classification.training.evaluator import (
    load_weights, evaluate, save_result,
)

RESULTS_DIR = Path("experiments/ingestion/results")

_HEATMAP_SIZE: int = 48   # overridden by --heatmap_size at startup


def _stgcnpp_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x)

def _agcn2s_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x, compute_bone_stream(x))

def _posec3d_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(generate_heatmaps(x, H=_HEATMAP_SIZE, W=_HEATMAP_SIZE))


REGISTRY: dict[str, dict] = {
    "stgcnpp": {
        "display":  "ST-GCN++",
        "cls":      lambda: STGCNPlusPlus(num_classes=2),
        "forward":  _stgcnpp_fwd,
        "before":   "weights/stgcnpp_mediapipe_intake_binary.pth",
        "after":    "weights/stgcnpp_mediapipe_intake_binary_vdot.pth",
    },
    "agcn2s": {
        "display":  "2s-AGCN",
        "cls":      lambda: TwoStreamAGCN(num_classes=2),
        "forward":  _agcn2s_fwd,
        "before":   "weights/agcn2s_mediapipe_intake_binary.pth",
        "after":    "weights/agcn2s_mediapipe_intake_binary_vdot.pth",
    },
    "posec3d": {
        "display":  "PoseC3D",
        "cls":      lambda: PoseC3D(num_classes=2),
        "forward":  _posec3d_fwd,
        "before":   "weights/posec3d_mediapipe_intake_binary.pth",
        "after":    "weights/posec3d_mediapipe_intake_binary_vdot.pth",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("VDOT test-split before/after evaluation")
    p.add_argument("--data_root", type=str, default="data/vdot_mediapipe_landmarks")
    p.add_argument("--ann_file",  type=str,
                   default="data/vdot_mediapipe_landmarks/annotations_vdot_binary.pkl")
    p.add_argument("--batch_size",   type=int, default=8)
    p.add_argument("--num_workers",  type=int, default=2)
    p.add_argument("--heatmap_size", type=int, default=48,
                   help="Must match the value used during PoseC3D VDOT fine-tuning")
    p.add_argument("--skip", nargs="*", default=[],
                   help="Model keys to skip: stgcnpp agcn2s posec3d")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    ann_file = Path(args.ann_file)
    if not ann_file.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")

    global _HEATMAP_SIZE
    _HEATMAP_SIZE = args.heatmap_size

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\nDevice  : {device}")
    print(f"Data    : {args.data_root}")
    print(f"Ann file: {ann_file}\n")

    test_loader, _ = build_loader(
        data_root=args.data_root, ann_file=ann_file, split="test",
        label_mode="binary_direct", batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    summary_rows: list[dict] = []

    for key, cfg in REGISTRY.items():
        if key in args.skip:
            print(f"  Skipping {cfg['display']}")
            continue

        print(f"\n{'='*60}")
        print(f"  {cfg['display']}")
        print(f"{'='*60}")

        for tag, wt_key in [("vdot_before", "before"), ("vdot_after", "after")]:
            wt_path = Path(cfg[wt_key])
            if not wt_path.exists():
                print(f"  [{tag}] checkpoint not found: {wt_path} — skipping")
                continue

            model = cfg["cls"]().to(device)
            load_weights(model, wt_path, device)
            print(f"  [{tag}] loaded {wt_path}")

            result = evaluate(
                model, test_loader, cfg["forward"], device,
                n_classes=2, label_mode="binary_direct", use_amp=use_amp,
            )
            result["model"]      = cfg["display"]
            result["model_key"]  = key
            result["label_mode"] = tag
            result["checkpoint"] = str(wt_path)

            out_path = save_result(result, RESULTS_DIR, key, tag)
            print(f"  [{tag}] overall acc={result['overall_acc']:.4f}  "
                  f"F1={result['f1_macro']:.4f}  n_test={result['n_test']}  "
                  f"({result['ms_per_sample']:.1f}ms/sample)  → {out_path.name}")

            row: dict = {
                "model":         cfg["display"],
                "stage":         tag,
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
        # Distinct filename from evaluate_test_set.py's test_results_summary.csv
        # (same RESULTS_DIR) — must not overwrite the existing NTU baseline record.
        import csv
        seen: set[str] = set()
        fieldnames: list[str] = []
        for row in summary_rows:
            for k in row:
                if k not in seen:
                    fieldnames.append(k)
                    seen.add(k)
        csv_path = RESULTS_DIR / "vdot_test_results_summary.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSummary saved to {csv_path}")
    else:
        print("\nNo results to save.")


if __name__ == "__main__":
    main()
