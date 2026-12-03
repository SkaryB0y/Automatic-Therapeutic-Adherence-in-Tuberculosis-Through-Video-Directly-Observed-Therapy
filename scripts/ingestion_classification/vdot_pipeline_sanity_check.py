"""
scripts/ingestion_classification/vdot_pipeline_sanity_check.py

End-to-end sanity check: does the offline test-set metric improvement
(evaluate_vdot_test.py, a single centred 144-frame crop per clip) actually
carry over to the *real* production inference path — sliding-window
classification over the full clip (src/ingestion_classification/inference/
classifier.py::sliding_window_classify(), the exact function
docker/ingestion/app/classify_main.py calls for every live /classify
request)?

Runs directly against the already-extracted VDOT landmark .npy files (no
video/HTTP round-trip needed — sliding_window_classify() takes a landmark
array, identical to what the live service receives after its own /extract
call), for both the original and VDOT-fine-tuned checkpoint of each model,
on the VDOT test-split clips only. Also reports the actual production
default (a single model, agcn2s — see run_pipeline.py's module docstring)
as the headline comparison, since that's what deployment currently uses.

Usage:
  python scripts/ingestion_classification/vdot_pipeline_sanity_check.py \\
      --data_root data/vdot_mediapipe_landmarks \\
      --ann_file  data/vdot_mediapipe_landmarks/annotations_vdot_binary.pkl

Results saved to:
  experiments/ingestion/results/vdot_pipeline_sanity_check.csv
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import torch

from ingestion_classification.inference.model_loader import load_ingestion_model
from ingestion_classification.inference.classifier import sliding_window_classify

CONF_THRESH = 0.5   # matches classify_main.py's CONFIDENCE_THRESHOLD default

MODELS: dict[str, dict] = {
    "stgcnpp": {
        "before": "weights/stgcnpp_mediapipe_intake_binary.pth",
        "after":  "weights/stgcnpp_mediapipe_intake_binary_vdot.pth",
    },
    "agcn2s": {
        "before": "weights/agcn2s_mediapipe_intake_binary.pth",
        "after":  "weights/agcn2s_mediapipe_intake_binary_vdot.pth",
    },
    "posec3d": {
        "before": "weights/posec3d_mediapipe_intake_binary.pth",
        "after":  "weights/posec3d_mediapipe_intake_binary_vdot.pth",
    },
}

RESULTS_DIR = Path("experiments/ingestion/results")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("VDOT end-to-end ingestion pipeline sanity check")
    p.add_argument("--data_root", type=str, default="data/vdot_mediapipe_landmarks")
    p.add_argument("--ann_file",  type=str,
                   default="data/vdot_mediapipe_landmarks/annotations_vdot_binary.pkl")
    p.add_argument("--skip", nargs="*", default=[])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    ann_file  = Path(args.ann_file)

    with open(ann_file, "rb") as fh:
        ann_data = pickle.load(fh)
    test_frame_dirs = set(ann_data["split"]["test"])
    ann_map = {a["frame_dir"]: a for a in ann_data["annotations"]}

    test_clips = sorted(test_frame_dirs)
    print(f"VDOT test split: {len(test_clips)} clips\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []

    for model_name, paths in MODELS.items():
        if model_name in args.skip:
            continue
        print(f"\n{'='*60}\n  {model_name}\n{'='*60}")

        for stage, wt_key in [("before", "before"), ("after", "after")]:
            wt_path = Path(paths[wt_key])
            if not wt_path.exists():
                print(f"  [{stage}] checkpoint not found: {wt_path} — skipping")
                continue

            model, forward_fn = load_ingestion_model(
                model_name, wt_path, num_classes=2, device=device,
            )

            n_correct = 0
            for frame_dir in test_clips:
                lm = np.load(str(data_root / f"{frame_dir}.npy")).astype(np.float32)
                avg_probs, _ = sliding_window_classify(
                    lm, model, device, forward_fn, intake_class_indices=(1,),
                )
                intake_prob = float(avg_probs[1])
                detected    = intake_prob >= CONF_THRESH
                gt_label    = bool(ann_map[frame_dir]["label"])
                correct     = detected == gt_label
                n_correct  += int(correct)

                rows.append({
                    "model": model_name, "stage": stage, "frame_dir": frame_dir,
                    "intake_prob": round(intake_prob, 4),
                    "ingestion_detected": detected,
                    "ground_truth_intake": gt_label,
                    "correct": correct,
                })

            acc = n_correct / max(len(test_clips), 1)
            print(f"  [{stage}] {wt_path.name}: "
                  f"{n_correct}/{len(test_clips)} correct ({acc:.1%})")

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if rows:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / "vdot_pipeline_sanity_check.csv"
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nPer-clip results saved to {out_path}")
    else:
        print("\nNo results produced — check that checkpoints exist.")


if __name__ == "__main__":
    main()
