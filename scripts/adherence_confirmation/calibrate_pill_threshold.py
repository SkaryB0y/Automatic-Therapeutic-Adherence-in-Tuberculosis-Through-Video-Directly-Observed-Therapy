"""
scripts/adherence_confirmation/calibrate_pill_threshold.py

Calibrates AdherencePipeline's pill-match threshold (currently a placeholder
0.5 in adherence_pipeline.py — real observed scores on 4 test videos ranged
0.14-0.43, never clearing it) against real genuine/impostor similarity
scores, mirroring how the face-match threshold (0.4) was derived from real
LFW fold data rather than guessed.

No existing genuine/impostor labeled score set exists for pill retrieval in
this repo (unlike face recognition's LFW/RFW notebooks) — this script builds
one:
  - Genuine: the patient's OTHER TicTac reference photos not used to build
    the gallery (e.g. tictac_1.PNG/tictac_3.PNG, when only tictac_2.PNG was
    enrolled) — held-out the same way an LFW fold holds out query images
    from the reference set.
  - Impostor: a random sample of real NIH pill images
    (classification_data/segmented_nih_pills_224/) — guaranteed "not this
    patient's medication" negatives.

Caveat printed at the end: only as many genuine examples exist as the
patient has un-enrolled reference photos (often just 1-2) — this is a real
but data-limited calibration, not LFW-scale statistical power. Treat the
result as a reasonable starting point, not a final validated number, until
more genuine examples (more reference photos, or confirmed-correct video
crops) are available.

Usage:
    docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/calibrate_pill_threshold.py \\
        --gallery_csv "/workspace/data/medication_classification/classification/ePillID_data/retrieval/patients/gallery_patient_002.csv" \\
        --tictac_dir "/workspace/data/medication_classification/classification/ePillID_data/custom_items/tictac" \\
        --nih_pills_dir "/workspace/data/medication_classification/classification/ePillID_data/classification_data/segmented_nih_pills_224" \\
        --pill_model mobilenetv4
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from medication_classification.inference.embedder import Embedder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Calibrate the pill-match threshold against real scores")
    p.add_argument("--gallery_csv", type=str, required=True)
    p.add_argument("--tictac_dir", type=str, required=True,
                   help="Directory of all TicTac reference photos (including the enrolled one)")
    p.add_argument("--nih_pills_dir", type=str, required=True,
                   help="Directory of real NIH pill images to sample impostors from")
    p.add_argument("--pill_model", type=str, default="mobilenetv4",
                   choices=["efficientnetv2", "mobilenetv4", "swin"])
    p.add_argument("--n_impostors", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    embedder = Embedder(model_name=args.pill_model, gallery_csv=args.gallery_csv)

    # ── Genuine examples: TicTac photos NOT already enrolled in the gallery ──
    gallery_df = pd.read_csv(args.gallery_csv)
    enrolled_names = {Path(p).name for p in gallery_df["image_path"]}

    tictac_dir = Path(args.tictac_dir)
    held_out = [p for p in sorted(tictac_dir.iterdir()) if p.name not in enrolled_names]
    if not held_out:
        raise RuntimeError(
            f"No held-out TicTac photos found in {tictac_dir} (all are already enrolled: "
            f"{enrolled_names}) — can't calibrate without at least one genuine example."
        )

    print(f"Enrolled in gallery: {sorted(enrolled_names)}")
    print(f"Held-out genuine examples ({len(held_out)}): {[p.name for p in held_out]}\n")

    genuine_scores = []
    for path in held_out:
        crop = cv2.imread(str(path))
        results = embedder.retrieve(crop, top_k=1)
        score = results[0]["score"] if results else 0.0
        genuine_scores.append(score)
        print(f"  [genuine] {path.name}: score={score:.4f}")

    # ── Impostor examples: random real NIH pills (definitely not TicTac) ────
    nih_dir = Path(args.nih_pills_dir)
    all_nih = sorted(nih_dir.glob("*.jpg"))
    sample = random.sample(all_nih, min(args.n_impostors, len(all_nih)))
    print(f"\nSampling {len(sample)} impostor images from {nih_dir}\n")

    impostor_scores = []
    for path in sample:
        crop = cv2.imread(str(path))
        if crop is None:
            continue
        results = embedder.retrieve(crop, top_k=1)
        score = results[0]["score"] if results else 0.0
        impostor_scores.append(score)

    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)

    print(f"\nGenuine  scores (n={len(genuine_scores)}):  "
          f"min={genuine_scores.min():.4f}  max={genuine_scores.max():.4f}  "
          f"mean={genuine_scores.mean():.4f}")
    print(f"Impostor scores (n={len(impostor_scores)}):  "
          f"min={impostor_scores.min():.4f}  max={impostor_scores.max():.4f}  "
          f"mean={impostor_scores.mean():.4f}  "
          f"95th pct={np.percentile(impostor_scores, 95):.4f}")

    # ── Threshold sweep (Youden's J = TPR - FPR), plain numpy, no sklearn dep ──
    print(f"\n{'threshold':>10}  {'TPR':>8}  {'FPR':>8}  {'J=TPR-FPR':>10}  {'F1':>8}")
    best_j, best_t_j = -1.0, 0.5
    best_f1, best_t_f1 = -1.0, 0.5
    for t in np.arange(0.0, 1.01, 0.01):
        tpr = float((genuine_scores >= t).mean())
        fpr = float((impostor_scores >= t).mean())
        tp = (genuine_scores >= t).sum()
        fp = (impostor_scores >= t).sum()
        fn = (genuine_scores < t).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j, best_t_j = j, t
        if f1 > best_f1:
            best_f1, best_t_f1 = f1, t
        if round(t * 20) % 1 == 0:  # print every 0.05
            print(f"{t:>10.2f}  {tpr:>8.3f}  {fpr:>8.3f}  {j:>10.3f}  {f1:>8.3f}")

    print(f"\nBest threshold by Youden's J: {best_t_j:.2f}  (J={best_j:.3f})")
    print(f"Best threshold by F1:         {best_t_f1:.2f}  (F1={best_f1:.3f})")
    print(
        f"\nCAVEAT: only {len(genuine_scores)} genuine example(s) available "
        f"(this patient has {len(held_out)} un-enrolled TicTac reference photo(s)) — "
        "treat this as a starting point, not a statistically validated threshold. "
        "Re-run with more genuine examples (more reference photos, or manually "
        "confirmed-correct video crops) as they become available."
    )


if __name__ == "__main__":
    main()
