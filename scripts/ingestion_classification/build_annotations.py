"""
scripts/ingestion_classification/build_annotations.py

Build annotations_cross_subject.pkl from the extracted .npy landmark files.

Parses NTU RGB+D filenames (e.g. S001C001P001R001A001_rgb) to extract:
  - Subject ID (P field) → used for the cross-subject train/val/test split
  - Action label (A field, 0-indexed) → stored as the class label

NTU RGB+D 120 cross-subject split
-----------------------------------
  The official protocol assigns subjects to train vs test.
  We further carve a validation set from the test subjects, using a greedy
  balanced split that equalises TOTAL INTAKE CLIP COUNT between val and test
  (not merely subject count).

  Train subjects (52): the official NTU120 X-Sub training subjects
  Val subjects  (27): greedy-balanced half of the official test subjects
  Test subjects (27): greedy-balanced half of the official test subjects

  NTU60 subjects (IDs ≤40) perform A001/A002; they are split by intake clip
  count.  NTU120-only subjects (IDs >40) are split by total clip count so
  background volumes are also balanced.

Output
------
  data/ntu_mediapipe_landmarks/annotations_cross_subject.pkl
  {
    "split": {
        "train": ["S001C001P001R001A001_rgb", ...],
        "val":   [...],
        "test":  [...]
    },
    "annotations": [
        {"frame_dir": "S001C001P001R001A001_rgb", "label": 0, "total_frames": 300},
        ...
    ]
  }

Usage
-----
  python scripts/ingestion_classification/build_annotations.py
  python scripts/ingestion_classification/build_annotations.py \\
      --npy_dir data/ntu_mediapipe_landmarks \\
      --output  data/ntu_mediapipe_landmarks/annotations_cross_subject.pkl
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# ── NTU RGB+D 120 cross-subject split ─────────────────────────────────────────
# Official training subjects (52 subjects) from the NTU120 paper (Liu et al., 2019)
TRAIN_SUBJECTS: frozenset[int] = frozenset({
    1,  2,  4,  5,  8,  9,  13, 14, 15, 16,
    17, 18, 19, 25, 27, 28, 31, 34, 35, 38,
    46, 47, 49, 50, 52, 53, 54, 55, 56, 57,
    58, 59, 70, 74, 78, 80, 81, 82, 83, 84,
    85, 86, 89, 91, 92, 93, 94, 95, 97, 98,
    100, 103,
})

ALL_SUBJECTS: frozenset[int] = frozenset(range(1, 107))

# NTU action labels that correspond to intake (0-indexed)
INTAKE_LABELS: dict[int, str] = {0: "drink_water", 1: "eat_meal_snack"}

# Regex for NTU filename: SsssC cccP pppR rrrA aaa (with optional _rgb or _skeleton suffix)
_NTU_RE = re.compile(
    r"^S(?P<setup>\d{3})"
    r"C(?P<camera>\d{3})"
    r"P(?P<subject>\d{3})"
    r"R(?P<replication>\d{3})"
    r"A(?P<action>\d{3})"
    r"(?:_rgb|_skeleton|_depth)?$",
    re.IGNORECASE,
)


def parse_ntu_filename(stem: str) -> dict[str, int] | None:
    """
    Parse an NTU RGB+D filename stem.

    Returns dict with keys: setup, camera, subject, replication, action
    (all 1-indexed integers), or None if the filename doesn't match.
    """
    m = _NTU_RE.match(stem)
    if m is None:
        return None
    return {k: int(v) for k, v in m.groupdict().items()}


def _greedy_balance(
    subjects: list[int],
    counts: dict[int, int],
) -> tuple[frozenset[int], frozenset[int]]:
    """
    Split subjects into two sets so that the sum of counts is as equal as
    possible. Greedy: sort by count descending, assign each subject to
    whichever side currently has the lower running total.
    """
    ordered = sorted(subjects, key=lambda s: counts.get(s, 0), reverse=True)
    val_list:  list[int] = []
    test_list: list[int] = []
    val_total = test_total = 0
    for s in ordered:
        c = counts.get(s, 0)
        if val_total <= test_total:
            val_list.append(s)
            val_total += c
        else:
            test_list.append(s)
            test_total += c
    return frozenset(val_list), frozenset(test_list)


def subject_to_split(subject_id: int, val_subjects: frozenset[int]) -> str:
    if subject_id in TRAIN_SUBJECTS:
        return "train"
    if subject_id in val_subjects:
        return "val"
    return "test"


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build annotations_cross_subject.pkl for NTU landmark dataset"
    )
    p.add_argument(
        "--npy_dir", type=Path,
        default=Path("data/ntu_mediapipe_landmarks"),
        help="Directory containing the .npy landmark files",
    )
    p.add_argument(
        "--output", type=Path, default=None,
        help="Output .pkl path (default: <npy_dir>/annotations_cross_subject.pkl)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.npy_dir.exists():
        print(f"Directory not found: {args.npy_dir}")
        print("Run extract_ntu_landmarks.py first.")
        sys.exit(1)

    out_path = args.output or (args.npy_dir / "annotations_cross_subject.pkl")

    npy_files = sorted(args.npy_dir.glob("*.npy"))
    if not npy_files:
        print(f"No .npy files found in {args.npy_dir}")
        sys.exit(1)

    print(f"Found {len(npy_files):,} .npy files in {args.npy_dir}\n")

    # ── Pass 1: count clips per non-train subject (filename only) ──────────────
    # intake_counts : NTU60 subjects (≤40) — used to balance A001/A002 clips
    # total_counts  : NTU120-only subjects (>40) — used to balance background clips
    intake_counts: dict[int, int] = Counter()
    total_counts:  dict[int, int] = Counter()

    for npy_path in npy_files:
        parsed = parse_ntu_filename(npy_path.stem)
        if parsed is None:
            continue
        subject_id = parsed["subject"]
        if subject_id in TRAIN_SUBJECTS:
            continue
        label = parsed["action"] - 1        # 0-indexed
        if subject_id <= 40:
            if label in INTAKE_LABELS:
                intake_counts[subject_id] += 1
        else:
            total_counts[subject_id] += 1

    # ── Compute balanced val / test split ──────────────────────────────────────
    _nontest = sorted(ALL_SUBJECTS - TRAIN_SUBJECTS)
    _ntu60   = [s for s in _nontest if s <= 40]   # perform A001/A002
    _ntu120  = [s for s in _nontest if s > 40]

    val_ntu60,  test_ntu60  = _greedy_balance(_ntu60,  intake_counts)
    val_ntu120, _           = _greedy_balance(_ntu120, total_counts)

    VAL_SUBJECTS = val_ntu60 | val_ntu120

    # ── Pass 2: build annotations ──────────────────────────────────────────────
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    annotations: list[dict] = []
    skipped_parse   = 0
    label_counter   = Counter()
    split_counter   = Counter()

    intake_val_by_subject:  dict[int, int] = Counter()
    intake_test_by_subject: dict[int, int] = Counter()

    for npy_path in npy_files:
        stem   = npy_path.stem          # e.g. S001C001P001R001A001_rgb
        parsed = parse_ntu_filename(stem)

        if parsed is None:
            skipped_parse += 1
            print(f"  WARNING: could not parse filename '{stem}' — skipped")
            continue

        subject_id = parsed["subject"]
        action_1ix = parsed["action"]       # 1-indexed NTU action (1–120)
        label      = action_1ix - 1         # 0-indexed label (0–119)

        # Load the .npy to get the real frame count.
        # Files written during an interrupted extraction run may be corrupt.
        try:
            lm = np.load(str(npy_path))
            total_frames = int(lm.shape[0])
        except (ValueError, OSError) as exc:
            skipped_parse += 1
            print(f"  WARNING: corrupt .npy '{stem}' — {exc} — skipped")
            continue

        split_name = subject_to_split(subject_id, VAL_SUBJECTS)
        split[split_name].append(stem)
        annotations.append({
            "frame_dir":    stem,
            "label":        label,
            "total_frames": total_frames,
            "subject_id":   subject_id,
            "action_id":    action_1ix,
        })

        label_counter[label] += 1
        split_counter[split_name] += 1

        if label in INTAKE_LABELS:
            if split_name == "val":
                intake_val_by_subject[subject_id] += 1
            elif split_name == "test":
                intake_test_by_subject[subject_id] += 1

    # ── Statistics ─────────────────────────────────────────────────────────────
    print("-" * 50)
    print(f"Split distribution:")
    for s in ("train", "val", "test"):
        print(f"  {s:<6}: {split_counter[s]:,} clips")
    print(f"  total : {sum(split_counter.values()):,} clips")
    if skipped_parse:
        print(f"\n  WARNING: {skipped_parse} files skipped (unrecognised filename format)")

    print(f"\nClass distribution (all splits):")
    n_background = sum(v for k, v in label_counter.items() if k not in INTAKE_LABELS)
    n_drink      = label_counter.get(0, 0)
    n_eat        = label_counter.get(1, 0)
    n_intake     = n_drink + n_eat
    total        = sum(label_counter.values())
    print(f"  background    : {n_background:,}  ({n_background/max(total,1)*100:.1f}%)")
    print(f"  eating  (A002): {n_eat:,}  ({n_eat/max(total,1)*100:.1f}%)")
    print(f"  drinking(A001): {n_drink:,}  ({n_drink/max(total,1)*100:.1f}%)")
    print(f"  intake total  : {n_intake:,}  ({n_intake/max(total,1)*100:.1f}%)")

    print(f"\nUnique NTU actions represented: {len(label_counter)}/120")

    # ── Intake split balance verification ──────────────────────────────────────
    val_intake_total  = sum(intake_val_by_subject.values())
    test_intake_total = sum(intake_test_by_subject.values())
    print(f"\nIntake clip balance (val vs test):")
    print(f"  VAL  ({len(val_ntu60)} NTU60 subjects, {val_intake_total} total intake clips):")
    for s in sorted(intake_val_by_subject):
        print(f"    P{s:03d}: {intake_val_by_subject[s]}")
    print(f"  TEST ({len(test_ntu60)} NTU60 subjects, {test_intake_total} total intake clips):")
    for s in sorted(intake_test_by_subject):
        print(f"    P{s:03d}: {intake_test_by_subject[s]}")

    # ── Save ───────────────────────────────────────────────────────────────────
    payload = {"split": split, "annotations": annotations}
    with open(out_path, "wb") as fh:
        pickle.dump(payload, fh)

    print(f"\nAnnotation file saved: {out_path}")
    print(f"  Keys: {list(payload.keys())}")
    print(f"  annotations[0]: {annotations[0] if annotations else 'none'}")

    print(f"\nNext step:")
    print(f"  docker compose run --rm stgcnpp_train")


if __name__ == "__main__":
    main()
