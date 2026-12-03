"""
scripts/ingestion_classification/build_annotations_vdot.py

Build annotations_vdot_binary.pkl from the VDOT dataset's extracted .npy
landmark files (see extract_ntu_landmarks.py --video_dir
data/adherence_confirmation/vdot_v7/videos --output_dir
data/vdot_mediapipe_landmarks).

Unlike build_annotations.py (NTU filenames, official cross-subject split,
NTU action-id labels), VDOT clips need no NTU action-id remapping — hence
landmark_dataset.py's new label_mode="binary_direct". Labels come from
INGESTION_GROUND_TRUTH below (a fixed per-clip-code table), NOT from
session_metadata.xlsx's "Intake Performed" column directly — that column
tracks whether the participant actually performed the intake in real life,
which is a different question from whether the ingestion gesture is
*visually confirmable* on camera (the thing the classifier actually has to
learn). Per protocol design: A1/A3 have real intake that isn't visually
confirmable (occlusion / insufficient skeleton coverage), and N2 is a
deliberate "medication visible but ingestion not confirmed" negative test
case despite Intake Performed=Yes in the sheet. See INGESTION_GROUND_TRUTH
for the full, protocol-authoritative table (confirmed constant across every
participant).

Split is participant-grouped (no participant's clips appear in more than one
split, to avoid identity/background leakage between train and eval). The
*first* build shuffled all participants with a fixed seed and assigned them
to train / val / test. Every subsequent build preserves those existing
assignments exactly (read back from the current output .pkl before
it gets overwritten) and only randomly assigns whichever participants are
new — otherwise growing the dataset would reshuffle *everyone*, silently
moving old test-split participants into train and invalidating any
before/after test-set numbers already reported from a prior fine-tune run.

Output
------
  data/vdot_mediapipe_landmarks/annotations_vdot_binary.pkl
  {
    "split": {"train": [frame_dir, ...], "val": [...], "test": [...]},
    "annotations": [
        {"frame_dir": "P01_C01_CL_HH_ST", "label": 1, "total_frames": 214,
         "subject_id": "P01"},
        ...
    ]
  }

Usage
-----
  python scripts/ingestion_classification/build_annotations_vdot.py
  python scripts/ingestion_classification/build_annotations_vdot.py \\
      --metadata data/adherence_confirmation/vdot_v7/session_metadata.xlsx \\
      --npy_dir  data/vdot_mediapipe_landmarks \\
      --output   data/vdot_mediapipe_landmarks/annotations_vdot_binary.pkl
"""

from __future__ import annotations

import argparse
import pickle
import random
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

N_TRAIN_SUBJECTS = 15
N_VAL_SUBJECTS   = 3
N_TEST_SUBJECTS  = 4
SPLIT_SEED       = 42

# Per-clip-code ingestion ground truth (visually-confirmable intake gesture),
# constant across every participant by protocol design — NOT the same as
# session_metadata.xlsx's "Intake Performed" column (see module docstring).
# True = ingestion (label 1), False = background (label 0).
INGESTION_GROUND_TRUTH: dict[str, bool] = {
    "C01": True,  "C02": True,  "C03": True,  "C04": True, "C05": True, "C06": True,
    "N01": False, "N02": False, "N03": True,  "N04": False,
    "A01": False, "A02": True,  "A03": False,
}

_CLIP_CODE_RE = re.compile(r"_(C\d\d|N\d\d|A\d\d)_")


def _col_to_idx(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheet(path: str | Path, sheet_file: str = "xl/worksheets/sheet1.xml") -> pd.DataFrame:
    """Read one worksheet of an .xlsx file into a DataFrame (first row = header),
    without requiring openpyxl."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(NS + "si"):
                texts = [t.text or "" for t in si.iter(NS + "t")]
                shared.append("".join(texts))

        root = ET.fromstring(z.read(sheet_file))
        rows = []
        max_col = 0
        for row in root.iter(NS + "row"):
            row_data = {}
            for c in row.findall(NS + "c"):
                idx = _col_to_idx(c.get("r"))
                max_col = max(max_col, idx)
                t = c.get("t")
                v_el = c.find(NS + "v")
                if v_el is None:
                    val = ""
                elif t == "s":
                    val = shared[int(v_el.text)]
                else:
                    val = v_el.text
                row_data[idx] = val
            rows.append(row_data)

    header = [rows[0].get(i, "") for i in range(max_col + 1)]
    data = [[r.get(i, "") for i in range(max_col + 1)] for r in rows[1:]]
    return pd.DataFrame(data, columns=header)


def _load_previous_split(pkl_path: Path) -> dict[str, str]:
    """subject_id -> split name, read from a previously-built annotation pickle
    (empty dict if none exists yet, e.g. the very first build)."""
    if not pkl_path.exists():
        return {}
    with open(pkl_path, "rb") as fh:
        prev = pickle.load(fh)
    ann_map = {a["frame_dir"]: a for a in prev["annotations"]}
    assignment: dict[str, str] = {}
    for split_name, frame_dirs in prev["split"].items():
        for fd in frame_dirs:
            if fd in ann_map:
                assignment[ann_map[fd]["subject_id"]] = split_name
    return assignment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build annotations_vdot_binary.pkl for the VDOT landmark dataset"
    )
    p.add_argument(
        "--metadata", type=Path,
        default=Path("data/adherence_confirmation/vdot_v7/session_metadata.xlsx"),
    )
    p.add_argument(
        "--npy_dir", type=Path,
        default=Path("data/vdot_mediapipe_landmarks"),
    )
    p.add_argument(
        "--output", type=Path, default=None,
        help="Output .pkl path (default: <npy_dir>/annotations_vdot_binary.pkl)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.npy_dir.exists():
        print(f"Directory not found: {args.npy_dir}")
        print("Run extract_ntu_landmarks.py against the VDOT video tree first.")
        sys.exit(1)
    if not args.metadata.exists():
        print(f"Metadata file not found: {args.metadata}")
        sys.exit(1)

    out_path = args.output or (args.npy_dir / "annotations_vdot_binary.pkl")

    meta = read_xlsx_sheet(args.metadata)
    meta = meta[meta["Subject ID"].str.match(r"^P\d\d$", na=False)].copy()

    npy_stems = {p.stem for p in args.npy_dir.glob("*.npy")}
    print(f"Metadata rows (P\\d\\d pattern): {len(meta)}")
    print(f".npy files present in {args.npy_dir}: {len(npy_stems)}\n")

    annotations: list[dict] = []
    per_subject_clips: dict[str, list[str]] = {}
    skipped_no_npy = 0
    skipped_mismatch = 0
    skipped_no_gt = 0

    for _, row in meta.iterrows():
        subject_id = row["Subject ID"]
        frame_dir  = row["Recording ID"]

        # Guard against spreadsheet typos in Recording ID (seen in the wild: a
        # template row for one participant referencing another's real clip by
        # mistake) — trust the filename's own participant prefix over the
        # Subject ID column; a mismatch means this row's Recording ID doesn't
        # actually belong to this subject, so treat it as unusable rather than
        # risk double-counting a real clip across two participants (which would
        # leak the same clip into two different train/val/test splits).
        if not frame_dir.startswith(f"{subject_id}_"):
            print(f"  WARNING: metadata row for {subject_id} has Recording ID "
                  f"'{frame_dir}' (participant-prefix mismatch) — skipped")
            skipped_mismatch += 1
            continue

        if frame_dir not in npy_stems:
            skipped_no_npy += 1
            continue

        npy_path = args.npy_dir / f"{frame_dir}.npy"
        try:
            lm = np.load(str(npy_path))
            total_frames = int(lm.shape[0])
        except (ValueError, OSError) as exc:
            print(f"  WARNING: corrupt .npy '{frame_dir}' — {exc} — skipped")
            skipped_no_npy += 1
            continue

        clip_match = _CLIP_CODE_RE.search(frame_dir)
        clip_code  = clip_match.group(1) if clip_match else None
        if clip_code not in INGESTION_GROUND_TRUTH:
            print(f"  WARNING: no ingestion ground truth for clip code "
                  f"'{clip_code}' (frame_dir={frame_dir}) — skipped")
            skipped_no_gt += 1
            continue

        label = 1 if INGESTION_GROUND_TRUTH[clip_code] else 0
        annotations.append({
            "frame_dir":    frame_dir,
            "label":        label,
            "total_frames": total_frames,
            "subject_id":   subject_id,
        })
        per_subject_clips.setdefault(subject_id, []).append(frame_dir)

    if skipped_mismatch:
        print(f"Skipped {skipped_mismatch} metadata rows with a participant-prefix "
              f"mismatch (see warnings above)\n")
    if skipped_no_npy:
        print(f"Skipped {skipped_no_npy} metadata rows with no matching/valid .npy "
              f"(landmark extraction failures or --min_valid_ratio drops)\n")
    if skipped_no_gt:
        print(f"Skipped {skipped_no_gt} rows with no ingestion ground truth "
              f"(unrecognized clip code — see warnings above)\n")

    subjects = sorted(per_subject_clips)

    # Preserve every previously-assigned participant's split exactly (read
    # from the existing output .pkl, i.e. the prior build) — only decide
    # splits for participants that are genuinely new this run. This keeps a
    # dataset-growth event from silently reshuffling old test-split
    # participants into train (which would invalidate already-reported
    # before/after fine-tune numbers).
    prev_assignment = _load_previous_split(out_path)
    fixed_subjects  = {s for s in subjects if s in prev_assignment}
    new_subjects    = sorted(s for s in subjects if s not in prev_assignment)

    if fixed_subjects:
        print(f"Preserving existing split for {len(fixed_subjects)} previously-assigned "
              f"participant(s): {sorted(fixed_subjects)}")
    if new_subjects:
        print(f"Assigning split for {len(new_subjects)} new participant(s): {new_subjects}")

    train_subjects = {s for s in fixed_subjects if prev_assignment[s] == "train"}
    val_subjects   = {s for s in fixed_subjects if prev_assignment[s] == "val"}
    test_subjects  = {s for s in fixed_subjects if prev_assignment[s] == "test"}

    if new_subjects:
        total_ratio = N_TRAIN_SUBJECTS + N_VAL_SUBJECTS + N_TEST_SUBJECTS
        rng = random.Random(SPLIT_SEED)
        shuffled_new = new_subjects.copy()
        rng.shuffle(shuffled_new)
        n_new = len(shuffled_new)
        n_new_train = round(n_new * (N_TRAIN_SUBJECTS / total_ratio))
        n_new_val   = round(n_new * (N_VAL_SUBJECTS   / total_ratio))
        train_subjects |= set(shuffled_new[:n_new_train])
        val_subjects   |= set(shuffled_new[n_new_train:n_new_train + n_new_val])
        test_subjects  |= set(shuffled_new[n_new_train + n_new_val:])

    def subject_to_split(subject_id: str) -> str:
        if subject_id in train_subjects:
            return "train"
        if subject_id in val_subjects:
            return "val"
        return "test"

    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_counter = Counter()
    label_counter_by_split: dict[str, Counter] = {
        "train": Counter(), "val": Counter(), "test": Counter(),
    }

    for a in annotations:
        s = subject_to_split(a["subject_id"])
        split[s].append(a["frame_dir"])
        split_counter[s] += 1
        label_counter_by_split[s][a["label"]] += 1

    print("-" * 50)
    print("Participant assignment:")
    print(f"  train ({len(train_subjects):2d}): {sorted(train_subjects)}")
    print(f"  val   ({len(val_subjects):2d}): {sorted(val_subjects)}")
    print(f"  test  ({len(test_subjects):2d}): {sorted(test_subjects)}")

    print("\nSplit distribution:")
    for s in ("train", "val", "test"):
        bg = label_counter_by_split[s][0]
        intake = label_counter_by_split[s][1]
        print(f"  {s:<6}: {split_counter[s]:3d} clips  "
              f"(background={bg}, intake={intake})")
    print(f"  total : {sum(split_counter.values())} clips")

    payload = {"split": split, "annotations": annotations}
    with open(out_path, "wb") as fh:
        pickle.dump(payload, fh)

    print(f"\nAnnotation file saved: {out_path}")
    print(f"  annotations[0]: {annotations[0] if annotations else 'none'}")


if __name__ == "__main__":
    main()
