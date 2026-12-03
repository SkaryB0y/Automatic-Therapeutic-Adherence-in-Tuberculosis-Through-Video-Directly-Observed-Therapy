"""
scripts/adherence_confirmation/calibrate_identity_threshold.py

Calibrates AdherencePipeline's face-match threshold against real genuine/
impostor scores from the VDOT v7 dataset, rather than the LFW-derived 0.4
(a different domain — curated photo pairs vs. phone-recorded video clips).

For each clip, re-selects the same best face frame select_best_face_frame()
picked and queries it against ALL enrolled patients (top_k=15), not just the
correct one — one identify() call per clip yields 1 genuine score (against
the clip's actual subject) and 14 impostor scores (against every other
enrolled patient) for free, since FAISS already scores every gallery entry.
Across 195 clips this gives ~195 genuine and ~2,730 impostor score pairs —
far more statistical power than the pill threshold's n=2 genuine examples.

Usage:
    docker compose run --rm arcface_service python scripts/adherence_confirmation/calibrate_identity_threshold.py \\
        --metadata /workspace/data/adherence_confirmation/vdot_v7/session_metadata.xlsx \\
        --video_root /workspace/data/adherence_confirmation/vdot_v7/videos \\
        --face_gallery /workspace/weights/face_gallery/patients_vdot_v7.faiss \\
        --retina_url http://retinaface:8001 \\
        --arcface_url http://arcface_service:8004
"""

from __future__ import annotations

import argparse
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from face_recognition.detectors.retina_face import RetinaFaceDetector
from face_recognition.recognizers.arcface import ArcFaceRecognizer
from face_recognition.pipelines.verification import FaceVerificationPipeline
from adherence_confirmation.enrollment.face_patient_gallery import PatientGallery, DEFAULT_MATCH_THRESHOLD
from adherence_confirmation.selection.frame_selection import select_best_face_frame
from adherence_confirmation.video.frame_sampling import read_frame_at

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _col_to_idx(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheet(path, sheet_file="xl/worksheets/sheet1.xml") -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(NS + "si"):
                shared.append("".join(t.text or "" for t in si.iter(NS + "t")))
        root = ET.fromstring(z.read(sheet_file))
        rows, max_col = [], 0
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


def parse_args():
    p = argparse.ArgumentParser("Calibrate the face-match threshold against real genuine/impostor scores")
    p.add_argument("--metadata", type=str, required=True)
    p.add_argument("--video_root", type=str, required=True)
    p.add_argument("--face_gallery", type=str, required=True)
    p.add_argument("--retina_url", type=str, default=None)
    p.add_argument("--arcface_url", type=str, default="http://localhost:8004")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--output", type=str, default=None,
                   help="Optional CSV path to save every (clip, gallery_patient, score, is_genuine) row")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    retina = RetinaFaceDetector(service_url=args.retina_url)
    pipeline = FaceVerificationPipeline(retina, ArcFaceRecognizer(service_url=args.arcface_url))
    gallery = PatientGallery.load(args.face_gallery, pipeline, threshold=DEFAULT_MATCH_THRESHOLD)
    n_enrolled = len(gallery._index.patient_ids) if hasattr(gallery._index, "patient_ids") else None

    meta = read_xlsx_sheet(args.metadata)
    video_root = Path(args.video_root)

    all_scores = []  # (recording_id, subject_id, gallery_patient_id, score, is_genuine)

    for _, row in meta.iterrows():
        subject_id = row["Subject ID"]
        recording_id = row["Recording ID"]
        video_path = video_root / subject_id / f"{recording_id}.mp4"
        if not video_path.exists():
            print(f"  [skip] {recording_id}: video not found")
            continue

        try:
            face = select_best_face_frame(str(video_path), retina, stride=args.stride)
        except FileNotFoundError as exc:
            print(f"  [skip] {recording_id}: {exc}")
            continue
        if face is None:
            print(f"  [no face] {recording_id}")
            continue

        raw_frame = read_frame_at(str(video_path), face["frame_idx"])
        matches = gallery.identify(raw_frame, top_k=50)  # effectively "all" enrolled patients
        if not matches:
            print(f"  [identify failed] {recording_id}")
            continue

        for m in matches:
            all_scores.append({
                "recording_id": recording_id,
                "subject_id": subject_id,
                "gallery_patient_id": m["patient_id"],
                "score": m["score"],
                "is_genuine": m["patient_id"] == subject_id,
            })
        print(f"  {recording_id}: {len(matches)} scores collected")

    scores_df = pd.DataFrame(all_scores)
    if args.output:
        scores_df.to_csv(args.output, index=False)
        print(f"\nSaved {len(scores_df)} score rows -> {args.output}")

    genuine = scores_df[scores_df["is_genuine"]]["score"].to_numpy()
    impostor = scores_df[~scores_df["is_genuine"]]["score"].to_numpy()

    print(f"\nGenuine  scores (n={len(genuine)}):  mean={genuine.mean():.4f}  "
          f"median={np.median(genuine):.4f}  min={genuine.min():.4f}  max={genuine.max():.4f}")
    print(f"Impostor scores (n={len(impostor)}):  mean={impostor.mean():.4f}  "
          f"median={np.median(impostor):.4f}  min={impostor.min():.4f}  max={impostor.max():.4f}  "
          f"95th pct={np.percentile(impostor, 95):.4f}  99th pct={np.percentile(impostor, 99):.4f}")

    print(f"\n{'threshold':>10}  {'TPR':>8}  {'FPR':>8}  {'J=TPR-FPR':>10}  {'F1':>8}")
    best_j, best_t_j = -1.0, 0.5
    best_f1, best_t_f1 = -1.0, 0.5
    for t in np.arange(0.0, 1.001, 0.01):
        tpr = float((genuine >= t).mean())
        fpr = float((impostor >= t).mean())
        tp = (genuine >= t).sum()
        fp = (impostor >= t).sum()
        fn = (genuine < t).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j, best_t_j = j, t
        if f1 > best_f1:
            best_f1, best_t_f1 = f1, t
        if round(t * 20) % 1 == 0:
            print(f"{t:>10.2f}  {tpr:>8.3f}  {fpr:>8.3f}  {j:>10.3f}  {f1:>8.3f}")

    print(f"\nBest threshold by Youden's J: {best_t_j:.2f}  (J={best_j:.3f})")
    print(f"Best threshold by F1:         {best_t_f1:.2f}  (F1={best_f1:.3f})")


if __name__ == "__main__":
    main()
