"""
scripts/adherence_confirmation/enroll_patient_face.py

Build a patient face-identification gallery from a manifest CSV, using the
live RetinaFace + ArcFace services — the winning pipeline on both LFW
accuracy and RFW cross-race fairness — to embed each reference photo.

Manifest CSV columns: patient_id, name, image_path
  - image_path may be relative to --data_root or absolute.
  - Multiple rows per patient_id are allowed (multiple reference photos per
    patient improve identify() robustness).

Intended to run inside arcface_service's container (image tese-insightface),
which already pins the correct torch+numpy pairing this depends on — not
against the host's local Python environment. Reaches sibling containers by
service name (default compose network), not localhost.

Usage:
    docker compose run --rm arcface_service python scripts/adherence_confirmation/enroll_patient_face.py \\
        --manifest data/face_recognition/enrollment/manifest.csv \\
        --output   weights/face_gallery/patients.faiss \\
        --retina_url http://retinaface:8001 \\
        --arcface_url http://arcface_service:8004
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from face_recognition.detectors.retina_face import RetinaFaceDetector
from face_recognition.recognizers.arcface import ArcFaceRecognizer
from face_recognition.pipelines.verification import FaceVerificationPipeline
from adherence_confirmation.enrollment.face_patient_gallery import PatientGallery


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build patient face-identification gallery")
    p.add_argument("--manifest", type=str, required=True,
                   help="CSV with columns: patient_id, name, image_path")
    p.add_argument("--output", type=str, required=True,
                   help="Output .faiss path")
    p.add_argument("--data_root", type=str, default="",
                   help="Prefix joined to relative image_path values in the manifest")
    p.add_argument("--retina_url", type=str, default=None,
                   help="Override RetinaFace service URL (default: RETINAFACE_SERVICE_URL "
                        "env var or http://localhost:8001 — use http://retinaface:8001 "
                        "when running via docker compose)")
    p.add_argument("--arcface_url", type=str, default="http://localhost:8004",
                   help="ArcFace service URL (use http://arcface_service:8004 when "
                        "running via docker compose)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # dtype=str: without this, a numeric-looking patient_id like "002" is read
    # as the integer 2, silently dropping the leading zero.
    df   = pd.read_csv(args.manifest, dtype={"patient_id": str, "name": str})

    required = {"patient_id", "name", "image_path"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required column(s): {missing}")

    detector   = RetinaFaceDetector(service_url=args.retina_url)
    recognizer = ArcFaceRecognizer(service_url=args.arcface_url)
    pipeline   = FaceVerificationPipeline(detector, recognizer)
    gallery    = PatientGallery(pipeline)

    data_root = Path(args.data_root) if args.data_root else None
    n_ok, n_fail = 0, 0
    for _, row in df.iterrows():
        img_path = Path(row["image_path"])
        if data_root is not None and not img_path.is_absolute():
            img_path = data_root / img_path

        image = Image.open(img_path).convert("RGB")
        ok    = gallery.enroll(str(row["patient_id"]), str(row["name"]), image)
        n_ok    += int(ok)
        n_fail  += int(not ok)

    print(f"\nEnrolled {n_ok} reference photo(s), {n_fail} failed")
    gallery.save(args.output)


if __name__ == "__main__":
    main()
