"""
scripts/adherence_confirmation/run_pipeline_batch.py

Batch-runs the full adherence-confirmation pipeline (run_pipeline.py's logic)
across every (patient, video) pair in a video_root tree, inside a single
process — loads the shared detector/recognizer/ingestion-client resources
ONCE and rebuilds only the per-patient pill Embedder (tied to that patient's
gallery_csv) once per patient, not once per clip.

A per-clip `docker compose run ... run_pipeline.py` (fine for smoke-testing
a handful of videos) reloads every model from scratch each time — observed
~90s/clip, dominated by model/gallery loading, not inference. For a
batch of several hundred clips that's ~8-9 hours; this script does the same work in a
fraction of that by amortizing loading across all of one patient's clips.

Prints the same "===VIDEO=== <patient>/<clip> file=<name>" marker + JSON
block + "ADHERENCE CONFIRMED: <bool>" format run_pipeline.py already prints
for a single clip, so parse_vdot_results.py needs no changes.

Usage:
    docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/run_pipeline_batch.py \\
        --video_root /workspace/data/adherence_confirmation/vdot_v7/videos \\
        --face_gallery /workspace/weights/face_gallery/patients_vdot_v7.faiss \\
        --pill_gallery_dir /workspace/data/medication_classification/classification/ePillID_data/retrieval/patients \\
        --retina_url http://retinaface:8001 \\
        --arcface_url http://arcface_service:8004 \\
        --pill_url http://yolo26_pill_service:8010 \\
        --landmark_url http://ingestion_landmark_service:8020 \\
        --ingestion_url http://agcn2s_service:8022 \\
        --pill_model mobilenetv4
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from face_recognition.detectors.retina_face import RetinaFaceDetector
from face_recognition.recognizers.arcface import ArcFaceRecognizer
from face_recognition.pipelines.verification import FaceVerificationPipeline
from medication_classification.inference.detector_client import PillDetectorClient
from medication_classification.inference.embedder import Embedder
from ingestion_classification.inference.classifier_client import (
    IngestionClassifierClient, IngestionEnsembleClient,
)
from adherence_confirmation.pipeline.adherence_pipeline import (
    DEFAULT_PILL_MATCH_THRESHOLD, AdherencePipeline,
)
from adherence_confirmation.enrollment.face_patient_gallery import DEFAULT_MATCH_THRESHOLD


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Batch-run the full adherence-confirmation pipeline")
    p.add_argument("--video_root", type=str, required=True,
                   help="Directory containing <patient_id>/*.mp4 subfolders")
    p.add_argument("--face_gallery", type=str, required=True)
    p.add_argument("--pill_gallery_dir", type=str, required=True,
                   help="Directory containing gallery_patient_<id>.csv per patient")
    p.add_argument("--pill_model", type=str, default="mobilenetv4",
                   choices=["efficientnetv2", "mobilenetv4", "swin"])
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--face_match_threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    p.add_argument("--pill_match_threshold", type=float, default=DEFAULT_PILL_MATCH_THRESHOLD)
    p.add_argument("--retina_url", type=str, default=None)
    p.add_argument("--arcface_url", type=str, default="http://localhost:8004")
    p.add_argument("--pill_url", type=str, default="http://localhost:8010")
    p.add_argument("--landmark_url", type=str, default="http://localhost:8020")
    p.add_argument("--ensemble", action="store_true",
                   help="Use the validated 3-model ensemble instead of a single ingestion model")
    p.add_argument("--ingestion_url", type=str, default="http://localhost:8022",
                   help="Single-model only (default)")
    p.add_argument("--stgcnpp_url", type=str, default="http://localhost:8021")
    p.add_argument("--agcn2s_url", type=str, default="http://localhost:8022")
    p.add_argument("--posec3d_url", type=str, default="http://localhost:8023")
    p.add_argument("--patients", type=str, nargs="*", default=None,
                   help="Optional subset of patient IDs to run (default: all found)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    video_root = Path(args.video_root)
    pill_gallery_dir = Path(args.pill_gallery_dir)

    retina_detector = RetinaFaceDetector(service_url=args.retina_url)
    pill_detector = PillDetectorClient(service_url=args.pill_url)
    face_verification_pipeline = FaceVerificationPipeline(
        retina_detector, ArcFaceRecognizer(service_url=args.arcface_url),
    )
    if args.ensemble:
        ingestion_client = IngestionEnsembleClient(
            landmark_url=args.landmark_url,
            service_urls={
                "stgcnpp": args.stgcnpp_url,
                "agcn2s": args.agcn2s_url,
                "posec3d": args.posec3d_url,
            },
        )
    else:
        ingestion_client = IngestionClassifierClient(
            service_url=args.ingestion_url, landmark_url=args.landmark_url,
        )

    patient_dirs = sorted(d for d in video_root.iterdir() if d.is_dir())
    if args.patients:
        wanted = set(args.patients)
        patient_dirs = [d for d in patient_dirs if d.name in wanted]

    n_done, n_error = 0, 0
    for patient_dir in patient_dirs:
        patient_id  = patient_dir.name
        gallery_csv = pill_gallery_dir / f"gallery_patient_{patient_id}.csv"
        if not gallery_csv.exists():
            print(f"  [skip patient] {patient_id}: no pill gallery at {gallery_csv}")
            continue

        pill_embedder = Embedder(model_name=args.pill_model, gallery_csv=str(gallery_csv))
        pipeline = AdherencePipeline(
            retina_detector, pill_detector,
            face_verification_pipeline, args.face_gallery,
            pill_embedder, ingestion_client,
            face_match_threshold=args.face_match_threshold,
            pill_match_threshold=args.pill_match_threshold,
            frame_stride=args.stride,
        )

        for video_path in sorted(patient_dir.glob("*.mp4")):
            stem  = video_path.stem                 # e.g. P01_C01_CL_HH_ST
            parts = stem.split("_")
            clip_token = parts[1] if len(parts) > 1 else stem

            print(f"===VIDEO=== {patient_id}/{clip_token} file={stem}")
            try:
                result = pipeline.run(str(video_path), expected_patient_id=patient_id)
                printable = json.loads(json.dumps(result, default=str))
                printable.get("ingestion", {}).pop("frame_scores", None)
                print(json.dumps(printable, indent=2))
                print(f"\nADHERENCE CONFIRMED: {result['adherence_confirmed']}\n")
                n_done += 1
            except Exception:
                print(traceback.format_exc())
                n_error += 1

    print(f"\n===ALL_DONE=== {n_done} ok, {n_error} errors")


if __name__ == "__main__":
    main()
