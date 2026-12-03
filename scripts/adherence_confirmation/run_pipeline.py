"""
scripts/adherence_confirmation/run_pipeline.py

End-to-end adherence-confirmation CLI: runs the face identity, medication
identification, and ingestion/action legs against one video and prints the
combined verdict.

The medication leg's Embedder loads a real torch model in-process (needs
tese-pill-pytorch's exact timm/torchvision versions) — every other leg is a
plain HTTP call to an already-running sibling container, so this script
must run inside one of the embedding services' containers, not
arcface_service (which has no guarantee of the right pill-model deps).

Usage:
    docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/run_pipeline.py \\
        --video "/workspace/data/adherence_confirmation/videos/C001.mp4" \\
        --patient_id 002 \\
        --face_gallery "/workspace/weights/face_gallery/patients.faiss" \\
        --pill_gallery_csv "/workspace/data/medication_classification/classification/ePillID_data/retrieval/patients/gallery_patient_002.csv" \\
        --retina_url http://retinaface:8001 \\
        --arcface_url http://arcface_service:8004 \\
        --pill_url http://yolo26_pill_service:8010 \\
        --landmark_url http://ingestion_landmark_service:8020 \\
        --pill_model mobilenetv4

Ingestion defaults to a single model (IngestionClassifierClient, --ingestion_url,
default agcn2s_service:8022). A validated 3-model ensemble also exists
(IngestionEnsembleClient) and beats every standalone model on the large
benchmark test set (24,840 clips, see
scripts/ingestion_classification/sweep_ensemble_weights_binary.py) — but it
has not been validated on real-world footage, where a domain shift between
the benchmark and a different camera/room setup (e.g. an overconfident
PoseC3D, the highest-weighted model in the sweep) may erase that advantage.
Pass --ensemble to opt into it once more real-world validation exists.
"""

from __future__ import annotations

import argparse
import json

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
    p = argparse.ArgumentParser("Run the full adherence-confirmation pipeline")
    p.add_argument("--video", type=str, required=True)
    p.add_argument("--patient_id", type=str, required=True)
    p.add_argument("--face_gallery", type=str, required=True)
    p.add_argument("--pill_gallery_csv", type=str, required=True)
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
                   help="Use the validated 3-model ensemble instead of a single ingestion "
                        "model (default) — see module docstring for why this isn't the "
                        "default yet despite winning on the benchmark test set")
    p.add_argument("--ingestion_url", type=str, default="http://localhost:8022",
                   help="Single-model only (default)")
    p.add_argument("--stgcnpp_url", type=str, default="http://localhost:8021",
                   help="Ensemble only")
    p.add_argument("--agcn2s_url", type=str, default="http://localhost:8022",
                   help="Ensemble only")
    p.add_argument("--posec3d_url", type=str, default="http://localhost:8023",
                   help="Ensemble only")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    retina_detector = RetinaFaceDetector(service_url=args.retina_url)
    pill_detector = PillDetectorClient(service_url=args.pill_url)
    face_verification_pipeline = FaceVerificationPipeline(
        retina_detector, ArcFaceRecognizer(service_url=args.arcface_url),
    )
    pill_embedder = Embedder(model_name=args.pill_model, gallery_csv=args.pill_gallery_csv)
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

    pipeline = AdherencePipeline(
        retina_detector, pill_detector,
        face_verification_pipeline, args.face_gallery,
        pill_embedder, ingestion_client,
        face_match_threshold=args.face_match_threshold,
        pill_match_threshold=args.pill_match_threshold,
        frame_stride=args.stride,
    )

    result = pipeline.run(args.video, expected_patient_id=args.patient_id)

    printable = json.loads(json.dumps(result, default=str))
    printable.get("ingestion", {}).pop("frame_scores", None)

    print(f"\nVideo: {args.video}  (patient_id={args.patient_id})\n")
    print(json.dumps(printable, indent=2))
    print(f"\nADHERENCE CONFIRMED: {result['adherence_confirmed']}\n")


if __name__ == "__main__":
    main()
