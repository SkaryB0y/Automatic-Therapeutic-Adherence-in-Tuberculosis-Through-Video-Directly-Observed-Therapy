"""
scripts/adherence_confirmation/run_pipeline_thirds_experiment.py

Experiment: instead of each leg scanning the whole clip, restrict each leg
to a fixed third of the clip's timeline — identity to the first third,
medication to the middle third, ingestion to the last third — and see how
that affects each leg's (and overall) accuracy compared to the existing
full-clip baseline (results_summary_v3.csv).

Identity/medication restriction reuses select_best_face_frame()/
select_pill_candidates()'s new start_frame/end_frame parameters (frame
sampling only scans the given sub-range). Ingestion restriction can't use
the same mechanism — the ingestion leg doesn't do frame sampling, it needs
a landmark *sequence* — so this extracts landmarks for the whole clip via
the existing /extract call (unchanged), then truncates the returned
landmark array to the last third of frames before sending it to /classify.
Short clips can end up with very few last-third frames (well under the
144-frame window sliding_window_classify() expects) — that's a real
limitation of forcing a third-split onto clips as short as ~37 frames, not
a bug; flagged in the results rather than special-cased away.

Prints the same "===VIDEO===" + JSON + "ADHERENCE CONFIRMED" format
parse_vdot_results.py expects, so no downstream changes needed — plus a
"thirds": {...} block recording the actual frame-range boundaries used per
clip, for auditability.

Usage:
    docker compose run --rm mobilenetv4_service python scripts/adherence_confirmation/run_pipeline_thirds_experiment.py \\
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

import cv2
import requests

from face_recognition.detectors.retina_face import RetinaFaceDetector
from face_recognition.recognizers.arcface import ArcFaceRecognizer
from face_recognition.pipelines.verification import FaceVerificationPipeline
from medication_classification.inference.detector_client import PillDetectorClient
from medication_classification.inference.embedder import Embedder
from adherence_confirmation.enrollment.face_patient_gallery import (
    DEFAULT_MATCH_THRESHOLD, PatientGallery,
)
from adherence_confirmation.pipeline.adherence_pipeline import DEFAULT_PILL_MATCH_THRESHOLD
from adherence_confirmation.selection.frame_selection import (
    select_best_face_frame, select_pill_candidates,
)
from adherence_confirmation.video.frame_sampling import read_frame_at


def _extract_landmarks(landmark_url: str, video_path: str | Path, timeout: float) -> dict:
    with open(video_path, "rb") as f:
        response = requests.post(f"{landmark_url}/extract", files={"video": f}, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _video_frame_count(video_path: str | Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def run_thirds_pipeline(
    video_path: str | Path,
    expected_patient_id: str,
    retina_detector,
    pill_detector,
    face_gallery: PatientGallery,
    pill_embedder,
    landmark_url: str,
    ingestion_url: str,
    face_match_threshold: float,
    pill_match_threshold: float,
    stride: int = 5,
    timeout: float = 60.0,
) -> dict:
    total_frames = _video_frame_count(video_path)
    third = total_frames // 3
    first_range = (0, third)
    second_range = (third, 2 * third)
    last_range = (2 * third, total_frames)

    # ── Identity: first third ──────────────────────────────────────────────
    identity = {"checked": False, "match": False, "patient_id": None, "score": None}
    face = select_best_face_frame(
        video_path, retina_detector, stride=stride,
        start_frame=first_range[0], end_frame=first_range[1],
    )
    if face is not None:
        raw_frame = read_frame_at(video_path, face["frame_idx"])
        matches = face_gallery.identify(raw_frame, top_k=1)
        if matches:
            top = matches[0]
            identity["checked"] = True
            identity["patient_id"] = top["patient_id"]
            identity["score"] = top["score"]
            identity["match"] = top["match"] and top["patient_id"] == expected_patient_id

    # ── Medication: second third ───────────────────────────────────────────
    medication = {"checked": False, "match": False, "score": None, "label": None}
    candidates = select_pill_candidates(
        video_path, pill_detector, stride=stride, landmark_url=landmark_url,
        start_frame=second_range[0], end_frame=second_range[1],
    )
    best = None
    for candidate in candidates:
        retrieved = pill_embedder.retrieve(candidate["crop"], top_k=1)
        if not retrieved:
            continue
        top = retrieved[0]
        if best is None or top["score"] > best["score"]:
            best = top
    if best is not None:
        medication["checked"] = True
        medication["score"] = best["score"]
        medication["label"] = best["ndc"]
        medication["match"] = best["score"] >= pill_match_threshold

    # ── Ingestion: last third ──────────────────────────────────────────────
    try:
        landmark_payload = _extract_landmarks(landmark_url, video_path, timeout)
    except (requests.RequestException, OSError) as exc:
        landmark_payload = {"status": "error", "error": str(exc)}

    if landmark_payload.get("status") != "ok":
        ingestion = {"status": "error", "error": f"landmark_extraction_failed: {landmark_payload}"}
    else:
        full_landmarks = landmark_payload["landmarks"]
        last_third_landmarks = full_landmarks[last_range[0]:last_range[1]]
        if not last_third_landmarks:
            ingestion = {"status": "error", "error": "empty_last_third"}
        else:
            try:
                resp = requests.post(
                    f"{ingestion_url}/classify",
                    json={"landmarks": last_third_landmarks, "video_name": Path(video_path).name},
                    timeout=timeout,
                )
                resp.raise_for_status()
                ingestion = resp.json()
                ingestion.pop("frame_scores", None)
            except requests.RequestException as exc:
                ingestion = {"status": "error", "error": f"classify_failed: {exc}"}

    adherence_confirmed = (
        identity["match"] and medication["match"] and bool(ingestion.get("ingestion_detected", False))
    )

    return {
        "identity": identity,
        "medication": medication,
        "ingestion": ingestion,
        "adherence_confirmed": adherence_confirmed,
        "total_frames": total_frames,
        "thirds": {"first": first_range, "second": second_range, "last": last_range},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Thirds-restricted adherence pipeline experiment")
    p.add_argument("--video_root", type=str, required=True)
    p.add_argument("--face_gallery", type=str, required=True)
    p.add_argument("--pill_gallery_dir", type=str, required=True)
    p.add_argument("--pill_model", type=str, default="mobilenetv4",
                   choices=["efficientnetv2", "mobilenetv4", "swin"])
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--face_match_threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    p.add_argument("--pill_match_threshold", type=float, default=DEFAULT_PILL_MATCH_THRESHOLD)
    p.add_argument("--retina_url", type=str, default=None)
    p.add_argument("--arcface_url", type=str, default="http://localhost:8004")
    p.add_argument("--pill_url", type=str, default="http://localhost:8010")
    p.add_argument("--landmark_url", type=str, default="http://localhost:8020")
    p.add_argument("--ingestion_url", type=str, default="http://localhost:8022")
    p.add_argument("--patients", type=str, nargs="*", default=None)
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
    face_gallery = PatientGallery.load(
        args.face_gallery, face_verification_pipeline, threshold=args.face_match_threshold,
    )

    patient_dirs = sorted(d for d in video_root.iterdir() if d.is_dir())
    if args.patients:
        wanted = set(args.patients)
        patient_dirs = [d for d in patient_dirs if d.name in wanted]

    n_done, n_error = 0, 0
    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        gallery_csv = pill_gallery_dir / f"gallery_patient_{patient_id}.csv"
        if not gallery_csv.exists():
            print(f"  [skip patient] {patient_id}: no pill gallery at {gallery_csv}")
            continue

        pill_embedder = Embedder(model_name=args.pill_model, gallery_csv=str(gallery_csv))

        for video_path in sorted(patient_dir.glob("*.mp4")):
            stem = video_path.stem
            parts = stem.split("_")
            clip_token = parts[1] if len(parts) > 1 else stem

            print(f"===VIDEO=== {patient_id}/{clip_token} file={stem}")
            try:
                result = run_thirds_pipeline(
                    str(video_path), patient_id,
                    retina_detector, pill_detector, face_gallery, pill_embedder,
                    args.landmark_url, args.ingestion_url,
                    args.face_match_threshold, args.pill_match_threshold,
                    stride=args.stride,
                )
                printable = json.loads(json.dumps(result, default=str))
                print(json.dumps(printable, indent=2))
                print(f"\nADHERENCE CONFIRMED: {result['adherence_confirmed']}\n")
                n_done += 1
            except Exception:
                print(traceback.format_exc())
                n_error += 1

    print(f"\n===ALL_DONE=== {n_done} ok, {n_error} errors")


if __name__ == "__main__":
    main()
