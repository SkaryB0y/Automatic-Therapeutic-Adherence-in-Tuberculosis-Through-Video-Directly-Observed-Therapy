"""
scripts/adherence_confirmation/select_frames.py

Verification CLI for the sparse-sampled, confidence-ranked frame selection
stage: given a video, samples frames, runs the cheap detector (RetinaFace /
YOLOv26) on each, and reports the single best frame per leg — the one that
would actually get the expensive embedding call in the full pipeline.

Intended to run inside arcface_service's container (image tese-insightface),
which already has torch+cv2+PIL+requests and the full src/ tree mounted —
no new dependencies needed. Reaches sibling containers by service name
(default compose network), not localhost.

Usage:
    docker compose run --rm arcface_service python scripts/adherence_confirmation/select_frames.py \\
        --video "/workspace/data/adherence_confirmation/videos/002_1.mp4" \\
        --retina_url http://retinaface:8001 \\
        --pill_url http://yolo26_pill_service:8010
"""

from __future__ import annotations

import argparse

from face_recognition.detectors.retina_face import RetinaFaceDetector
from medication_classification.inference.detector_client import PillDetectorClient
from adherence_confirmation.selection.frame_selection import (
    select_best_face_frame, select_best_pill_crop,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Verify sparse-sampled frame selection")
    p.add_argument("--video", type=str, required=True)
    p.add_argument("--stride", type=int, default=5,
                   help="Sample every Nth frame (default 5)")
    p.add_argument("--retina_url", type=str, default=None,
                   help="RetinaFace service URL (default RETINAFACE_SERVICE_URL "
                        "env var or http://localhost:8001)")
    p.add_argument("--pill_url", type=str, default="http://localhost:8010",
                   help="Pill detector service URL (yolo26_pill_service or "
                        "rt_detr_pill_service)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    retina = RetinaFaceDetector(service_url=args.retina_url)
    pill   = PillDetectorClient(service_url=args.pill_url)

    print(f"\nVideo: {args.video}  (stride={args.stride})\n")

    face_result = select_best_face_frame(args.video, retina, stride=args.stride)
    if face_result is None:
        print("Face:  no frame yielded a successful detection.")
    else:
        print(f"Face:  frame_idx={face_result['frame_idx']}  "
              f"det_score={face_result['det_score']:.4f}  "
              f"tensor_shape={tuple(face_result['face_tensor'].shape)}")

    pill_result = select_best_pill_crop(args.video, pill, stride=args.stride)
    if pill_result is None:
        print("Pill:  no frame yielded a detection.")
        if pill.get_last_error():
            print(f"       last error: {pill.get_last_error()}")
    else:
        print(f"Pill:  frame_idx={pill_result['frame_idx']}  "
              f"confidence={pill_result['confidence']:.4f}  "
              f"bbox={pill_result['bbox']}  "
              f"crop_shape={pill_result['crop'].shape}")

    print()


if __name__ == "__main__":
    main()
