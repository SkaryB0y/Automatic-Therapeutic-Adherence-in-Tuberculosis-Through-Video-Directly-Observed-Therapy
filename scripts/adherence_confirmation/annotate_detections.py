"""
scripts/adherence_confirmation/annotate_detections.py

Diagnostic CLI: draws face + pill bounding boxes on every sampled frame of a
video and writes an annotated output video for visual QA. Unlike
select_frames.py (which picks a single best frame for the production
pipeline), this densely annotates the whole clip so a human can watch
detection quality across time.

Intended to run inside arcface_service's container (image tese-insightface),
which already has torch+cv2+PIL+requests and the full src/ tree mounted —
no new dependencies needed. Reaches sibling containers by service name
(default compose network), not localhost.

Usage:
    docker compose run --rm arcface_service python scripts/adherence_confirmation/annotate_detections.py \\
        --video "/workspace/data/adherence_confirmation/videos/C001.mp4" \\
        --output "/workspace/data/adherence_confirmation/annotated/C001_annotated.mp4" \\
        --retina_url http://retinaface:8001 \\
        --pill_url http://yolo26_pill_service:8010 \\
        --landmark_url http://ingestion_landmark_service:8020
"""

from __future__ import annotations

import argparse

from face_recognition.detectors.retina_face import RetinaFaceDetector
from medication_classification.inference.detector_client import PillDetectorClient
from adherence_confirmation.diagnostics.annotate_video import annotate_video


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Annotate a video with face/pill detection boxes")
    p.add_argument("--video", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--stride", type=int, default=1,
                   help="Run detectors every Nth frame (default 1 = every frame)")
    p.add_argument("--face_conf_threshold", type=float, default=0.0)
    p.add_argument("--pill_conf_threshold", type=float, default=0.0)
    p.add_argument("--no_tiling", action="store_true",
                   help="Disable tiled pill detection, fall back to a single whole-frame call")
    p.add_argument("--tile_size", type=int, default=384)
    p.add_argument("--tile_overlap", type=float, default=0.2)
    p.add_argument("--no_wrist_roi", action="store_true",
                   help="Disable the wrist-relative ROI restriction, scan the whole frame "
                        "wherever tiling would otherwise run (only applies when tiling is on)")
    p.add_argument("--no_draw_roi", action="store_true",
                   help="Don't draw the wrist ROI box itself on the output video")
    p.add_argument("--roi_radius_scale", type=float, default=None,
                   help="Wrist ROI half-width/height as a multiple of shoulder width "
                        "(default: WristROITracker's own default)")
    p.add_argument("--no_skeleton", action="store_true",
                   help="Don't draw the 27-node MediaPipe skeleton graph the ingestion "
                        "models train on")
    p.add_argument("--skeleton_conf_threshold", type=float, default=0.0,
                   help="Minimum per-landmark confidence to draw a joint/edge")
    p.add_argument("--landmark_conf_threshold", type=float, default=0.15,
                   help="Confidence threshold passed to ingestion_landmark_service "
                        "(shared by the wrist ROI and the skeleton overlay)")
    p.add_argument("--retina_url", type=str, default=None,
                   help="RetinaFace service URL (default RETINAFACE_SERVICE_URL "
                        "env var or http://localhost:8001)")
    p.add_argument("--pill_url", type=str, default="http://localhost:8010",
                   help="Pill detector service URL (yolo26_pill_service or "
                        "rt_detr_pill_service)")
    p.add_argument("--landmark_url", type=str, default="http://localhost:8020",
                   help="ingestion_landmark_service URL, used for the wrist ROI")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    retina = RetinaFaceDetector(service_url=args.retina_url)
    pill   = PillDetectorClient(service_url=args.pill_url)

    print(f"\nVideo: {args.video}  ->  {args.output}  (stride={args.stride})\n")

    stats = annotate_video(
        args.video,
        args.output,
        retina,
        pill,
        stride=args.stride,
        face_conf_threshold=args.face_conf_threshold,
        pill_conf_threshold=args.pill_conf_threshold,
        use_tiled_pill_detection=not args.no_tiling,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        use_wrist_roi=not args.no_wrist_roi,
        landmark_url=args.landmark_url,
        draw_roi=not args.no_draw_roi,
        roi_radius_scale=args.roi_radius_scale,
        draw_skeleton_graph=not args.no_skeleton,
        skeleton_conf_threshold=args.skeleton_conf_threshold,
        landmark_conf_threshold=args.landmark_conf_threshold,
    )

    print(f"frames_total:      {stats['frames_total']}")
    print(f"frames_sampled:    {stats['frames_sampled']}")
    print(f"frames_with_face:  {stats['frames_with_face']}")
    print(f"frames_with_pill:  {stats['frames_with_pill']}")
    print()


if __name__ == "__main__":
    main()
