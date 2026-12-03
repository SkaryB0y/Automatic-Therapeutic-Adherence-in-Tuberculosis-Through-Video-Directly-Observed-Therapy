"""
scripts/adherence_confirmation/export_detection_examples.py

Exports still images of pill detections from the real VDOT clips, for
presentation slides. For each clip it runs the same pill-detection path the
pipeline uses (wrist ROI + tiled detection) on sampled frames, keeps the
frame with the most confident pill box, then picks, per distance group:

  * success examples - clips with the highest best-detection confidence
  * failure examples - clips where a pill IS visible (per the results CSV's
                       "Medication Visible" column) but the detector was
                       least confident or found nothing

Each example is written as a full annotated frame, a tight pill crop, and a
row in examples_summary.csv. Faces can be blurred (--blur_faces) before
anything is saved, so the images are safe to put in a public deck.

Intended to run inside arcface_service's container (same as
annotate_detections.py): it has cv2/PIL/requests and the src/ tree, and
reaches the sibling services by name.

Usage:
    docker compose run --rm arcface_service python scripts/adherence_confirmation/export_detection_examples.py \\
        --video_root /workspace/data/adherence_confirmation/vdot_v7/videos \\
        --results_csv /workspace/data/adherence_confirmation/vdot_v7/results_summary.csv \\
        --output_dir /workspace/data/adherence_confirmation/detection_examples \\
        --pill_url http://yolo26_pill_service:8010 \\
        --landmark_url http://ingestion_landmark_service:8020 \\
        --retina_url http://retinaface:8001 \\
        --blur_faces

The container doesn't mount experiments/, so copy
experiments/adherence_confirmation/vdot_v7/results_summary.csv under data/
first (or omit --results_csv, in which case clips are filtered only by the
distance code in the filename and failures are simply the least confident
clips).

Quick test on one patient:
    ... --patients P01 --distances Close --n_success 2 --n_failure 2
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from adherence_confirmation.detection.landmark_tracker import LandmarkTracker
from adherence_confirmation.detection.tiled_pill_detector import detect_tiled
from adherence_confirmation.detection.wrist_roi import WristROITracker
from common.utils.video_rotation import apply_rotation, get_rotation_degrees
from face_recognition.detectors.retina_face import RetinaFaceDetector
from medication_classification.inference.detector_client import PillDetectorClient

DISTANCE_CODES = {"CL": "Close", "MD": "Medium", "LG": "Long"}
PILL_COLOR = (0, 128, 255)  # BGR orange, matches annotate_video.py


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Export pill-detection example images from VDOT clips")
    p.add_argument("--video_root", required=True, help="Directory with <patient>/*.mp4")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--results_csv", default=None,
                   help="results_summary.csv (adds Clip Type / Medication Visible filtering)")
    p.add_argument("--patients", nargs="*", default=None, help="e.g. P01 P02 (default: all)")
    p.add_argument("--distances", nargs="*", default=["Close", "Medium", "Long"],
                   choices=list(DISTANCE_CODES.values()))
    p.add_argument("--clip_types", nargs="*", default=["Positive", "Ambiguous"],
                   help="Clip Type values to consider (needs --results_csv). "
                        "Negative clips have no target pill, so they are excluded by default.")
    p.add_argument("--n_success", type=int, default=3, help="Success examples per distance")
    p.add_argument("--n_failure", type=int, default=2, help="Failure examples per distance")
    p.add_argument("--per_patient_cap", type=int, default=1,
                   help="Max examples per patient within one distance/category, for variety")
    p.add_argument("--stride", type=int, default=15,
                   help="Run detection every Nth frame (higher = faster, may miss the best frame)")
    p.add_argument("--max_clips_per_distance", type=int, default=None,
                   help="Cap clips scanned per distance (quick runs)")
    p.add_argument("--pill_conf_threshold", type=float, default=0.25,
                   help="Minimum confidence for a box to count as a detection")
    p.add_argument("--tile_size", type=int, default=384)
    p.add_argument("--tile_overlap", type=float, default=0.2)
    p.add_argument("--no_wrist_roi", action="store_true")
    p.add_argument("--crop_pad", type=float, default=1.0,
                   help="Pill crop padding as a multiple of the box size (0 = tight crop)")
    p.add_argument("--blur_faces", action="store_true",
                   help="Gaussian-blur detected faces in saved images (needs --retina_url service)")
    p.add_argument("--retina_url", default=None)
    p.add_argument("--pill_url", default="http://localhost:8010")
    p.add_argument("--landmark_url", default="http://localhost:8020")
    return p.parse_args()


def load_metadata(csv_path: str | None) -> dict:
    """recording_id -> row dict. Empty if no CSV given."""
    if not csv_path:
        return {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return {row["recording_id"]: row for row in csv.DictReader(f)}


def distance_from_name(stem: str) -> str | None:
    parts = stem.split("_")
    return DISTANCE_CODES.get(parts[2]) if len(parts) >= 3 else None


def collect_clips(args, meta: dict) -> list[dict]:
    clips = []
    for path in sorted(Path(args.video_root).glob("*/*.mp4")):
        patient, stem = path.parent.name, path.stem
        if args.patients and patient not in args.patients:
            continue
        row = meta.get(stem)
        distance = row["Distance"] if row else distance_from_name(stem)
        if distance not in args.distances:
            continue
        if row and row["Clip Type"] not in args.clip_types:
            continue
        clips.append({
            "path": path, "patient": patient, "recording_id": stem, "distance": distance,
            "clip_type": row["Clip Type"] if row else "",
            "pill_visible": (row["Medication Visible"] == "Yes") if row else True,
        })
    return clips


def blur_faces(frame_bgr: np.ndarray, retina) -> np.ndarray:
    """Blur the face region, if one is detected. Returns a new frame."""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    _, status, _, bbox = retina.detect_and_align_boxed(img)
    out = frame_bgr.copy()
    if status == "ok" and bbox is not None:
        h, w = out.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in bbox)
        pad = int(0.15 * max(x2 - x1, y2 - y1))
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        if x2 > x1 and y2 > y1:
            k = max(31, ((x2 - x1) // 2) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def draw_box(frame_bgr: np.ndarray, bbox, confidence: float) -> None:
    """Draw a pill box + label, scaled to the frame so it stays legible on a slide."""
    scale = max(frame_bgr.shape[:2]) / 1000.0
    thick = max(2, int(round(3 * scale)))
    font = 0.9 * max(scale, 0.8)
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), PILL_COLOR, thick)
    label = f"pill {confidence:.2f}"
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
    top = max(0, y1 - th - base - 4)
    cv2.rectangle(frame_bgr, (x1, top), (x1 + tw + 6, top + th + base + 4), PILL_COLOR, -1)
    cv2.putText(frame_bgr, label, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                font, (255, 255, 255), thick, cv2.LINE_AA)


def scan_clip(clip: dict, pill, args) -> dict:
    """Return the best-confidence frame of a clip (or best=None if nothing detected)."""
    path = clip["path"]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {**clip, "best_conf": 0.0, "best": None, "error": "cannot open video"}
    rotation = get_rotation_degrees(path)

    tracker = None
    if not args.no_wrist_roi:
        tracker = WristROITracker(landmark_tracker=LandmarkTracker(path, args.landmark_url))

    best = None  # (conf, frame_idx, frame_bgr, boxes)
    n_with_pill = n_sampled = 0
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % args.stride == 0:
                frame = apply_rotation(frame, rotation)
                n_sampled += 1
                roi = tracker.get_roi(idx) if tracker is not None else None
                boxes = [b for b in detect_tiled(frame, pill, tile_size=args.tile_size,
                                                 overlap=args.tile_overlap, roi=roi)
                         if b["confidence"] >= args.pill_conf_threshold]
                if boxes:
                    n_with_pill += 1
                    conf = max(b["confidence"] for b in boxes)
                    if best is None or conf > best[0]:
                        best = (conf, idx, frame.copy(), boxes)
            idx += 1
    finally:
        cap.release()

    return {**clip, "best_conf": best[0] if best else 0.0, "best": best,
            "frames_sampled": n_sampled, "frames_with_pill": n_with_pill, "error": ""}


def pick(results: list[dict], n: int, cap: int, reverse: bool) -> list[dict]:
    """Take the top-n by confidence (reverse=True) or lowest (False), with a per-patient cap."""
    chosen, per_patient = [], defaultdict(int)
    for r in sorted(results, key=lambda r: r["best_conf"], reverse=reverse):
        if per_patient[r["patient"]] >= cap:
            continue
        chosen.append(r)
        per_patient[r["patient"]] += 1
        if len(chosen) == n:
            break
    return chosen


def save_example(r: dict, category: str, rank: int, out_dir: Path, retina, args) -> dict:
    row = {"distance": r["distance"], "category": category, "patient": r["patient"],
           "recording_id": r["recording_id"], "clip_type": r["clip_type"],
           "best_conf": round(r["best_conf"], 4), "frame_idx": "", "image": "", "crop": ""}
    folder = out_dir / r["distance"] / category
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{rank:02d}_{r['recording_id']}"

    if r["best"] is None:
        # Failure with zero detections: save the middle frame as the "missed" example.
        cap = cv2.VideoCapture(str(r["path"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return row
        frame = apply_rotation(frame, get_rotation_degrees(r["path"]))
        boxes, row["frame_idx"] = [], "middle"
    else:
        _, idx, frame, boxes = r["best"]
        row["frame_idx"] = idx

    # Crops come from the unblurred frame (a pill crop can contain a face if it
    # is padded wide) - so blur first, then crop and draw from the safe copy.
    safe = blur_faces(frame, retina) if (args.blur_faces and retina) else frame.copy()

    annotated = safe.copy()
    for b in boxes:
        draw_box(annotated, b["bbox"], b["confidence"])
    img_path = folder / f"{stem}.jpg"
    cv2.imwrite(str(img_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
    row["image"] = str(img_path)

    if boxes:
        top = max(boxes, key=lambda b: b["confidence"])
        x1, y1, x2, y2 = top["bbox"]
        pw, ph = (x2 - x1) * args.crop_pad, (y2 - y1) * args.crop_pad
        h, w = safe.shape[:2]
        cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        cx2, cy2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
        crop = safe[cy1:cy2, cx1:cx2].copy()
        draw_box(crop, [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], top["confidence"])
        crop_path = folder / f"{stem}_crop.jpg"
        cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        row["crop"] = str(crop_path)
    return row


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(args.results_csv)
    clips = collect_clips(args, meta)
    if not clips:
        raise SystemExit("No clips matched the filters.")

    pill = PillDetectorClient(service_url=args.pill_url)
    retina = RetinaFaceDetector(service_url=args.retina_url) if args.blur_faces else None

    rows = []
    for distance in args.distances:
        group = [c for c in clips if c["distance"] == distance]
        if args.max_clips_per_distance:
            group = group[:args.max_clips_per_distance]
        print(f"\n== {distance}: scanning {len(group)} clips (stride {args.stride}) ==")

        results = []
        for i, clip in enumerate(group, 1):
            r = scan_clip(clip, pill, args)
            results.append(r)
            print(f"  [{i}/{len(group)}] {clip['recording_id']}: best_conf={r['best_conf']:.3f}"
                  f"  ({r.get('frames_with_pill', 0)}/{r.get('frames_sampled', 0)} frames with pill)")

        successes = pick([r for r in results if r["best"] is not None],
                         args.n_success, args.per_patient_cap, reverse=True)
        # Failures only make sense where a pill is actually visible.
        failures = pick([r for r in results if r["pill_visible"]],
                        args.n_failure, args.per_patient_cap, reverse=False)

        for rank, r in enumerate(successes, 1):
            rows.append(save_example(r, "success", rank, out_dir, retina, args))
        for rank, r in enumerate(failures, 1):
            rows.append(save_example(r, "failure", rank, out_dir, retina, args))

    summary = out_dir / "examples_summary.csv"
    with open(summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} examples to {out_dir}\nSummary: {summary}")


if __name__ == "__main__":
    main()
