"""
scripts/ingestion_classification/visualize_skeleton.py

Three-panel skeleton visualization built from MediaPipe Holistic landmarks.

For each frame of the input video the script produces a horizontal composite:
  Panel 1  Original video frame (with optional frame-number / class label)
  Panel 2  Skeleton on a dark canvas, drawn from normalized shoulder-centred
           coordinates: cx = canvas_size/2 + norm_x * (canvas_size/4)
  Panel 3  Skeleton overlaid on the original frame, using raw pixel coordinates
           returned by the /extract_with_pixels endpoint (no coordinate transform)

All three panels are scaled to the same height (--canvas_size, default 512)
before being concatenated horizontally.

Confidence filtering: landmarks with confidence < 0.3 are skipped entirely
(neither the edge leading to that landmark nor its joint circle is drawn).
This is consistent with the 0.3 threshold used during training data extraction.

Usage
-----
  # basic
  python scripts/ingestion_classification/visualize_skeleton.py \\
      --video data/sample_clips/S001C001P001R001A001_rgb.avi

  # labelled for thesis inspection
  python scripts/ingestion_classification/visualize_skeleton.py \\
      --video data/sample_clips/S001C001P001R001A001_rgb.avi \\
      --label_frames --prediction_label eating

  # custom canvas size and explicit output path
  python scripts/ingestion_classification/visualize_skeleton.py \\
      --video clip.avi --canvas_size 640 --output out/viz.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import requests
except ImportError:
    print("Install requests:  pip install requests")
    sys.exit(1)

# ── Constants ──────────────────────────────────────────────────────────────────

SERVICE_URL    = "http://localhost:8020"
CONF_THRESHOLD = 0.3   # mirrors landmark_extractor.py CONF_THRESHOLD

# ── Skeleton color palette (BGR) ───────────────────────────────────────────────

_C_HEAD  = (50,  200, 255)   # amber / orange
_C_BODY  = (220, 220, 220)   # off-white
_C_MOUTH = (0,   130, 255)   # vivid orange
_C_LHAND = (255, 200, 60)    # sky blue
_C_RHAND = (50,  50,  230)   # red

# Edge list: (landmark_i, landmark_j, bgr_color)
# Index layout (23 landmarks):
#   0-4  : nose, L-eye, R-eye, L-ear, R-ear        (Pose face)
#   5-8  : L-shoulder, R-shoulder, L-elbow, R-elbow (Pose arms)
#   9-12 : upper-lip, lower-lip, L-corner, R-corner (FaceMesh mouth)
#   13-17: L-thumb tip … L-pinky tip               (left hand)
#   18-22: R-thumb tip … R-pinky tip               (right hand)
SKELETON_EDGES: list[tuple[int, int, tuple[int, int, int]]] = [
    # Head: nose – eyes – ears
    (0, 1, _C_HEAD), (0, 2, _C_HEAD), (1, 3, _C_HEAD), (2, 4, _C_HEAD),
    # Torso: nose – shoulders, shoulder – shoulder
    (0, 5, _C_BODY), (0, 6, _C_BODY), (5, 6, _C_BODY),
    # Arms: shoulder – elbow
    (5, 7, _C_BODY), (6, 8, _C_BODY),
    # Mouth quad
    (9, 10, _C_MOUTH), (10, 11, _C_MOUTH), (11, 12, _C_MOUTH), (12, 9, _C_MOUTH),
    # Left hand: elbow → 5 fingertips
    (7, 13, _C_LHAND), (7, 14, _C_LHAND), (7, 15, _C_LHAND),
    (7, 16, _C_LHAND), (7, 17, _C_LHAND),
    # Right hand: elbow → 5 fingertips
    (8, 18, _C_RHAND), (8, 19, _C_RHAND), (8, 20, _C_RHAND),
    (8, 21, _C_RHAND), (8, 22, _C_RHAND),
]

# Per-joint color (index 0–22)
_JOINT_COLORS: list[tuple[int, int, int]] = (
    [_C_HEAD]  * 5 +    # 0-4   nose, eyes, ears
    [_C_BODY]  * 4 +    # 5-8   shoulders, elbows
    [_C_MOUTH] * 4 +    # 9-12  mouth
    [_C_LHAND] * 5 +    # 13-17 left hand tips
    [_C_RHAND] * 5      # 18-22 right hand tips
)

_CANVAS_BG   = (25, 25, 25)     # near-black background for Panel 2
_LABEL_COLOR = (255, 255, 255)  # white text on Panel 1
_LABEL_BG    = (0, 0, 0)        # black backing rectangle behind text


# ── Service helpers ────────────────────────────────────────────────────────────

def check_health(url: str) -> bool:
    try:
        r = requests.get(f"{url}/health", timeout=5)
        r.raise_for_status()
        print(f"[health] {r.json()}")
        return True
    except Exception as exc:
        print(f"Service not reachable at {url}: {exc}")
        return False


def call_extract_with_pixels(
    video_path: Path, service_url: str, timeout: int
) -> dict | None:
    """POST video to /extract_with_pixels; returns parsed JSON dict or None."""
    try:
        with video_path.open("rb") as f:
            r = requests.post(
                f"{service_url}/extract_with_pixels",
                files={"video": (video_path.name, f)},
                timeout=timeout,
            )
    except requests.exceptions.Timeout:
        print(f"  TIMEOUT after {timeout}s")
        return None
    except Exception as exc:
        print(f"  REQUEST ERROR: {exc}")
        return None

    if r.status_code != 200:
        print(f"  HTTP {r.status_code}: {r.text[:200]}")
        return None

    return r.json()


# ── Drawing ────────────────────────────────────────────────────────────────────

def draw_skeleton(
    img:       np.ndarray,
    coords:    np.ndarray,  # (23, 2) already in img's pixel space
    conf:      np.ndarray,  # (23,)  confidence from the normalized array
    thickness: int = 2,
    radius:    int = 4,
) -> None:
    """Draw skeleton on img in-place; skips landmarks below CONF_THRESHOLD."""
    for i, j, color in SKELETON_EDGES:
        if conf[i] < CONF_THRESHOLD or conf[j] < CONF_THRESHOLD:
            continue
        p1 = (int(round(coords[i, 0])), int(round(coords[i, 1])))
        p2 = (int(round(coords[j, 0])), int(round(coords[j, 1])))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)

    for idx in range(23):
        if conf[idx] < CONF_THRESHOLD:
            continue
        pt = (int(round(coords[idx, 0])), int(round(coords[idx, 1])))
        cv2.circle(img, pt, radius,     _JOINT_COLORS[idx], -1, cv2.LINE_AA)
        cv2.circle(img, pt, radius + 1, (0, 0, 0),           1, cv2.LINE_AA)


def norm_to_canvas(norm_xy: np.ndarray, canvas_size: int) -> np.ndarray:
    """Map shoulder-centred normalized coords → canvas pixel coords."""
    cx    = canvas_size / 2.0
    cy    = canvas_size / 2.0
    scale = canvas_size / 4.0
    out   = np.empty_like(norm_xy)
    out[:, 0] = cx + norm_xy[:, 0] * scale
    out[:, 1] = cy + norm_xy[:, 1] * scale
    return out


def add_text_label(img: np.ndarray, frame_idx: int, label: str | None) -> None:
    """Overlay frame index and optional class label in the top-left of img."""
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thick = 1
    pad   = 6
    y     = pad
    lines = [f"frame {frame_idx}"]
    if label:
        lines.append(label.upper())
    for line in lines:
        (tw, th), baseline = cv2.getTextSize(line, font, scale, thick)
        cv2.rectangle(
            img,
            (pad, y),
            (pad + tw + 4, y + th + baseline + 4),
            _LABEL_BG, -1,
        )
        cv2.putText(
            img, line,
            (pad + 2, y + th + 2),
            font, scale, _LABEL_COLOR, thick, cv2.LINE_AA,
        )
        y += th + baseline + pad + 4


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Three-panel skeleton visualization from a video file"
    )
    p.add_argument(
        "--video", type=Path, required=True,
        help="Input video file (.avi / .mp4)",
    )
    p.add_argument(
        "--output", type=Path, default=None,
        help="Explicit output .mp4 path (overrides --output_dir)",
    )
    p.add_argument(
        "--output_dir", type=Path, default=None,
        help="Directory to write <stem>_skeleton_viz.mp4 into "
             "(default: same directory as --video)",
    )
    p.add_argument(
        "--service_url", type=str, default=SERVICE_URL,
        help=f"MediaPipe service base URL (default: {SERVICE_URL})",
    )
    p.add_argument(
        "--canvas_size", type=int, default=512,
        help="Panel height in pixels — all three panels share this height (default: 512)",
    )
    p.add_argument(
        "--timeout", type=int, default=300,
        help="HTTP request timeout in seconds (default: 300)",
    )
    p.add_argument(
        "--label_frames", action="store_true",
        help="Draw frame number (and --prediction_label if provided) on Panel 1",
    )
    p.add_argument(
        "--prediction_label", type=str, default=None,
        help="Class label text for --label_frames (e.g. 'eating', 'background')",
    )
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    video_path = args.video.resolve()
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        sys.exit(1)

    if args.output is not None:
        out_path = args.output.resolve()
    elif args.output_dir is not None:
        out_path = args.output_dir.resolve() / f"{video_path.stem}_skeleton_viz.mp4"
    else:
        out_path = video_path.parent / f"{video_path.stem}_skeleton_viz.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Health check ──────────────────────────────────────────────────────────
    if not check_health(args.service_url):
        print("\nStart the landmark service first:")
        print("  docker compose up ingestion_landmark_service")
        sys.exit(1)

    # ── Service call ──────────────────────────────────────────────────────────
    print(f"\nSending {video_path.name} → {args.service_url}/extract_with_pixels ...")
    t_req = time.time()
    data  = call_extract_with_pixels(video_path, args.service_url, args.timeout)
    if data is None:
        sys.exit(1)
    elapsed_svc = time.time() - t_req
    print(
        f"  {data['num_frames']} frames  "
        f"valid {data['valid_frame_ratio']:.1%}  "
        f"inference {data['inference_ms']:.0f} ms  "
        f"(total request {elapsed_svc:.1f}s)"
    )

    norm_arr  = np.array(data["landmarks_normalized"], dtype=np.float32)  # (T,23,3)
    pixel_arr = np.array(data["landmarks_pixels"],     dtype=np.float32)  # (T,23,2)
    svc_T     = norm_arr.shape[0]

    if svc_T == 0:
        print("Service returned 0 frames — nothing to render.")
        sys.exit(0)

    # ── Open local video ──────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Cannot open video locally: {video_path}")
        sys.exit(1)

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if orig_h == 0:
        print("Cannot read frame dimensions from video.")
        cap.release()
        sys.exit(1)

    # ── Panel geometry ────────────────────────────────────────────────────────
    target_h  = args.canvas_size
    scale     = target_h / orig_h          # uniform scale for panels 1 and 3
    panel_w   = int(orig_w * scale)        # width of panels 1 and 3
    canvas_sz = target_h                   # panel 2 is always square

    # Scale pixel landmarks once up front (original px → scaled px)
    pixel_arr_scaled = pixel_arr * scale   # (T, 23, 2), broadcasts over both dims

    composite_w = panel_w + canvas_sz + panel_w
    fourcc      = cv2.VideoWriter_fourcc(*"mp4v")
    writer      = cv2.VideoWriter(str(out_path), fourcc, fps, (composite_w, target_h))

    # ── Frame loop ────────────────────────────────────────────────────────────
    print(
        f"\nCompositing  [{target_h}px height | {composite_w}×{target_h} output | "
        f"{fps:.1f} fps] ..."
    )

    frame_idx     = 0
    frames_written = 0
    t_render      = time.time()

    while True:
        ok, frame = cap.read()
        if not ok or frame_idx >= svc_T:
            break

        norm_lm  = norm_arr[frame_idx]            # (23, 3)
        pixel_lm = pixel_arr_scaled[frame_idx]    # (23, 2)
        conf     = norm_lm[:, 2]                  # (23,)

        # Panel 1 — original (optionally labelled)
        p1 = cv2.resize(frame, (panel_w, target_h), interpolation=cv2.INTER_AREA)
        if args.label_frames:
            add_text_label(p1, frame_idx, args.prediction_label)

        # Panel 2 — skeleton on dark canvas (normalized coords → canvas pixels)
        p2 = np.full((target_h, canvas_sz, 3), _CANVAS_BG, dtype=np.uint8)
        canvas_coords = norm_to_canvas(norm_lm[:, :2], canvas_sz)
        draw_skeleton(p2, canvas_coords, conf)

        # Panel 3 — skeleton overlay on original frame (raw pixel coords, scaled)
        p3 = cv2.resize(frame, (panel_w, target_h), interpolation=cv2.INTER_AREA)
        draw_skeleton(p3, pixel_lm, conf)

        writer.write(cv2.hconcat([p1, p2, p3]))

        frames_written += 1
        frame_idx      += 1

        if frame_idx % 30 == 0 or frame_idx == svc_T:
            print(f"  {frame_idx}/{svc_T} frames", end="\r", flush=True)

    cap.release()
    writer.release()

    elapsed_render = time.time() - t_render
    out_size_mb    = out_path.stat().st_size / 1_048_576

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─' * 56}")
    print(f"Done")
    print(f"  Frames written : {frames_written}")
    print(f"  Render time    : {elapsed_render:.1f}s")
    print(f"  Output         : {out_path}")
    print(f"  File size      : {out_size_mb:.1f} MB")
    if args.label_frames:
        label_str = f"'{args.prediction_label}'" if args.prediction_label else "frame numbers only"
        print(f"  Labels         : {label_str}")
    print(f"{'─' * 56}")


if __name__ == "__main__":
    main()
