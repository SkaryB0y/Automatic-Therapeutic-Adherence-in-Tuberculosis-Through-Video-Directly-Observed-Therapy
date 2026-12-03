"""
scripts/ingestion_classification/extract_ntu_landmarks.py

Batch-extract MediaPipe upper-body landmarks from all NTU RGB+D videos
by calling the landmark extraction service (port 8020).

For each video:
  1. POST to http://localhost:8020/extract
  2. Receive (T, 27, 3) landmark array
  3. Save as <output_dir>/<video_stem>.npy

Resume-safe: videos that already have a matching .npy are skipped.

Usage
-----
  # defaults: reads D:/dataset_ntu/nturgb+d_rgb, writes data/ntu_mediapipe_landmarks
  python scripts/ingestion_classification/extract_ntu_landmarks.py

  # custom paths
  python scripts/ingestion_classification/extract_ntu_landmarks.py \\
      --video_dir D:/dataset_ntu/nturgb+d_rgb \\
      --output_dir data/ntu_mediapipe_landmarks

  # quick smoke-test on first 10 videos
  python scripts/ingestion_classification/extract_ntu_landmarks.py --limit 10

  # skip clips where MediaPipe tracked fewer than 30% of frames
  python scripts/ingestion_classification/extract_ntu_landmarks.py --min_valid_ratio 0.3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import requests
except ImportError:
    print("Install requests:  pip install requests")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    print("Install tqdm:  pip install tqdm")
    sys.exit(1)

SERVICE_URL = "http://localhost:8020"
VIDEO_DIR   = Path("D:/dataset_ntu/nturgb+d_rgb")
OUTPUT_DIR  = Path("data/ntu_mediapipe_landmarks")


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


def extract_one(video_path: Path, timeout: int = 300) -> tuple[np.ndarray, float] | None:
    """
    Send a single video to /extract.

    Returns (landmarks (T, 23, 3), valid_frame_ratio) or None on failure.
    """
    try:
        with video_path.open("rb") as f:
            r = requests.post(
                f"{SERVICE_URL}/extract",
                files={"video": (video_path.name, f)},
                timeout=timeout,
            )
    except requests.exceptions.Timeout:
        print(f"  TIMEOUT: {video_path.name}")
        return None
    except Exception as exc:
        print(f"  ERROR  : {video_path.name} — {exc}")
        return None

    if r.status_code != 200:
        print(f"  HTTP {r.status_code}: {video_path.name} — {r.text[:120]}")
        return None

    data     = r.json()
    lm       = np.array(data["landmarks"], dtype=np.float32)  # (T, 27, 3)
    ratio    = float(data["valid_frame_ratio"])
    return lm, ratio


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch MediaPipe landmark extraction for NTU RGB+D"
    )
    p.add_argument("--video_dir",       type=Path, default=VIDEO_DIR)
    p.add_argument("--output_dir",      type=Path, default=OUTPUT_DIR)
    p.add_argument("--service_url",     type=str,  default=SERVICE_URL)
    p.add_argument("--timeout",         type=int,  default=300,
                   help="Per-video request timeout in seconds")
    p.add_argument("--limit",           type=int,  default=0,
                   help="Process at most N videos (0 = all). Useful for testing.")
    p.add_argument("--min_valid_ratio", type=float, default=0.0,
                   help="Skip saving clips where valid_frame_ratio < threshold")
    p.add_argument("--overwrite",       action="store_true",
                   help="Re-extract even if .npy already exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    global SERVICE_URL
    SERVICE_URL = args.service_url

    if not args.video_dir.exists():
        print(f"Video directory not found: {args.video_dir}")
        sys.exit(1)

    if not check_health(SERVICE_URL):
        print("\nStart the landmark service first:")
        print("  docker compose up ingestion_landmark_service")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all video files
    videos = sorted(args.video_dir.rglob("*.avi")) + \
             sorted(args.video_dir.rglob("*.mp4"))

    if not videos:
        print(f"No .avi/.mp4 files found under {args.video_dir}")
        sys.exit(1)

    if args.limit > 0:
        videos = videos[:args.limit]

    print(f"\nVideos found      : {len(videos):,}")
    print(f"Output directory  : {args.output_dir}")
    print(f"Min valid ratio   : {args.min_valid_ratio}")
    print(f"Overwrite         : {args.overwrite}\n")

    saved      = 0
    skipped    = 0
    low_quality = 0
    errors     = 0
    error_log  : list[str] = []

    t_start = time.time()

    for video_path in tqdm(videos, desc="Extracting", unit="video"):
        stem     = video_path.stem          # e.g. S001C001P001R001A001_rgb
        out_path = args.output_dir / f"{stem}.npy"

        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        result = extract_one(video_path, timeout=args.timeout)

        if result is None:
            errors += 1
            error_log.append(str(video_path))
            continue

        lm, ratio = result

        if ratio < args.min_valid_ratio:
            low_quality += 1
            tqdm.write(f"  LOW QUALITY ({ratio:.2f}): {video_path.name} — skipped")
            continue

        np.save(out_path, lm)
        saved += 1

    elapsed = time.time() - t_start

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Done in {elapsed/60:.1f} min")
    print(f"  Saved       : {saved:,}")
    print(f"  Skipped     : {skipped:,}  (already existed)")
    print(f"  Low quality : {low_quality:,}  (valid_frame_ratio < {args.min_valid_ratio})")
    print(f"  Errors      : {errors:,}")

    if error_log:
        err_file = args.output_dir / "extract_errors.txt"
        err_file.write_text("\n".join(error_log))
        print(f"\nError list saved: {err_file}")

    print(f"\nNext step:")
    print(f"  python scripts/ingestion_classification/build_annotations.py "
          f"--npy_dir {args.output_dir}")


if __name__ == "__main__":
    main()
