"""
Smoke-test for the ingestion landmark extraction service (port 8020).

Run from the project root OR from this script's own directory — paths are
resolved relative to the script file so both work.

Usage:
    # auto-picks the first .avi found in D:\\dataset_ntu\\nturgb+d_rgb
    python scripts/ingestion_classification/test_ingestion.py

    # or supply a specific video
    python scripts/ingestion_classification/test_ingestion.py <path_to_video>
"""

import sys
from pathlib import Path

import numpy as np

try:
    import requests
except ImportError:
    print("Install requests first:  pip install requests")
    sys.exit(1)

BASE_URL  = "http://localhost:8020"
DATA_DIR  = Path("D:/dataset_ntu/nturgb+d_rgb")

LANDMARK_NAMES = [
    # Pose — face
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    # Pose — arms
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    # FaceMesh — mouth
    "upper_lip", "lower_lip", "mouth_left", "mouth_right",
    # Left hand tips
    "lh_thumb", "lh_index", "lh_middle", "lh_ring", "lh_pinky",
    # Right hand tips
    "rh_thumb", "rh_index", "rh_middle", "rh_ring", "rh_pinky",
]


def pick_video(given: str | None) -> Path:
    if given:
        p = Path(given)
        if not p.exists():
            print(f"Video not found: {p}")
            sys.exit(1)
        return p

    if not DATA_DIR.exists():
        print(f"Data directory not found: {DATA_DIR}")
        print("Pass a video path explicitly as the first argument.")
        sys.exit(1)

    videos = sorted(DATA_DIR.rglob("*.avi")) + sorted(DATA_DIR.rglob("*.mp4"))
    if not videos:
        print(f"No .avi/.mp4 files found under {DATA_DIR}")
        sys.exit(1)

    print(f"[auto] Using first video found: {videos[0]}")
    return videos[0]


def check_health():
    r = requests.get(f"{BASE_URL}/health", timeout=5)
    r.raise_for_status()
    print(f"[health] {r.json()}")


def extract_landmarks(video_path: Path):
    print(f"\n[extract] Sending: {video_path}")
    with video_path.open("rb") as f:
        r = requests.post(
            f"{BASE_URL}/extract",
            files={"video": (video_path.name, f)},
            timeout=300,
        )

    if r.status_code != 200:
        print(f"Error {r.status_code}: {r.text}")
        sys.exit(1)

    data = r.json()
    landmarks = np.array(data["landmarks"], dtype=np.float32)

    print(f"\nOutput shape        : {landmarks.shape}   (expected (T, 23, 3))")
    print(f"num_frames          : {data['num_frames']}")
    print(f"valid_frame_ratio   : {data['valid_frame_ratio']:.4f}")
    print(f"inference_ms        : {data['inference_ms']:.1f} ms")

    if landmarks.shape[0] == 0:
        print("No frames extracted.")
        return

    # Per-landmark detection rate
    conf = landmarks[:, :, 2]                      # (T, 23)
    detected_pct = (conf > 0).mean(axis=0) * 100  # (23,)

    print("\nPer-landmark detection rate (across all frames):")
    print(f"  {'Name':<18}  {'Detected':>8}")
    print(f"  {'────':<18}  {'────────':>8}")
    for name, pct in zip(LANDMARK_NAMES, detected_pct):
        print(f"  {name:<18}  {pct:7.1f}%")

    # First frame where the left shoulder is visible
    valid_frames = np.where(conf[:, 5] > 0)[0]
    if len(valid_frames):
        t = valid_frames[0]
        print(f"\nFirst valid frame (t={t}) — all 23 landmarks:")
        print(f"  {'#':<4} {'Name':<18} {'norm_x':>8} {'norm_y':>8} {'conf':>6}")
        print(f"  {'─'*4} {'─'*18} {'─'*8} {'─'*8} {'─'*6}")
        for i, name in enumerate(LANDMARK_NAMES):
            x, y, c = landmarks[t, i]
            print(f"  {i:<4} {name:<18} {x:8.4f} {y:8.4f} {c:6.3f}")


if __name__ == "__main__":
    video = pick_video(sys.argv[1] if len(sys.argv) > 1 else None)
    check_health()
    extract_landmarks(video)
