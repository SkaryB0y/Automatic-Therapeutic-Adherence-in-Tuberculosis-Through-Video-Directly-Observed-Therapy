"""
End-to-end pipeline test: MediaPipe (port 8020) → ST-GCN (port 8021).

Steps
-----
  1. Pick one NTU RGB+D video from D:\\dataset_ntu\\nturgb+d_rgb
  2. POST to /extract  (port 8020) — get (T, 23, 3) landmarks
  3. POST to /classify (port 8021) — get ingestion classification
  4. Print the full response from each service

Usage
-----
  # auto-pick first video
  python scripts/ingestion_classification/test_pipeline.py

  # explicit video path
  python scripts/ingestion_classification/test_pipeline.py <path_to_video>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

try:
    import requests
except ImportError:
    print("Install requests first:  pip install requests")
    sys.exit(1)

EXTRACT_URL  = "http://localhost:8020"
CLASSIFY_URL = "http://localhost:8021"
DATA_DIR     = Path("D:/dataset_ntu/nturgb+d_rgb")

LANDMARK_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "upper_lip", "lower_lip", "mouth_left", "mouth_right",
    "lh_thumb", "lh_index", "lh_middle", "lh_ring", "lh_pinky",
    "rh_thumb", "rh_index", "rh_middle", "rh_ring", "rh_pinky",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def pick_video(given: str | None) -> Path:
    if given:
        p = Path(given)
        if not p.exists():
            print(f"Video not found: {p}")
            sys.exit(1)
        return p

    if not DATA_DIR.exists():
        print(f"Data directory not found: {DATA_DIR}")
        print("Pass a video path as the first argument.")
        sys.exit(1)

    videos = sorted(DATA_DIR.rglob("*.avi")) + sorted(DATA_DIR.rglob("*.mp4"))
    if not videos:
        print(f"No .avi/.mp4 files under {DATA_DIR}")
        sys.exit(1)

    print(f"[auto] Using: {videos[0]}")
    return videos[0]


def check_health(url: str, label: str) -> None:
    r = requests.get(f"{url}/health", timeout=5)
    r.raise_for_status()
    data = r.json()
    print(f"[health/{label}] {json.dumps(data, indent=2)}")


def separator(title: str) -> None:
    width = 60
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


# ── Step 1: landmark extraction ───────────────────────────────────────────────

def extract_landmarks(video_path: Path) -> dict:
    separator(f"Step 1 — /extract  ({EXTRACT_URL})")
    print(f"  Video : {video_path}")

    with video_path.open("rb") as f:
        r = requests.post(
            f"{EXTRACT_URL}/extract",
            files={"video": (video_path.name, f)},
            timeout=300,
        )

    if r.status_code != 200:
        print(f"  ERROR {r.status_code}: {r.text}")
        sys.exit(1)

    data = r.json()
    lm   = np.array(data["landmarks"], dtype=np.float32)

    print(f"  Output shape       : {lm.shape}   (expected (T, 23, 3))")
    print(f"  num_frames         : {data['num_frames']}")
    print(f"  valid_frame_ratio  : {data['valid_frame_ratio']:.4f}")
    print(f"  inference_ms       : {data['inference_ms']:.1f} ms")

    if lm.shape[0] > 0:
        conf = lm[:, :, 2]
        detected = (conf > 0).mean(axis=0) * 100
        print("\n  Landmark detection rates:")
        for name, pct in zip(LANDMARK_NAMES, detected):
            bar = "█" * int(pct / 5)
            print(f"    {name:<18} {pct:5.1f}%  {bar}")

    return data


# ── Step 2: classification ────────────────────────────────────────────────────

def classify(extract_data: dict) -> dict:
    separator(f"Step 2 — /classify  ({CLASSIFY_URL})")

    payload = {
        "landmarks":  extract_data["landmarks"],
        "video_name": "",
    }

    r = requests.post(
        f"{CLASSIFY_URL}/classify",
        json=payload,
        timeout=120,
    )

    if r.status_code != 200:
        print(f"  ERROR {r.status_code}: {r.text}")
        sys.exit(1)

    data = r.json()
    return data


# ── Step 3: pretty-print classification result ───────────────────────────────

def print_result(data: dict) -> None:
    separator("Classification result")

    model_loaded = data.get("model_loaded", False)
    mode_tag     = "REAL" if model_loaded else "MOCK"
    print(f"  Mode               : {mode_tag}")
    print(f"  model_loaded       : {model_loaded}")
    print(f"  prediction         : {data['prediction']}")
    print(f"  confidence         : {data['confidence']:.4f}")
    print(f"  ingestion_detected : {data['ingestion_detected']}")
    print(f"  intake_prob        : {data['intake_prob']:.4f}")
    print(f"  num_frames         : {data['num_frames']}")
    print(f"  num_windows        : {data['num_windows']}")
    print(f"  inference_ms       : {data['inference_ms']:.1f} ms")

    print("\n  Class probabilities:")
    for cls, prob in data.get("class_probs", {}).items():
        bar = "█" * int(prob * 20)
        print(f"    {cls:<12} {prob:.4f}  {bar}")

    # Frame-score summary (avoid printing T values)
    frame_scores = data.get("frame_scores", [])
    if frame_scores:
        fs = np.array(frame_scores, dtype=np.float32)
        print(f"\n  frame_scores summary:")
        print(f"    length  : {len(fs)}")
        print(f"    min     : {fs.min():.4f}")
        print(f"    max     : {fs.max():.4f}")
        print(f"    mean    : {fs.mean():.4f}")
        if not model_loaded:
            print("    (all zeros — mock mode, no weights loaded)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    video = pick_video(sys.argv[1] if len(sys.argv) > 1 else None)

    separator("Health checks")
    check_health(EXTRACT_URL,  "landmark-8020")
    check_health(CLASSIFY_URL, "stgcn-8021")

    extract_data   = extract_landmarks(video)
    classify_data  = classify(extract_data)
    print_result(classify_data)

    print(f"\n{'─' * 60}")
    print("  Pipeline complete.")
    print(f"{'─' * 60}\n")
