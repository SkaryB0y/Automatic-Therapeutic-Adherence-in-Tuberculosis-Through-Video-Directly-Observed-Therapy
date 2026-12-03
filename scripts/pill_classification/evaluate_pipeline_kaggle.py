"""
scripts/pill_classification/evaluate_pipeline.py

Evaluates all 6 pipeline combinations on the Kaggle pill detection val set.
Runs as pure HTTP orchestration — no ML dependencies required locally.

  2 detectors × 3 embedding models = 6 combinations
  All combinations run in a single invocation — no service restarts needed.

Port map:
  8010  YOLOv26-M detector
  8011  RT-DETR-L detector
  8013  EfficientNetV2-S embedding
  8014  MobileNetV4-Conv-M embedding
  8015  Swin-Small embedding

Prerequisites:
  docker compose up yolo26_pill_service rt_detr_pill_service \\
                    efficientnetv2_service mobilenetv4_service swin_service

Run:
  python scripts/pill_classification/evaluate_pipeline.py
  python scripts/pill_classification/evaluate_pipeline.py --max_images 20
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

# ── Service configuration ──────────────────────────────────────────────────

DETECTORS = {
    "YOLOv26-M": "http://localhost:8010",
    "RT-DETR-L":  "http://localhost:8011",
}

EMBEDDERS = {
    "efficientnetv2": "http://localhost:8013",
    "mobilenetv4":    "http://localhost:8014",
    "swin":           "http://localhost:8015",
}

# ── Data paths ─────────────────────────────────────────────────────────────

KAGGLE_VAL_DIR = Path(
    "data/medication_classification/segmentation/Kaggle_1/images/val"
)
GALLERY_ROOT = Path(
    "data/medication_classification/classification/ePillID_data"
)

THUMB_SIZE = 128


# ── HTTP helpers ───────────────────────────────────────────────────────────

def check_service(url: str, name: str) -> bool:
    try:
        resp = requests.get(f"{url}/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        print(f"  Service not reachable: {name} at {url}")
        return False


def post_image(url: str, endpoint: str, image_bgr: np.ndarray,
               params: dict | None = None, timeout: int = 30) -> dict | None:
    _, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    try:
        resp = requests.post(
            f"{url}{endpoint}",
            files={"image": ("image.jpg", buf.tobytes(), "image/jpeg")},
            params=params or {},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        print(f"  Connection refused: {url}{endpoint} — is the service running?")
        return None
    except Exception as e:
        print(f"  Request error: {e}")
        return None


def crop_box(image_bgr: np.ndarray, bbox: list, pad: int = 4) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1 = max(0, int(bbox[0]) - pad)
    y1 = max(0, int(bbox[1]) - pad)
    x2 = min(w, int(bbox[2]) + pad)
    y2 = min(h, int(bbox[3]) + pad)
    return image_bgr[y1:y2, x1:x2]


# ── Visual grid ────────────────────────────────────────────────────────────

def make_grid(crop_bgr: np.ndarray, retrievals: list,
              gallery_root: Path, thumb: int = THUMB_SIZE) -> np.ndarray:
    cells = []

    q = cv2.resize(crop_bgr, (thumb, thumb))
    q = cv2.copyMakeBorder(q, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(0, 200, 0))
    q = cv2.resize(q, (thumb, thumb))
    cells.append(q)

    for r in retrievals[:5]:
        img_path = gallery_root / r["image_path"]
        if img_path.exists():
            m = cv2.imread(str(img_path))
            if m is not None:
                m = cv2.resize(m, (thumb, thumb))
                ndc_short = str(r.get("ndc", r.get("class_id", ""))).split("-")[-1]
                cv2.putText(m, f"{r['score']:.2f} {ndc_short}", (2, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
                cells.append(m)
                continue
        ph = np.zeros((thumb, thumb, 3), np.uint8)
        cv2.putText(ph, "N/A", (40, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        cells.append(ph)

    while len(cells) < 6:
        cells.append(np.zeros((thumb, thumb, 3), np.uint8))

    return np.hstack(cells)


# ── Per-combination run ────────────────────────────────────────────────────

def run_combination(
    det_name:    str,
    det_url:     str,
    emb_name:    str,
    emb_url:     str,
    image_paths: list,
    args,
    output_dir:  Path,
    gallery_root: Path,
) -> dict:
    combo_dir = output_dir / f"{det_name}__{emb_name}"
    combo_dir.mkdir(parents=True, exist_ok=True)

    total     = 0
    with_det  = 0
    total_det = 0
    t_det = t_emb = 0.0

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        total += 1

        t0  = time.time()
        det = post_image(det_url, "/detect", img_bgr, timeout=30)
        t_det += time.time() - t0

        if det is None or det.get("n_detections", 0) == 0:
            continue

        with_det  += 1
        total_det += det["n_detections"]
        grid_rows  = []

        t0 = time.time()
        for box in det["boxes"]:
            crop = crop_box(img_bgr, box["bbox"])
            if crop.size == 0:
                continue
            emb = post_image(emb_url, "/embed", crop,
                             params={"top_k": args.top_k}, timeout=30)
            if emb is None:
                continue
            if not args.no_grids:
                grid_rows.append(make_grid(crop, emb.get("top_k", []), gallery_root))
        t_emb += time.time() - t0

        if grid_rows and not args.no_grids:
            cv2.imwrite(str(combo_dir / f"{img_path.stem}_grid.jpg"),
                        np.vstack(grid_rows))

    det_rate = with_det / max(total, 1)
    avg_det  = total_det / max(with_det, 1)

    return {
        "detector":              det_name,
        "embedding_model":       emb_name,
        "total_images":          total,
        "images_with_detection": with_det,
        "detection_rate_%":      round(det_rate * 100, 2),
        "avg_pills_per_image":   round(avg_det, 2),
        "avg_det_ms":            round(t_det / max(total, 1) * 1000, 1),
        "avg_emb_ms":            round(t_emb / max(total_det, 1) * 1000, 1),
        "output_dir":            str(combo_dir),
    }


# ── Main ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--kaggle_val",   default=str(KAGGLE_VAL_DIR))
    p.add_argument("--gallery_root", default=str(GALLERY_ROOT))
    p.add_argument("--output_dir",
                   default="experiments/medication_classification/results/pipeline")
    p.add_argument("--max_images",  type=int, default=None)
    p.add_argument("--top_k",       type=int, default=5)
    p.add_argument("--no_grids",    action="store_true")
    return p.parse_args()


def main():
    args         = parse_args()
    val_dir      = Path(args.kaggle_val)
    gallery_root = Path(args.gallery_root)
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        list(val_dir.glob("*.jpg")) +
        list(val_dir.glob("*.jpeg")) +
        list(val_dir.glob("*.png"))
    )
    if args.max_images:
        image_paths = image_paths[:args.max_images]

    print(f"Val images: {len(image_paths)}")

    # ── Check which services are up ────────────────────────────────────────
    active_dets = {
        name: url for name, url in DETECTORS.items()
        if check_service(url, name)
    }
    active_embs = {
        name: url for name, url in EMBEDDERS.items()
        if check_service(url, name)
    }

    if not active_dets:
        print("\nNo detector services reachable.")
        print("  docker compose up yolo26_pill_service rt_detr_pill_service")
        return
    if not active_embs:
        print("\nNo embedding services reachable.")
        print("  docker compose up efficientnetv2_service mobilenetv4_service swin_service")
        return

    print(f"\nActive detectors:  {list(active_dets.keys())}")
    print(f"Active embedders:  {list(active_embs.keys())}")
    print(f"Combinations:      {len(active_dets) * len(active_embs)}\n")

    summary_rows = []

    for det_name, det_url in active_dets.items():
        for emb_name, emb_url in active_embs.items():
            print(f"{'='*60}")
            print(f"  {det_name} + {emb_name}")
            print(f"{'='*60}")

            row = run_combination(
                det_name, det_url, emb_name, emb_url,
                image_paths, args, output_dir, gallery_root,
            )
            summary_rows.append(row)

            print(f"  Detection rate:   {row['detection_rate_%']:.1f}%")
            print(f"  Avg pills/image:  {row['avg_pills_per_image']:.1f}")
            print(f"  Avg det time:     {row['avg_det_ms']:.1f} ms/image")
            print(f"  Avg emb time:     {row['avg_emb_ms']:.1f} ms/crop")
            if not args.no_grids:
                print(f"  Grids saved:      {row['output_dir']}\n")

    # ── Save summary ───────────────────────────────────────────────────────
    if summary_rows:
        df = pd.DataFrame(summary_rows)

        # Append to existing summary
        csv_path = output_dir / "summary.csv"
        if csv_path.exists():
            existing = pd.read_csv(csv_path)
            mask = ~(
                existing["detector"].isin(df["detector"]) &
                existing["embedding_model"].isin(df["embedding_model"])
            )
            df = pd.concat([existing[mask], df], ignore_index=True)

        df.to_csv(csv_path, index=False)

        print(f"\n{'='*70}")
        print("  PIPELINE SUMMARY — KAGGLE VAL SET")
        print(f"{'='*70}")
        cols = ["detector", "embedding_model", "detection_rate_%",
                "avg_pills_per_image", "avg_det_ms", "avg_emb_ms"]
        print(df[cols].to_string(index=False))
        print(f"\nSummary saved: {csv_path}")


if __name__ == "__main__":
    main()