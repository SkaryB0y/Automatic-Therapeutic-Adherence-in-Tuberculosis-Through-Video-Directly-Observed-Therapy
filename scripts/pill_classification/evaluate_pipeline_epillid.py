"""
scripts/pill_classification/evaluate_pipeline_epillid.py

End-to-end pipeline accuracy on the EPillID held-out test split.

Runs all 6 pipeline combinations in a single invocation:
  2 detectors × 3 embedding models = 6 pipelines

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
  python scripts/pill_classification/evaluate_pipeline_epillid.py
  python scripts/pill_classification/evaluate_pipeline_epillid.py --max_images 100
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

# ── Paths ──────────────────────────────────────────────────────────────────

DATA_ROOT = Path("data/medication_classification/classification/ePillID_data")
QUERY_CSV = DATA_ROOT / "retrieval" / "test" / "query.csv"

# Embed-only R@1 baselines from evaluate_retrieval.py (2-shot gallery)
EMBED_ONLY_R1 = {
    "efficientnetv2": 0.5751,
    "mobilenetv4":    0.7143,
    "swin":           0.6850,
}


# ── HTTP helpers ───────────────────────────────────────────────────────────

def check_service(url: str, name: str) -> bool:
    try:
        r = requests.get(f"{url}/health", timeout=4)
        return r.status_code == 200
    except Exception:
        print(f"  Not reachable: {name} at {url}")
        return False


def read_image(path: Path) -> np.ndarray | None:
    """Read image safely — handles non-ASCII paths on Windows."""
    try:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def post_detect(url: str, img_bgr: np.ndarray, timeout: int = 30) -> dict:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    resp = requests.post(
        f"{url}/detect",
        files={"image": ("img.jpg", buf.tobytes(), "image/jpeg")},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def post_embed(url: str, img_bgr: np.ndarray,
               top_k: int = 10, timeout: int = 30) -> dict:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    resp = requests.post(
        f"{url}/embed",
        files={"image": ("img.jpg", buf.tobytes(), "image/jpeg")},
        params={"top_k": top_k},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def crop_box(img: np.ndarray, bbox: list, pad: int = 4) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return img[max(0, y1-pad):min(h, y2+pad),
               max(0, x1-pad):min(w, x2+pad)]


def recall_at_k(retrieved_ndcs: list, gt_ndc: str, k: int) -> bool:
    return gt_ndc in retrieved_ndcs[:k]


# ── Per-combination evaluation ─────────────────────────────────────────────

def run_combination(
    det_name:   str,
    det_url:    str,
    emb_name:   str,
    emb_url:    str,
    query_df:   pd.DataFrame,
    image_root: Path,
    args,
) -> dict:
    hits  = {1: 0, 5: 0, 10: 0}
    total = 0
    det_ok = 0
    t_det = t_emb = 0.0

    rows = list(query_df.iterrows())
    if args.max_images:
        rows = rows[:args.max_images]

    n = len(rows)
    print(f"\n  Running {n} queries...")

    for i, (_, row) in enumerate(rows):
        img_path = image_root / row["image_path"]
        gt_ndc   = str(row["class_id"])

        img_bgr = read_image(img_path)
        if img_bgr is None:
            continue
        total += 1

        # Detection
        t0 = time.time()
        try:
            det_resp = post_detect(det_url, img_bgr)
            boxes    = det_resp.get("boxes", [])
        except Exception as e:
            print(f"  [{i+1}/{n}] Detection error: {e}")
            boxes = []
        t_det += time.time() - t0

        # Crop — best detection or full image fallback
        if boxes:
            det_ok += 1
            best = max(boxes, key=lambda b: b.get("confidence", 0))
            crop = crop_box(img_bgr, best["bbox"])
            if crop.size == 0:
                crop = img_bgr
        else:
            crop = img_bgr

        # Embed + retrieve
        t0 = time.time()
        try:
            emb_resp = post_embed(emb_url, crop, top_k=10)
            retrieved_ndcs = [
                r.get("ndc", str(r.get("class_id", "")))
                for r in emb_resp.get("top_k", [])
            ]
        except Exception as e:
            print(f"  [{i+1}/{n}] Embedding error: {e}")
            retrieved_ndcs = []
        t_emb += time.time() - t0

        for k in [1, 5, 10]:
            if recall_at_k(retrieved_ndcs, gt_ndc, k):
                hits[k] += 1

        if (i + 1) % 100 == 0:
            print(f"  [{i+1:4d}/{n}]  R@1={hits[1]/total:.3f}  "
                  f"det_rate={det_ok/total:.3f}")

    det_rate     = det_ok / max(total, 1)
    pipeline_r1  = hits[1] / max(total, 1)
    embed_only   = EMBED_ONLY_R1.get(emb_name)
    penalty      = round((embed_only - pipeline_r1) * 100, 2) if embed_only else None

    return {
        "detector":           det_name,
        "embedding_model":    emb_name,
        "n_queries":          total,
        "det_rate_%":         round(det_rate * 100, 2),
        "det_miss_%":         round((1 - det_rate) * 100, 2),
        "R@1_%":              round(pipeline_r1 * 100, 2),
        "R@5_%":              round(hits[5] / max(total, 1) * 100, 2),
        "R@10_%":             round(hits[10] / max(total, 1) * 100, 2),
        "embed_only_R@1_%":   round(embed_only * 100, 2) if embed_only else None,
        "crop_penalty_R@1_%": penalty,
        "avg_det_ms":         round(t_det / max(total, 1) * 1000, 1),
        "avg_emb_ms":         round(t_emb / max(total, 1) * 1000, 1),
        "avg_total_ms":       round((t_det + t_emb) / max(total, 1) * 1000, 1),
    }


# ── Main ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--query_csv",  default=str(QUERY_CSV))
    p.add_argument("--image_root", default=str(DATA_ROOT))
    p.add_argument("--output_dir",
                   default="experiments/medication_classification/results")
    p.add_argument("--max_images", type=int, default=None)
    return p.parse_args()


def main():
    args       = parse_args()
    query_csv  = Path(args.query_csv)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not query_csv.exists():
        print(f"Query CSV not found: {query_csv}")
        return

    query_df = pd.read_csv(query_csv)
    print(f"Test queries: {len(query_df)} images, "
          f"{query_df['class_id'].nunique()} classes")

    # Check services
    active_dets = {n: u for n, u in DETECTORS.items() if check_service(u, n)}
    active_embs = {n: u for n, u in EMBEDDERS.items() if check_service(u, n)}

    if not active_dets:
        print("\nNo detector services reachable.")
        print("  docker compose up yolo26_pill_service rt_detr_pill_service")
        return
    if not active_embs:
        print("\nNo embedding services reachable.")
        print("  docker compose up efficientnetv2_service mobilenetv4_service swin_service")
        return

    n_combos = len(active_dets) * len(active_embs)
    print(f"\nActive detectors: {list(active_dets.keys())}")
    print(f"Active embedders: {list(active_embs.keys())}")
    print(f"Combinations:     {n_combos}")
    if args.max_images:
        print(f"Max images:       {args.max_images}")

    summary_rows = []

    for det_name, det_url in active_dets.items():
        for emb_name, emb_url in active_embs.items():
            print(f"\n{'='*60}")
            print(f"  {det_name} + {emb_name}")
            print(f"{'='*60}")

            row = run_combination(
                det_name, det_url, emb_name, emb_url,
                query_df, image_root, args,
            )
            summary_rows.append(row)

            print(f"\n  Results:")
            print(f"    Queries:         {row['n_queries']}")
            print(f"    Detection rate:  {row['det_rate_%']:.1f}%")
            print(f"    R@1:             {row['R@1_%']:.2f}%")
            print(f"    R@5:             {row['R@5_%']:.2f}%")
            print(f"    R@10:            {row['R@10_%']:.2f}%")
            if row["embed_only_R@1_%"]:
                print(f"    Embed-only R@1:  {row['embed_only_R@1_%']:.2f}%")
                print(f"    Crop penalty:   -{row['crop_penalty_R@1_%']:.2f}pp")
            print(f"    Det time:        {row['avg_det_ms']:.1f} ms/image")
            print(f"    Emb time:        {row['avg_emb_ms']:.1f} ms/image")
            print(f"    Total time:      {row['avg_total_ms']:.1f} ms/image")

    # Save / merge results
    csv_path = output_dir / "pipeline_epillid_results.csv"
    new_df   = pd.DataFrame(summary_rows)

    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        mask = ~(
            existing["detector"].isin(new_df["detector"]) &
            existing["embedding_model"].isin(new_df["embedding_model"])
        )
        new_df = pd.concat([existing[mask], new_df], ignore_index=True)

    new_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    # Print thesis table
    print(f"\n{'='*90}")
    print("  END-TO-END PIPELINE ACCURACY — EPillID TEST SET")
    print(f"{'='*90}")
    cols = ["detector", "embedding_model", "det_rate_%",
            "R@1_%", "R@5_%", "R@10_%",
            "embed_only_R@1_%", "crop_penalty_R@1_%",
            "avg_det_ms", "avg_emb_ms", "avg_total_ms"]
    avail = [c for c in cols if c in new_df.columns]
    print(new_df[avail].to_string(index=False))


if __name__ == "__main__":
    main()