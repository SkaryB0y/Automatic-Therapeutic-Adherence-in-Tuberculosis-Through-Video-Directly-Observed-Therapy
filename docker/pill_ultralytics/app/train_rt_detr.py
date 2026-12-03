"""
docker/pill_ultralytics/app/train_rt_detr.py

RT-DETR-L training entrypoint.

Intentionally thin — resolves paths, configures the run, and calls
model.train(). All model logic lives in:
  src/medication_classification/models/rt_detr.py

Run:
  docker compose run --rm rt_detr_train

MEMORY NOTES (RTX 3070 Ti 8GB)
─────────────────────────────────────────────────────────────────────────────
RT-DETR at 768px batch=4 exceeds 8GB after warmup. Safe settings:
  - imgsz=640, batch=2  →  ~5.5 GB peak  (default — safe on 8GB)
  - imgsz=768, batch=2  →  ~7.0 GB peak  (tight but usually stable)
  - imgsz=640, batch=4  →  ~7.5 GB peak  (tight, not recommended)
"""

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from medication_classification.models.rt_detr import PRETRAINED_MODEL

# ── Paths ──────────────────────────────────────────────────────────────────

DATA_CONFIG     = Path("/workspace/data/data.yaml")
WEIGHTS_DIR     = Path("/workspace/weights/rt_detr")
EXPERIMENTS_DIR = Path("/workspace/experiments/medication_classification/rtdetr")

# ── Sanity checks ──────────────────────────────────────────────────────────

if not DATA_CONFIG.exists():
    raise RuntimeError(f"Dataset config not found: {DATA_CONFIG}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available — training requires GPU")

# ── Run setup ──────────────────────────────────────────────────────────────

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

TRAIN_CONFIG = {
    "data":          str(DATA_CONFIG),
    "epochs":        100,
    "imgsz":         640,   # reduced from 768 — cuts VRAM ~30%
    "batch":         2,     # reduced from 4 — halves activation memory
    "workers":       2,
    "device":        0,
    "amp":           True,
    "optimizer":     "AdamW",
    "lr0":           1e-4,
    "warmup_epochs": 5,
    "mosaic":        0.0,   # disabled — important for transformer stability
    "close_mosaic":  0,
    "mixup":         0.0,
    "cache":         False,
    "val":           True,
    "save_period":   5,
    "project":       str(EXPERIMENTS_DIR),
    "name":          run_id,
}

# ── Train ──────────────────────────────────────────────────────────────────

print(f"Loading RT-DETR-L base model: {PRETRAINED_MODEL}")
print(f"  imgsz={TRAIN_CONFIG['imgsz']}  batch={TRAIN_CONFIG['batch']}")

from ultralytics import YOLO

model = YOLO(PRETRAINED_MODEL)

print(f"Starting training — run: {run_id}")
model.train(**TRAIN_CONFIG)

# ── Save weights ───────────────────────────────────────────────────────────

best_weights = EXPERIMENTS_DIR / run_id / "weights" / "best.pt"
if not best_weights.exists():
    raise RuntimeError(f"best.pt not found after training: {best_weights}")

WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy(best_weights, WEIGHTS_DIR / "best.pt")
print(f"Best weights saved: {WEIGHTS_DIR / 'best.pt'}")

# ── Final validation ───────────────────────────────────────────────────────

torch.cuda.empty_cache()
print("Running final validation...")

val_model = YOLO(str(WEIGHTS_DIR / "best.pt"))
val_model.val(
    data  = str(DATA_CONFIG),
    imgsz = TRAIN_CONFIG["imgsz"],
    batch = 2,
)

# ── Extract metrics ────────────────────────────────────────────────────────

results_csv = EXPERIMENTS_DIR / run_id / "results.csv"
if results_csv.exists():
    df   = pd.read_csv(results_csv)
    last = df.iloc[-1]
    print("\nFinal metrics:")
    print(f"  mAP50:    {last.get('metrics/mAP50(B)',    0):.4f}")
    print(f"  mAP50-95: {last.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"  Precision:{last.get('metrics/precision(B)', 0):.4f}")
    print(f"  Recall:   {last.get('metrics/recall(B)',    0):.4f}")
else:
    print("Warning: results.csv not found")

print("\nRT-DETR-L training complete")