"""
docker/pill_ultralytics/app/train_yolo26.py

YOLOv26-M training entrypoint.
Intentionally thin — resolves paths, configures the run, and calls
model.train(). All model logic lives in:
  src/medication_classification/models/yolo26.py

Run:
  docker compose run --rm yolo26_train
"""

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from medication_classification.models.yolo26 import PRETRAINED_MODEL

# ── Paths ──────────────────────────────────────────────────────────────────

DATA_CONFIG     = Path("/workspace/data/data.yaml")
WEIGHTS_DIR     = Path("/workspace/weights/yolo26")
EXPERIMENTS_DIR = Path("/workspace/experiments/medication_classification/yolo26m")

# ── Sanity checks ──────────────────────────────────────────────────────────

if not DATA_CONFIG.exists():
    raise RuntimeError(f"Dataset config not found: {DATA_CONFIG}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available — training requires GPU")

# ── Run setup ──────────────────────────────────────────────────────────────

run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = EXPERIMENTS_DIR / run_id

TRAIN_CONFIG = {
    "data":        str(DATA_CONFIG),
    "epochs":      100,
    "imgsz":       512,
    "batch":       6,
    "workers":     2,
    "device":      0,
    "amp":         True,
    "cache":       False,
    "mosaic":      1,
    "close_mosaic": 10,
    "val":         True,
    "save_period": 5,
    "project":     str(EXPERIMENTS_DIR),
    "name":        run_id,
}

# ── Train ──────────────────────────────────────────────────────────────────

print(f"Loading YOLOv26-M base model: {PRETRAINED_MODEL}")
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
val_model.val(data=str(DATA_CONFIG), imgsz=512, batch=4)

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

print("\nYOLOv26-M training complete")