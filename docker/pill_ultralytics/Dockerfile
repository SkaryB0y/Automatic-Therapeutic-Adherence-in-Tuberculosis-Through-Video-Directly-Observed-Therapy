# docker/pill_ultralytics/Dockerfile
#
# WHAT THIS FILE DOES
# ─────────────────────────────────────────────────────────────
# Builds the tese-pill-ultralytics image used by:
#   - yolo26_train
#   - yolo26_pill_service   (port 8010)
#   - rt_detr_train
#   - rt_detr_pill_service  (port 8011)
#
# All four services share this single image. The model being
# trained / served is selected at runtime via the command in
# docker-compose.yml, not at build time.

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV YOLO_CONFIG_DIR=/tmp/Ultralytics

# ── System dependencies ───────────────────────────────────────
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /workspace

# ── Python setup ──────────────────────────────────────────────
RUN pip install --upgrade pip

# PyTorch (CUDA 11.8) — installed before requirements.txt
RUN pip install \
    torch==2.1.2+cu118 \
    torchvision==0.16.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

# ── Bake only what cannot be bind-mounted ────────────────────
# app/ is baked — these are the thin entrypoints.
# src/ is NOT baked — bind-mounted at runtime so code changes
# take effect without rebuilding the image.
COPY docker/pill_ultralytics/app        /workspace/app
COPY docker/pill_ultralytics/requirements.txt /workspace/requirements.txt

# ── Install dependencies ──────────────────────────────────────
RUN pip install --no-cache-dir -r requirements.txt

# ── Environment ──────────────────────────────────────────────
# /workspace/src is bind-mounted at runtime via docker-compose:
#   - ./src:/workspace/src
# PYTHONPATH must include /workspace/src for all src/ imports.
ENV PYTHONPATH=/workspace/src

RUN mkdir -p /workspace/weights /workspace/experiments /workspace/data

# ── Expose service ports ──────────────────────────────────────
EXPOSE 8010 8011

# ── Default: YOLOv8 inference service ────────────────────────
# Override in docker-compose.yml per service.
CMD ["uvicorn", "app.yolo26_main:app", "--host", "0.0.0.0", "--port", "8010"]
