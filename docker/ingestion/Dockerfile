FROM python:3.9-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ── System dependencies ───────────────────────────────────────────────────────
# libgl1 + libglib2.0-0: required by OpenCV
# libsm6 / libxext6 / libxrender1: required by MediaPipe
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# ── Python dependencies ───────────────────────────────────────────────────────
# opencv-python-headless must be installed before mediapipe so pip satisfies
# mediapipe's cv2 requirement without pulling in the non-headless variant.
COPY docker/ingestion/requirements.txt ./requirements.txt
RUN pip install --upgrade pip \
 && pip install --no-cache-dir opencv-python-headless==4.8.1.78 \
 && pip install --no-cache-dir --default-timeout=120 -r requirements.txt

# ── PyTorch CPU (ST-GCN inference — no CUDA needed for this service) ──────────
RUN pip install --no-cache-dir \
    torch==2.1.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# ── Library code (for inference service) ─────────────────────────────────────
COPY src/ingestion_classification /workspace/src/ingestion_classification
COPY src/common /workspace/src/common

# ── Application code ──────────────────────────────────────────────────────────
COPY docker/ingestion/app ./app

ENV PYTHONPATH=/workspace/src

EXPOSE 8020 8021

CMD ["uvicorn", "app.landmark_main:app", "--host", "0.0.0.0", "--port", "8020"]
