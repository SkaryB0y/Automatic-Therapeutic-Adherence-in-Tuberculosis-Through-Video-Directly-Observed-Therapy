FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    wget \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /workspace

COPY docker/insightface/requirements.txt ./requirements.txt

RUN pip install --upgrade pip \
 && pip install \
    --no-cache-dir \
    --default-timeout=100 \
    --progress-bar off \
    -r requirements.txt

# ------------------------------------------------------------
# Pre-download InsightFace models during build (CPU mode)
# ------------------------------------------------------------
RUN python - <<EOF
from insightface.app import FaceAnalysis

for name in ["buffalo_l", "buffalo_s"]:
    app = FaceAnalysis(name=name, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1)
EOF

COPY docker/insightface/app ./app
COPY src/common ./common

# ./src is bind-mounted at runtime (docker-compose) for services that need the
# full package tree (e.g. adherence_confirmation enrollment scripts calling
# into face_recognition) rather than just src/common baked in above.
ENV PYTHONPATH=/workspace/src

CMD ["bash"]
