FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    git \
    wget \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------
# Working directory
# ------------------------------------------------------------
WORKDIR /workspace

# ------------------------------------------------------------
# Python dependencies
# ------------------------------------------------------------
COPY docker/pytorch/requirements.txt ./requirements.txt
RUN pip install \
    --no-cache-dir \
    --default-timeout=100 \
    --progress-bar off \
    -r requirements.txt


# ------------------------------------------------------------
# PRE-DOWNLOAD FACENET WEIGHTS (CRITICAL)
# This ensures no runtime internet dependency.
# ------------------------------------------------------------
RUN python - <<EOF
from facenet_pytorch import InceptionResnetV1
InceptionResnetV1(pretrained="vggface2", classify=False)
print("FaceNet weights downloaded at build time.")
EOF

# ------------------------------------------------------------
# Application code
# ------------------------------------------------------------
COPY docker/pytorch/app ./app
COPY src/common ./common

# ------------------------------------------------------------
# Default command (overridden by docker-compose)
# ------------------------------------------------------------
CMD ["bash"]
