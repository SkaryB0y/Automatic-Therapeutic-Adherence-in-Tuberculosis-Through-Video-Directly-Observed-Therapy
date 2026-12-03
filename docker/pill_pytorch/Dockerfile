#FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /workspace

# ------------------------------------------------------------
# Python setup
# ------------------------------------------------------------
RUN pip install --upgrade pip

# PyTorch (CUDA 11.8)
RUN pip install \
    torch==2.1.2+cu118 \
    torchvision==0.16.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

# ------------------------------------------------------------
# Copy project code
# ------------------------------------------------------------
COPY src /workspace/src
COPY docker/pill_pytorch/app /workspace/app
COPY docker/pill_pytorch/requirements.txt /workspace/requirements.txt

# ------------------------------------------------------------
# Install dependencies
# ------------------------------------------------------------
RUN pip install --no-cache-dir -r requirements.txt

# ------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------
ENV PYTHONPATH=/workspace/src

RUN mkdir -p /workspace/weights /workspace/experiments

# ------------------------------------------------------------
# Expose (for future API)
# ------------------------------------------------------------
EXPOSE 8012