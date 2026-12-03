FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PIP_DEFAULT_TIMEOUT=100

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------
RUN apt-get update -o Acquire::Retries=5 && \
    apt-get install -y \
    python3 python3-pip \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

WORKDIR /workspace

# ------------------------------------------------------------
# Python setup
# ------------------------------------------------------------
RUN pip install --upgrade pip --retries 10

# Install CUDA-enabled PyTorch
RUN pip install --no-cache-dir \
    --retries 10 \
    torch==2.1.2+cu118 \
    torchvision==0.16.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

# ------------------------------------------------------------
# Copy project files
# ------------------------------------------------------------
# NOTE: neither of these is included in the repository (see DATASETS.md).
#   * yolov5-face (GPL-3.0) must be cloned into the repo root before building:
#         git clone https://github.com/deepcam-cn/yolov5-face.git yolov5-face
#   * weights/ must exist and contain yolov5m-face.pt (the file app/yolo_face_model.py loads).
# The build fails at these COPY steps if either is missing.
COPY yolov5-face ./yolov5-face
COPY weights ./weights
COPY docker/yolo/app ./app
COPY docker/yolo/requirements.txt ./requirements.txt

# ------------------------------------------------------------
# Install remaining dependencies
# ------------------------------------------------------------
RUN pip install --no-cache-dir \
    --retries 10 \
    -r requirements.txt

# ------------------------------------------------------------
# Expose API port
# ------------------------------------------------------------
EXPOSE 8006

# ------------------------------------------------------------
# Start FastAPI service
# ------------------------------------------------------------
CMD ["uvicorn", "app.yolo_face_main:app", "--host", "0.0.0.0", "--port", "8006"]