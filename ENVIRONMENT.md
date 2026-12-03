## Environment Specification

- OS: Windows 10
- Python: 3.11
- CUDA: 12.1
- GPU: NVIDIA (CUDA-enabled)

### Core Libraries
- PyTorch 2.2.2
- Facenet-PyTorch 2.6.0
- InsightFace 0.7.3

### Notes
InsightFace requires Albumentations at runtime due to internal imports
even when data augmentation is not explicitly used.
