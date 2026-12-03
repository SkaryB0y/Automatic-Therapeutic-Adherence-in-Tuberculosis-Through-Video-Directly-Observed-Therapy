import torch
import platform
from common.utils.model_utils import count_parameters
from thop import profile


# ------------------------------------------------------------
# Model metadata
# ------------------------------------------------------------
def _estimate_model_size_mb(
    total_params: int,
    dtype: str = "float32",
):
    """
    Estimate model size in MB given parameter count and precision.

    Assumptions:
        float32 → 4 bytes
        float16 → 2 bytes
        int8    → 1 byte
    """
    bytes_per_param = {
        "float32": 4,
        "float16": 2,
        "int8": 1,
    }

    if dtype not in bytes_per_param:
        raise ValueError(f"Unsupported dtype: {dtype}")

    return (total_params * bytes_per_param[dtype]) / (1024 ** 2)


def get_model_info(detector, recognizer, dtype: str = "float32"):
    """
    Collect model metadata for detector + recognizer.

    Args:
        detector: face detector module
        recognizer: face recognition backbone
        dtype: parameter precision assumption (default: float32)

    Returns:
        dict with parameter counts and estimated memory footprint
    """
    det_params = count_parameters(detector) or 0
    rec_params = count_parameters(recognizer) or 0
    total_params = det_params + rec_params

    model_size_mb = _estimate_model_size_mb(
        total_params=total_params,
        dtype=dtype,
    )

    return {
        "detector": {
            "name": detector.__class__.__name__,
            "params": det_params,
        },
        "recognizer": {
            "name": recognizer.__class__.__name__,
            "params": rec_params,
        },
        "total_params": total_params,
        "precision": dtype,
        "model_size_mb": model_size_mb,
    }


# ------------------------------------------------------------
# System / environment metadata
# ------------------------------------------------------------
def get_system_info(device):
    """
    Collect system-level metadata for reproducibility.
    """
    return {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }
