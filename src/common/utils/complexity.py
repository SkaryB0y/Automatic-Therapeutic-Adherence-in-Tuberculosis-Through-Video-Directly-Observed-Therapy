import torch
from typing import Optional, Tuple


def compute_model_complexity(
    model: torch.nn.Module,
    input_shape: Tuple[int, int, int],
    device: torch.device,
    dtype_bytes: int = 4,
) -> Tuple[Optional[int], Optional[float], Optional[float]]:
    """
    Compute model parameters, model size (MB) and FLOPs (GFLOPs).

    Returns:
        params (int | None)
        model_size_mb (float | None)
        flops_gflops (float | None)
    """

    try:
        from thop import profile
    except ImportError:
        return None, None, None

    try:
        model.eval()
        dummy = torch.randn(1, *input_shape).to(device)

        result = profile(
            model,
            inputs=(dummy,),
            verbose=False,
        )

        if not isinstance(result, tuple) or len(result) < 2:
            return None, None, None

        flops_raw = float(result[0])
        params = int(result[1])

        model_size_mb = params * dtype_bytes / (1024 ** 2)
        flops_gflops = flops_raw / 1e9

        return params, model_size_mb, flops_gflops

    except Exception:
        return None, None, None
