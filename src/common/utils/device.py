# src/common/utils/device.py
import torch

def resolve_device(cfg):
    mode = cfg.get("device", {}).get("type", "auto")

    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")

    if mode == "cpu":
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
