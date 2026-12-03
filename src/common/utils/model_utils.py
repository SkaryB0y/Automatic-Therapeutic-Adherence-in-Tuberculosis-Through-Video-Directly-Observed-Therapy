def count_parameters(obj):
    """
    Robustly count parameters of a model or pipeline component.
    Returns None if not applicable.
    """
    # Case 1: PyTorch nn.Module
    try:
        import torch.nn as nn
        if isinstance(obj, nn.Module):
            return sum(p.numel() for p in obj.parameters())
    except Exception:
        pass

    # Case 2: Wrapper with .model
    if hasattr(obj, "model"):
        try:
            return sum(p.numel() for p in obj.model.parameters())
        except Exception:
            pass

    # Case 3: MTCNN-style multiple networks
    if hasattr(obj, "__dict__"):
        total = 0
        found = False
        for v in obj.__dict__.values():
            try:
                import torch.nn as nn
                if isinstance(v, nn.Module):
                    total += sum(p.numel() for p in v.parameters())
                    found = True
            except Exception:
                pass
        if found:
            return total

    return None
