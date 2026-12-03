"""
src/ingestion_classification/training/checkpoint.py

Checkpoint loaders for transferring PYSKL / MMAction2 pretrained weights
into our custom MediaPipe models.

Strategy
--------
PYSKL and MMAction2 checkpoints store weights under framework-specific
prefixes (backbone., joint_stream., cls_head., …).  The loader works in
two passes:

  Pass 1 — Name matching (after stripping known prefixes)
    For each of our parameters, try to find an external parameter with the
    same stripped name AND the same shape.  This is the preferred path because
    it preserves layer semantics.

  Pass 2 — (shape, param-suffix) fallback
    For parameters still unmatched, build a first-come-first-served queue of
    external tensors keyed by (shape-tuple, last-component-of-key).  This
    handles architectures where names differ but layer roles are identical.

Parameters explicitly listed in `skip_patterns` are never loaded — they stay
randomly initialised.  Each model file defines its own SKIP_PATTERNS list.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

_STRIP_PREFIXES = (
    "backbone.",
    "cls_head.",
    "joint_stream.",
    "bone_stream.",
    "module.",
)


def _strip(key: str) -> str:
    for pfx in _STRIP_PREFIXES:
        if key.startswith(pfx):
            return key[len(pfx):]
    return key


def _suffix(key: str) -> str:
    return key.rsplit(".", 1)[-1]


def load_pretrained(
    model:         nn.Module,
    ckpt_path:     str | Path,
    device:        torch.device,
    skip_patterns: Sequence[str] = (),
    strict:        bool = False,
) -> tuple[list[str], list[str]]:
    """
    Load compatible weights from a PYSKL or MMAction2 checkpoint.

    Parameters
    ----------
    model         : model to load into (already placed on device)
    ckpt_path     : path to the .pth checkpoint
    device        : torch device
    skip_patterns : substrings; our parameters whose names contain any of
                    these strings are skipped.
                    Typical: ["data_bn", "gcn.0.gcn", "gcn.PA", "fc."]
    strict        : raise if any of our parameters remain unloaded

    Returns
    -------
    loaded  : list of our parameter names successfully loaded
    skipped : list of our parameter names left as random init
    """
    raw = torch.load(ckpt_path, map_location=device)

    # Handle common checkpoint layouts
    if isinstance(raw, dict):
        ext_state = raw.get("state_dict",
                    raw.get("model",
                    raw.get("net", raw)))
    else:
        ext_state = raw

    if not isinstance(ext_state, dict):
        raise ValueError(f"Cannot extract state_dict from: {ckpt_path}")

    # Strip framework prefixes from external keys
    ext: dict[str, torch.Tensor] = {_strip(k): v for k, v in ext_state.items()}

    our_state  = model.state_dict()
    new_state  : dict[str, torch.Tensor] = {}
    unmatched  : list[str]               = []

    # ── Pass 1: name + shape matching ─────────────────────────────────────────
    for our_key, our_tensor in our_state.items():
        if any(pat in our_key for pat in skip_patterns):
            unmatched.append(our_key)
            continue
        ext_val = ext.get(our_key)
        if ext_val is not None and ext_val.shape == our_tensor.shape:
            new_state[our_key] = ext_val
        else:
            unmatched.append(our_key)

    # ── Pass 2: (shape, suffix) fallback ──────────────────────────────────────
    shape_queue: dict[tuple, deque] = defaultdict(deque)
    for ext_key, ext_tensor in ext.items():
        sig = (tuple(ext_tensor.shape), _suffix(ext_key))
        shape_queue[sig].append(ext_tensor)

    still_unmatched: list[str] = []
    for our_key in unmatched:
        if any(pat in our_key for pat in skip_patterns):
            still_unmatched.append(our_key)
            continue
        sig = (tuple(our_state[our_key].shape), _suffix(our_key))
        if shape_queue[sig]:
            new_state[our_key] = shape_queue[sig].popleft()
        else:
            still_unmatched.append(our_key)

    our_state.update(new_state)
    model.load_state_dict(our_state, strict=False)

    if strict and still_unmatched:
        raise RuntimeError(
            f"Strict mode: {len(still_unmatched)} params not loaded: "
            f"{still_unmatched[:5]}…"
        )

    return list(new_state.keys()), still_unmatched


def print_load_report(
    loaded:  list[str],
    skipped: list[str],
    model:   nn.Module,
) -> None:
    """Print a formatted table of loaded vs randomly-initialised layers."""
    state = {**dict(model.named_parameters()),
             **dict(model.named_buffers())}

    def numel(keys: list[str]) -> int:
        return sum(state[k].numel() for k in keys if k in state)

    total  = sum(p.numel() for p in state.values())
    n_load = numel(loaded)
    n_skip = numel(skipped)

    print(f"\n{'─'*64}")
    print("  Checkpoint loading report")
    print(f"{'─'*64}")
    print(f"  LOADED  ({len(loaded):3d} tensors, {n_load/1e6:5.2f}M params)")
    for k in sorted(loaded):
        shape = tuple(state[k].shape) if k in state else "?"
        print(f"    ✓  {k:<52} {str(shape)}")
    print(f"\n  SKIPPED ({len(skipped):3d} tensors, {n_skip/1e6:5.2f}M params)"
          "  — randomly initialised")
    for k in sorted(skipped):
        shape = tuple(state[k].shape) if k in state else "?"
        print(f"    ✗  {k:<52} {str(shape)}")
    print(f"{'─'*64}")
    print(f"  Total model params : {total/1e6:.2f}M")
    print(f"  Transfer ratio     : {n_load / max(total, 1) * 100:.1f}%")
    print(f"{'─'*64}\n")
