"""
src/ingestion_classification/training/downloads.py

Auto-download of pretrained checkpoints at training startup.

Called by each training entrypoint before load_pretrained().  If the
checkpoint file already exists the download is skipped entirely.

Full training cycle
-------------------
The three-stage cycle produces checkpoints in this order:

  Stage A — ntu120 training
    Input  : downloaded PYSKL / MMAction2 checkpoint (see registry below)
    Output : {model}_mediapipe_ntu120.pth
             This file is then used as the pretrained source for Stage B,
             replacing the downloaded checkpoint for all subsequent runs.

  Stage B — 3-class fine-tuning
    Input  : {model}_mediapipe_ntu120.pth  (Stage A output)
    Output : {model}_mediapipe_3class.pth

  Stage C — binary fine-tuning
    Input  : {model}_mediapipe_3class.pth  (Stage B output)
    Output : {model}_mediapipe_intake_binary.pth

URLs from the PYSKL and MMAction2 model zoos (as of 2024-12).
If a URL returns 404 (model zoos reorganise occasionally), the function
raises a clear error pointing to the relevant model zoo page.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

# ── Checkpoint registry ────────────────────────────────────────────────────────
# key → (url, description)
_REGISTRY: dict[str, tuple[str, str]] = {
    "pyskl_stgcnpp_ntu120_xsub_joint.pth": (
        "https://download.openmmlab.com/mmaction/pyskl/ckpt/"
        "stgcnpp/stgcnpp_ntu120_xsub_hrnet/j.pth",
        "PYSKL ST-GCN++ NTU120 X-Sub Joint",
    ),
    "pyskl_posec3d_ntu120_xsub.pth": (
        "http://download.openmmlab.com/mmaction/pyskl/ckpt/"
        "posec3d/slowonly_r50_ntu120_xsub/joint.pth",
        "PYSKL PoseC3D SlowOnly-R50 NTU120 X-Sub Joint",
    ),
    "mmaction2_agcn2s_ntu120_xsub.pth": (
        # MMAction2 does not publish a NTU120 2s-AGCN checkpoint.
        # Using NTU60 X-Sub 2D joint as pretrained init — NTU60 is a
        # subset of NTU120 actions, so features transfer well.
        "https://download.openmmlab.com/mmaction/v1.0/skeleton/2s-agcn/"
        "2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/"
        "2s-agcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221222-4c0ed77e.pth",
        "MMAction2 2s-AGCN NTU60 X-Sub 2D Joint (used as NTU120 pretrained init)",
    ),
}

_MODEL_ZOO_URLS = {
    "pyskl":     "https://github.com/kennymckormick/pyskl/blob/main/MODEL_ZOO.md",
    "mmaction2": "https://github.com/open-mmlab/mmaction2/blob/main/configs/skeleton/",
}


def _progress_hook(count: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        mb = count * block_size / 1e6
        print(f"\r  {mb:.1f} MB downloaded", end="", flush=True)
        return
    pct = min(count * block_size / total_size * 100, 100)
    mb  = count * block_size / 1e6
    tot = total_size / 1e6
    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
    print(f"\r  [{bar}] {pct:5.1f}%  {mb:.1f}/{tot:.1f} MB",
          end="", flush=True)


def ensure_checkpoint(ckpt_path: str | Path) -> Path:
    """
    Ensure a pretrained checkpoint exists at ckpt_path.

    If the file already exists, returns immediately (no network access).
    If the file is missing, looks up the filename in the registry and
    downloads it to ckpt_path.

    Parameters
    ----------
    ckpt_path : absolute path where the checkpoint should live,
                e.g. /workspace/weights/pyskl_stgcnpp_ntu120_xsub_joint.pth

    Returns
    -------
    Path  the verified local path

    Raises
    ------
    FileNotFoundError if the filename is not in the registry
    RuntimeError      if the download fails
    """
    ckpt_path = Path(ckpt_path)

    if ckpt_path.exists():
        size_mb = ckpt_path.stat().st_size / 1e6
        print(f"[downloads] Checkpoint found: {ckpt_path}  ({size_mb:.0f} MB)")
        return ckpt_path

    fname = ckpt_path.name
    if fname not in _REGISTRY:
        raise FileNotFoundError(
            f"No download URL registered for '{fname}'.\n"
            f"Run the standalone download script or copy the file manually:\n"
            f"  python scripts/ingestion_classification/"
            f"download_pretrained_checkpoints.py\n"
            f"Expected path: {ckpt_path}"
        )

    url, description = _REGISTRY[fname]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[downloads] {description}")
    print(f"[downloads] Downloading → {ckpt_path}")
    print(f"[downloads] URL: {url}")

    try:
        with tempfile.NamedTemporaryFile(
            dir=ckpt_path.parent, delete=False, suffix=".tmp"
        ) as tmp:
            tmp_path = Path(tmp.name)

        urllib.request.urlretrieve(url, tmp_path, reporthook=_progress_hook)
        print()  # newline after progress bar

    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        framework = "pyskl" if "pyskl" in fname else "mmaction2"
        raise RuntimeError(
            f"Download failed for '{fname}': {exc}\n"
            f"Check the model zoo for updated URLs:\n"
            f"  {_MODEL_ZOO_URLS[framework]}"
        ) from exc

    shutil.move(str(tmp_path), ckpt_path)
    size_mb = ckpt_path.stat().st_size / 1e6
    print(f"[downloads] Saved {size_mb:.0f} MB → {ckpt_path}")
    return ckpt_path
