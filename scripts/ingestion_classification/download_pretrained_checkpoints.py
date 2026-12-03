"""
Download pretrained checkpoints for all three ingestion models.

Saves to ./weights/ relative to the project root (or --out_dir override).

Checkpoints
-----------
  PYSKL ST-GCN++ NTU120 Xsub Joint
    → weights/pyskl_stgcnpp_ntu120_xsub_joint.pth

  PYSKL PoseC3D NTU120 Xsub (SlowOnly-R50, joint stream)
    → weights/pyskl_posec3d_ntu120_xsub.pth

  MMAction2 2s-AGCN NTU120 Xsub Joint
    → weights/mmaction2_agcn2s_ntu120_xsub.pth

Usage
-----
  # from project root
  python scripts/ingestion_classification/download_pretrained_checkpoints.py

  # only specific model
  python scripts/ingestion_classification/download_pretrained_checkpoints.py --model stgcnpp
  python scripts/ingestion_classification/download_pretrained_checkpoints.py --model posec3d
  python scripts/ingestion_classification/download_pretrained_checkpoints.py --model agcn2s

  # custom output directory
  python scripts/ingestion_classification/download_pretrained_checkpoints.py --out_dir /tmp/weights
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

# ── Checkpoint registry ────────────────────────────────────────────────────────
# Each entry: (url, local_filename, expected_md5_or_None)
# URLs from the respective model zoo pages as of 2024.
REGISTRY: dict[str, tuple[str, str, str | None]] = {
    "stgcnpp": (
        # PYSKL ST-GCN++ — NTU RGB+D 120, Cross-Subject, Joint modality
        # Source: https://github.com/kennymckormick/pyskl  MODEL_ZOO.md
        "https://download.openmmlab.com/mmaction/pyskl/ckpt/"
        "stgcnpp/stgcnpp_ntu120_xsub_hrnet/j.pth",
        "pyskl_stgcnpp_ntu120_xsub_joint.pth",
        None,
    ),
    "posec3d": (
        # PYSKL PoseC3D — NTU RGB+D 120, Cross-Subject, SlowOnly-R50, Joint
        # Source: https://github.com/kennymckormick/pyskl  MODEL_ZOO.md
        "https://download.openmmlab.com/mmaction/pyskl/ckpt/"
        "posec3d/posec3d_ntu120_xsub_hrnet/j.pth",
        "pyskl_posec3d_ntu120_xsub.pth",
        None,
    ),
    "agcn2s": (
        # MMAction2 2s-AGCN — NTU RGB+D 120, Cross-Subject, Joint+Bone
        # Source: https://github.com/open-mmlab/mmaction2  skeleton model zoo
        "https://download.openmmlab.com/mmaction/skeleton/2s-agcn/"
        "2s-agcn_80e_ntu120_xsub_keypoint/"
        "2s-agcn_80e_ntu120_xsub_keypoint-7e501f71.pth",
        "mmaction2_agcn2s_ntu120_xsub.pth",
        None,
    ),
}


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def _progress_hook(count: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        print(f"\r  {count * block_size / 1e6:.1f} MB downloaded", end="", flush=True)
        return
    pct = min(count * block_size / total_size * 100, 100)
    mb  = count * block_size / 1e6
    tot = total_size / 1e6
    print(f"\r  {pct:5.1f}%  {mb:.1f} / {tot:.1f} MB", end="", flush=True)


def download_one(model: str, out_dir: Path, force: bool = False) -> bool:
    url, fname, expected_md5 = REGISTRY[model]
    dest = out_dir / fname

    if dest.exists() and not force:
        print(f"  Already exists: {dest}  (use --force to re-download)")
        return True

    print(f"\nDownloading {model} checkpoint")
    print(f"  URL : {url}")
    print(f"  Dest: {dest}")

    try:
        with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        urllib.request.urlretrieve(url, tmp_path, reporthook=_progress_hook)
        print()  # newline after progress
    except Exception as exc:
        print(f"\n  ERROR: download failed — {exc}")
        tmp_path.unlink(missing_ok=True)
        return False

    if expected_md5:
        actual = _md5(tmp_path)
        if actual != expected_md5:
            print(f"  ERROR: MD5 mismatch  expected={expected_md5}  got={actual}")
            tmp_path.unlink()
            return False
        print(f"  MD5 verified: {actual}")

    shutil.move(str(tmp_path), dest)
    size_mb = dest.stat().st_size / 1e6
    print(f"  Saved {size_mb:.1f} MB → {dest}")

    # Quick sanity: try loading as a torch checkpoint
    try:
        import torch
        ckpt = torch.load(dest, map_location="cpu")
        keys = list(ckpt.keys()) if isinstance(ckpt, dict) else ["<tensor>"]
        print(f"  Top-level keys: {keys[:6]}{'…' if len(keys) > 6 else ''}")
    except Exception as exc:
        print(f"  WARNING: could not inspect checkpoint: {exc}")

    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Download pretrained ingestion checkpoints")
    p.add_argument("--model",    choices=list(REGISTRY) + ["all"], default="all")
    p.add_argument("--out_dir",  type=Path, default=Path("weights"))
    p.add_argument("--force",    action="store_true", help="Re-download if file exists")
    args = p.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    models = list(REGISTRY) if args.model == "all" else [args.model]
    failed = []
    for model in models:
        ok = download_one(model, out_dir, force=args.force)
        if not ok:
            failed.append(model)

    print(f"\n{'─'*50}")
    print(f"Downloaded : {[m for m in models if m not in failed]}")
    if failed:
        print(f"Failed     : {failed}")
        print("\nIf a URL returns 404, the model zoo may have been reorganised.")
        print("Check the latest URLs at:")
        print("  PYSKL   : https://github.com/kennymckormick/pyskl/blob/main/MODEL_ZOO.md")
        print("  MMAction2: https://github.com/open-mmlab/mmaction2/blob/main/configs/skeleton/")
        sys.exit(1)


if __name__ == "__main__":
    main()
