"""
src/adherence_confirmation/enrollment/pill_gallery.py

Build a small, per-patient pill retrieval gallery, scoped to only the NDC
codes a specific patient is prescribed — rather than retrieving against the
full multi-thousand-class ePillID gallery (gallery_{1shot,2shot,full}.csv
under retrieval/{train,val,test}/, which is a dataset-wide benchmarking
split, not a per-patient one). Lives here rather than in
medication_classification because it's specific to the adherence-confirmation
stage, not to pill-identification research.

A smaller, patient-scoped gallery means: a smaller FAISS index to embed and
search, and no risk of a query pill matching some other patient's unrelated
medication.

Usage:
    from adherence_confirmation.enrollment.pill_gallery import build_patient_gallery

    gallery_csv = build_patient_gallery(
        patient_id="p001",
        ndc_codes=["00002-3228", "00071-0155"],
    )
    # -> Embedder(model_name=..., gallery_csv=gallery_csv) picks this up directly
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DATA_ROOT   = Path(__file__).resolve().parents[3] / "data" / "medication_classification" / "classification" / "ePillID_data"
CLEANED_CSV = DATA_ROOT / "processed" / "cleaned.csv"
CUSTOM_ITEMS_DIR = DATA_ROOT / "custom_items"
CLASS_COL   = "class_id"


def build_patient_gallery(
    patient_id:  str,
    ndc_codes:   list[str],
    output_dir:  Optional[Path] = None,
    source_csv:  Path = CLEANED_CSV,
) -> Path:
    """
    Filter the master cleaned ePillID dataset down to reference images
    (is_ref=True) for exactly the given NDC codes, remap to a 0..N-1
    retrieval_label space, and save as a gallery CSV compatible with
    Embedder / build_retrieval_dataloader (same schema as
    build_retrieval_splits.py's gallery_*.csv outputs).

    Args:
        patient_id: Identifier used only for the output filename/log line.
        ndc_codes:  class_id values (e.g. "00002-3228") this patient is
                    prescribed. Every code must have at least one NIH
                    reference image in ePillID.
        output_dir: Where to save the gallery CSV. Defaults to
                    DATA_ROOT/retrieval/patients/.
        source_csv: The master cleaned dataset to filter from.

    Raises:
        ValueError: if any requested NDC code has zero reference images —
            those pills need external reference photos added to the source
            dataset (or an ad-hoc gallery row) before they can be enrolled.
    """
    if output_dir is None:
        output_dir = DATA_ROOT / "retrieval" / "patients"
    output_dir.mkdir(parents=True, exist_ok=True)

    df      = pd.read_csv(source_csv)
    gallery = df[df[CLASS_COL].isin(ndc_codes) & (df["is_ref"] == True)].copy()

    found   = set(gallery[CLASS_COL].unique())
    missing = [c for c in ndc_codes if c not in found]
    if missing:
        raise ValueError(
            f"No ePillID reference images for NDC code(s): {missing}. "
            f"Supply external reference photos for these pills before "
            f"enrolling patient '{patient_id}'."
        )

    class_list = sorted(found)
    label_map  = {cls: idx for idx, cls in enumerate(class_list)}
    gallery["retrieval_label"] = gallery[CLASS_COL].map(label_map).astype("int64")

    out_path = output_dir / f"gallery_patient_{patient_id}.csv"
    gallery.to_csv(out_path, index=False)

    print(f"[build_patient_gallery] Patient '{patient_id}': "
          f"{len(gallery)} reference image(s) across {len(class_list)} NDC "
          f"code(s) -> {out_path}")
    return out_path


def build_custom_gallery(
    patient_id: str,
    entries:    list[dict],
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Build a gallery CSV for custom/external items that have no ePillID NDC
    entry — e.g. a placebo/simulation item (a TicTac standing in for a pill)
    used to test the pipeline before real prescription data exists.

    Unlike build_patient_gallery(), this does NOT filter cleaned.csv — every
    row comes directly from the given entries, so there's no "does this NDC
    exist in ePillID" check to pass.

    Args:
        patient_id: Identifier used for the output filename.
        entries:    [{"class_id": str, "image_paths": list[str | Path]}, ...]
                    image_paths must live under DATA_ROOT (same convention
                    every other gallery CSV in this dataset uses — the
                    existing retrieval dataloader resolves image_path
                    relative to DATA_ROOT, not to an arbitrary location).
        output_dir: Defaults to DATA_ROOT/retrieval/patients/ (same
                    location build_patient_gallery() uses).

    Returns:
        Path to the saved gallery CSV — pass directly as Embedder(gallery_csv=...).
    """
    if output_dir is None:
        output_dir = DATA_ROOT / "retrieval" / "patients"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_root_resolved = DATA_ROOT.resolve()
    rows = []
    for label_idx, entry in enumerate(entries):
        class_id = entry["class_id"]
        for raw_path in entry["image_paths"]:
            img_path = Path(raw_path)
            if not img_path.exists():
                raise FileNotFoundError(f"Reference image not found: {img_path}")
            try:
                rel_path = img_path.resolve().relative_to(data_root_resolved)
            except ValueError:
                raise ValueError(
                    f"{img_path} must live under DATA_ROOT ({DATA_ROOT}) so the "
                    f"existing retrieval dataloader (which resolves image_path "
                    f"relative to DATA_ROOT) can find it."
                )
            rows.append({
                "image_path":      rel_path.as_posix(),
                "class_id":        class_id,
                "is_ref":          True,
                "retrieval_label": label_idx,
            })

    gallery  = pd.DataFrame(rows)
    out_path = output_dir / f"gallery_patient_{patient_id}.csv"
    gallery.to_csv(out_path, index=False)

    n_items = len(entries)
    print(f"[build_custom_gallery] Patient '{patient_id}': "
          f"{len(gallery)} reference image(s) across {n_items} custom item(s) "
          f"-> {out_path}")
    return out_path
