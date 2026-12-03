"""
clean_csv.py — EPillID unified dataset construction.

DATA SOURCES
─────────────────────────────────────────────────────────────────────────────
1. segmented_nih_pills_224/     — NIH reference scans
   • 25,996 images · 12,998 classes · exactly 2 per class (front + back)
   • Labels encoded directly in filename: {labeler}-{product}_{part}_{side}
   • No CSV needed — parsed entirely from filenames
   • is_ref = True

2. fcn_mix_weight/{dc_224,dr_224}/  — consumer photos (phone camera)
   • 3,728 images · 4,610 classes
   • Labelled in all_labels.csv via label_code_id + prod_code_id
   • is_ref = False

CLASS IDENTITY
─────────────────────────────────────────────────────────────────────────────
class_id = zero-padded labeler (5 digits) + "-" + zero-padded product (4 digits)
  e.g.  "0002-3228"  (NIH filename)
     →  class_id = "00002-3228"

This is the natural granularity of both sources:
  - NIH filenames are ALREADY at labeler-product level (no package code)
  - CSV label_code_id / prod_code_id map directly to this format

SPLIT STRATEGY
─────────────────────────────────────────────────────────────────────────────
  Retrieval-eligible (4,610 classes):  both NIH ref + consumer images exist
    → split into train / val / test for full evaluation

  Ref-only (8,388 classes):  NIH scan exists, no consumer photo
    → assigned entirely to TRAINING as extra embedding supervision
    → NOT included in val/test (no query images to evaluate against)

OUTPUT
─────────────────────────────────────────────────────────────────────────────
  processed/cleaned.csv         all 29,724 images with unified schema
  metadata/global_classes.pkl   all 12,998 class_ids
  metadata/retrieval_classes.pkl  4,610 class_ids eligible for retrieval eval
  metadata/ndc_grouping_map.pkl   class_id → original pilltype_ids (traceability)
"""

import re
import pandas as pd
import pickle
from pathlib import Path

DATA_ROOT    = Path(__file__).resolve().parents[4] / "data" / "medication_classification" / "classification" / "ePillID_data"
NIH_DIR      = DATA_ROOT / "classification_data" / "segmented_nih_pills_224"
CONSUMER_DIR = DATA_ROOT / "classification_data" / "fcn_mix_weight"
RAW_CSV      = DATA_ROOT / "all_labels.csv"

# Filename pattern for NIH images: {labeler}-{product}_{part}_{side}
NIH_PATTERN = re.compile(r"^(?P<labeler>\d+)-(?P<product>\d+)_(?P<part>\d+)_(?P<side>\d+)$")


def build_class_id(labeler: str | int, product: str | int) -> str:
    """
    Build a canonical class_id from labeler and product NDC codes.
    Always zero-pads: labeler → 5 digits, product → 4 digits.
    e.g. labeler=2, product=3228 → "00002-3228"
    """
    return f"{str(int(labeler)).zfill(5)}-{str(int(product)).zfill(4)}"


def load_nih_refs() -> pd.DataFrame:
    """
    Parse all NIH reference images from filenames.
    No CSV required — labels are fully encoded in the filename.

    Returns DataFrame with unified schema columns.
    """
    print("  Scanning NIH directory...")
    records = []
    failures = []

    for f in NIH_DIR.glob("*.jpg"):
        m = NIH_PATTERN.match(f.stem)
        if not m:
            failures.append(f.stem)
            continue

        labeler  = m.group("labeler")
        product  = m.group("product")
        side_int = int(m.group("side"))   # 0 = front, 1 = back

        records.append({
            "image_path":    str(f.relative_to(DATA_ROOT).as_posix()),
            "class_id":      build_class_id(labeler, product),
            "label_code_id": int(labeler),
            "prod_code_id":  int(product),
            "is_ref":        True,
            "is_front":      side_int == 0,   # side 0 = front, side 1 = back
            "is_new":        False,
            "pilltype_id":   None,            # not available from NIH filenames
        })

    if failures:
        print(f"  ⚠ {len(failures)} NIH filenames failed to parse — check pattern")
        for s in failures[:5]:
            print(f"    {s}")

    df = pd.DataFrame(records)
    print(f"  Parsed: {len(df):,} images · {df['class_id'].nunique():,} classes")
    return df


def load_consumer_images() -> pd.DataFrame:
    """
    Load consumer images from all_labels.csv (fcn_mix_weight/ subfolders).
    Filters to is_ref=False rows only.

    Builds class_id from label_code_id + prod_code_id to match NIH format.
    """
    print("  Loading all_labels.csv...")
    df = pd.read_csv(RAW_CSV)

    # Consumer only
    df = df[df["is_ref"] == False].copy()

    # Fix image paths
    df["image_path"] = df["image_path"].map(
        lambda x: str((Path("classification_data") / Path(str(x))).as_posix())
    )

    # Validate files on disk
    exists_mask = df["image_path"].map(lambda x: (DATA_ROOT / x).exists())
    n_missing   = (~exists_mask).sum()
    if n_missing > 0:
        print(f"  ⚠ {n_missing} consumer images missing from disk — dropped")
    df = df[exists_mask].copy()

    # Build unified class_id
    df["label_code_id"] = pd.to_numeric(df["label_code_id"], errors="coerce")
    df["prod_code_id"]  = pd.to_numeric(df["prod_code_id"],  errors="coerce")
    df = df.dropna(subset=["label_code_id", "prod_code_id"])
    df["class_id"] = df.apply(
        lambda r: build_class_id(r["label_code_id"], r["prod_code_id"]), axis=1
    )

    # Keep unified schema columns
    df = df[[
        "image_path", "class_id", "label_code_id", "prod_code_id",
        "is_ref", "is_front", "is_new", "pilltype_id",
    ]].copy()

    print(f"  Loaded:  {len(df):,} images · {df['class_id'].nunique():,} classes")
    return df


def clean_epillid(min_consumer_per_class: int = 1) -> None:
    processed_dir = DATA_ROOT / "processed"
    metadata_dir  = DATA_ROOT / "metadata"
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────
    # 1. Load both sources
    # ──────────────────────────────────────────────────────────────────
    print("\n========== LOADING SOURCES ==========")
    print("NIH reference images:")
    nih_df      = load_nih_refs()
    print("Consumer images:")
    consumer_df = load_consumer_images()

    # ──────────────────────────────────────────────────────────────────
    # 2. Analyse class overlap
    # ──────────────────────────────────────────────────────────────────
    print("\n========== CLASS OVERLAP ANALYSIS ==========")
    nih_classes      = set(nih_df["class_id"])
    consumer_classes = set(consumer_df["class_id"])
    both_classes     = nih_classes & consumer_classes
    ref_only_classes = nih_classes - consumer_classes
    orphan_classes   = consumer_classes - nih_classes   # consumer with no NIH scan

    print(f"NIH classes:                    {len(nih_classes):,}")
    print(f"Consumer classes:               {len(consumer_classes):,}")
    print(f"Retrieval-eligible (both):      {len(both_classes):,}  ← gallery + query eval")
    print(f"Ref-only (NIH, no consumer):    {len(ref_only_classes):,}  ← extra training supervision")
    print(f"Orphaned consumer (no NIH ref): {len(orphan_classes):,}  ← excluded (no gallery)")

    if orphan_classes:
        print(f"\n  Orphaned consumer class_ids (first 10):")
        for c in sorted(orphan_classes)[:10]:
            print(f"    {c}")

    # ──────────────────────────────────────────────────────────────────
    # 3. Filter consumer orphans — no NIH ref means no gallery for retrieval
    #    and no reliable label source. Exclude them.
    # ──────────────────────────────────────────────────────────────────
    consumer_df = consumer_df[consumer_df["class_id"].isin(nih_classes)].copy()

    # ──────────────────────────────────────────────────────────────────
    # 4. Enforce minimum consumer samples for retrieval-eligible classes
    #    Classes with zero consumer images are still valid for training
    #    (ref-only classes); only retrieval-eligible classes need >= 1
    # ──────────────────────────────────────────────────────────────────
    consumer_counts = consumer_df["class_id"].value_counts()
    valid_retrieval = set(
        consumer_counts[consumer_counts >= min_consumer_per_class].index
    )
    print(f"\nRetrieval-eligible after min_consumer={min_consumer_per_class}: "
          f"{len(valid_retrieval):,}")

    # ──────────────────────────────────────────────────────────────────
    # 5. Merge — NIH (all classes) + consumer (retrieval-eligible only)
    # ──────────────────────────────────────────────────────────────────
    consumer_filtered = consumer_df[consumer_df["class_id"].isin(valid_retrieval)].copy()
    merged_df = pd.concat([nih_df, consumer_filtered], ignore_index=True)

    print(f"\n========== MERGED DATASET ==========")
    print(f"NIH ref rows:              {len(nih_df):,}")
    print(f"Consumer rows (filtered):  {len(consumer_filtered):,}")
    print(f"Total rows:                {len(merged_df):,}")
    print(f"Total classes:             {merged_df['class_id'].nunique():,}")
    print(f"  Retrieval-eligible:      {len(valid_retrieval):,}")
    print(f"  Ref-only (train only):   {len(ref_only_classes):,}")

    # ──────────────────────────────────────────────────────────────────
    # 6. Mark retrieval eligibility — used by split_dataset.py to decide
    #    which classes go to val/test vs training only
    # ──────────────────────────────────────────────────────────────────
    merged_df["retrieval_eligible"] = merged_df["class_id"].isin(valid_retrieval)

    # ──────────────────────────────────────────────────────────────────
    # 7. Final column order
    # ──────────────────────────────────────────────────────────────────
    merged_df = merged_df[[
        "image_path",
        "class_id",              # primary identifier — NDC labeler-product
        "pilltype_id",           # original CSV identifier (None for NIH-only rows)
        "label_code_id",         # NDC labeler — auxiliary supervision candidate
        "prod_code_id",          # NDC product — auxiliary supervision candidate
        "is_ref",                # True = NIH ref scan, False = consumer photo
        "is_front",              # True = front face, False = back face
        "is_new",
        "retrieval_eligible",    # True = has both ref + consumer images
    ]].reset_index(drop=True)

    # ──────────────────────────────────────────────────────────────────
    # 8. Distribution statistics
    # ──────────────────────────────────────────────────────────────────
    print("\n========== CLASS DISTRIBUTION ==========")
    all_counts     = merged_df["class_id"].value_counts()
    ret_counts     = merged_df[merged_df["retrieval_eligible"]]["class_id"].value_counts()
    print(f"All classes — samples/class:")
    print(f"  min={all_counts.min()}  max={all_counts.max()}  "
          f"mean={all_counts.mean():.1f}  median={all_counts.median():.0f}")
    print(f"Retrieval-eligible — samples/class:")
    print(f"  min={ret_counts.min()}  max={ret_counts.max()}  "
          f"mean={ret_counts.mean():.1f}  median={ret_counts.median():.0f}")

    # ──────────────────────────────────────────────────────────────────
    # 9. Save
    # ──────────────────────────────────────────────────────────────────
    output_csv = processed_dir / "cleaned.csv"
    merged_df.to_csv(output_csv, index=False)

    all_classes        = sorted(merged_df["class_id"].unique().tolist())
    retrieval_classes  = sorted(valid_retrieval)
    ref_only_list      = sorted(ref_only_classes - (nih_classes - valid_retrieval))

    with open(metadata_dir / "global_classes.pkl", "wb") as f:
        pickle.dump(all_classes, f)
    with open(metadata_dir / "retrieval_classes.pkl", "wb") as f:
        pickle.dump(retrieval_classes, f)

    # Traceability: class_id → list of original pilltype_ids merged into it
    grouping_map = (
        merged_df.dropna(subset=["pilltype_id"])
        .groupby("class_id")["pilltype_id"]
        .apply(lambda x: sorted(x.unique().tolist()))
        .to_dict()
    )
    with open(metadata_dir / "ndc_grouping_map.pkl", "wb") as f:
        pickle.dump(grouping_map, f)

    print(f"\n========== SAVED ==========")
    print(f"  processed/cleaned.csv              {len(merged_df):,} rows")
    print(f"  metadata/global_classes.pkl        {len(all_classes):,} classes")
    print(f"  metadata/retrieval_classes.pkl     {len(retrieval_classes):,} classes")
    print(f"  metadata/ndc_grouping_map.pkl      traceability map")
    print(f"\n✔ Cleaning pipeline complete\n")


if __name__ == "__main__":
    clean_epillid()