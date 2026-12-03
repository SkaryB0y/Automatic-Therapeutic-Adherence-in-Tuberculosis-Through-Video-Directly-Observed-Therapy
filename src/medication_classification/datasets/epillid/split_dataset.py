"""
split_dataset.py — Train/val/test split with retrieval-awareness.

SPLIT STRATEGY
─────────────────────────────────────────────────────────────────────────────
Retrieval-eligible classes (4,610 — have both NIH ref + consumer images):
  70% → train    ~3,227 classes
  10% → val        ~461 classes
  20% → test       ~922 classes

Ref-only classes (8,388 — NIH ref only, no consumer photos):
  100% → train   (extra embedding supervision, no eval impact)

This means:
  - val and test are ONLY retrieval-eligible classes → clean evaluation
  - train has retrieval-eligible + ref-only → maximum supervision signal
  - No class identity leaks across splits

Labels are remapped per-split to 0..N-1 contiguous integers.
Two label spaces per split:
  "label"            — indexes into the full training set (all classes)
  "retrieval_label"  — indexes into retrieval-eligible classes only
                       used by the Recall@K evaluation loop
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[4] / "data" / "medication_classification" / "classification" / "ePillID_data"
CLASS_COL = "class_id"


def remap_labels(df: pd.DataFrame, col: str = "label") -> tuple[pd.DataFrame, dict]:
    """Encode class_id to contiguous 0..N-1 integer labels."""
    unique_classes = sorted(df[CLASS_COL].unique())
    mapping        = {cls: idx for idx, cls in enumerate(unique_classes)}
    df             = df.copy()
    df[col]        = df[CLASS_COL].map(mapping).astype("int64")
    return df, mapping


def split_dataset(
    train_ratio: float = 0.60,
    val_ratio:   float = 0.20,
    seed:        int   = 42,
) -> None:
    processed_csv   = DATA_ROOT / "processed" / "cleaned.csv"
    splits_dir      = DATA_ROOT / "splits"
    metadata_dir    = DATA_ROOT / "metadata"
    splits_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== LOADING DATA ==========")
    df = pd.read_csv(processed_csv)
    print(f"Total rows:      {len(df):,}")
    print(f"Total class_ids: {df[CLASS_COL].nunique():,}")

    # ──────────────────────────────────────────────────────────────────
    # 1. Separate retrieval-eligible from ref-only classes
    # ──────────────────────────────────────────────────────────────────
    retrieval_mask    = df["retrieval_eligible"] == True
    retrieval_classes = sorted(df[retrieval_mask][CLASS_COL].unique())
    ref_only_classes  = sorted(
        set(df[~retrieval_mask][CLASS_COL].unique()) - set(retrieval_classes)
    )

    print(f"\nRetrieval-eligible classes: {len(retrieval_classes):,}")
    print(f"Ref-only classes:           {len(ref_only_classes):,}")

    # ──────────────────────────────────────────────────────────────────
    # 2. Split retrieval-eligible classes into train/val/test
    # ──────────────────────────────────────────────────────────────────
    classes = np.array(retrieval_classes)
    rng     = np.random.default_rng(seed)
    rng.shuffle(classes)

    n         = len(classes)
    train_end = int(train_ratio * n)
    val_end   = int((train_ratio + val_ratio) * n)

    retrieval_train = set(classes[:train_end])
    retrieval_val   = set(classes[train_end:val_end])
    retrieval_test  = set(classes[val_end:])

    # ──────────────────────────────────────────────────────────────────
    # 3. All ref-only classes go to training
    # ──────────────────────────────────────────────────────────────────
    train_classes = retrieval_train | set(ref_only_classes)
    val_classes   = retrieval_val
    test_classes  = retrieval_test

    train_df = df[df[CLASS_COL].isin(train_classes)].copy()
    val_df   = df[df[CLASS_COL].isin(val_classes)].copy()
    test_df  = df[df[CLASS_COL].isin(test_classes)].copy()

    # ──────────────────────────────────────────────────────────────────
    # 4. Per-split label encoding
    # ──────────────────────────────────────────────────────────────────
    train_df, train_encoder = remap_labels(train_df, col="label")
    val_df,   val_encoder   = remap_labels(val_df,   col="label")
    test_df,  test_encoder  = remap_labels(test_df,  col="label")

    # Save splits
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir   / "val.csv",   index=False)
    test_df.to_csv(splits_dir  / "test.csv",  index=False)

    for name, enc in [("train", train_encoder), ("val", val_encoder), ("test", test_encoder)]:
        with open(metadata_dir / f"{name}_encoder.pkl", "wb") as f:
            pickle.dump(enc, f)

    # ──────────────────────────────────────────────────────────────────
    # 5. Sanity checks
    # ──────────────────────────────────────────────────────────────────
    print("\n========== SANITY CHECKS ==========")

    # No class leaks
    assert len(retrieval_train & retrieval_val)  == 0, "❌ Train/Val overlap!"
    assert len(retrieval_train & retrieval_test) == 0, "❌ Train/Test overlap!"
    assert len(retrieval_val   & retrieval_test) == 0, "❌ Val/Test overlap!"
    print("Class overlap: ✔ none")

    # Ref-only classes only in train
    ref_in_val  = set(ref_only_classes) & val_classes
    ref_in_test = set(ref_only_classes) & test_classes
    assert len(ref_in_val)  == 0, "❌ Ref-only classes leaked into val!"
    assert len(ref_in_test) == 0, "❌ Ref-only classes leaked into test!"
    print("Ref-only containment: ✔ all in train")

    # Val and test are purely retrieval-eligible
    assert all(val_df["retrieval_eligible"]),  "❌ Val contains ref-only rows!"
    assert all(test_df["retrieval_eligible"]), "❌ Test contains ref-only rows!"
    print("Val/test purity: ✔ retrieval-eligible only")

    # Label ranges
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        n_cls     = split_df[CLASS_COL].nunique()
        label_min = split_df["label"].min()
        label_max = split_df["label"].max()
        assert label_min == 0 and label_max == n_cls - 1, \
            f"❌ {name} labels not 0..N-1"
    print("Label ranges: ✔ all 0..N-1")

    # ──────────────────────────────────────────────────────────────────
    # 6. Statistics
    # ──────────────────────────────────────────────────────────────────
    print("\n========== SPLIT STATS ==========")
    for name, split_df, ret_classes in [
        ("Train", train_df, retrieval_train),
        ("Val",   val_df,   retrieval_val),
        ("Test",  test_df,  retrieval_test),
    ]:
        n_total   = len(split_df)
        n_cls     = split_df[CLASS_COL].nunique()
        n_ref_cls = len(set(ref_only_classes) & train_classes) if name == "Train" else 0
        n_ret_cls = len(ret_classes)
        n_ref_img = int(split_df["is_ref"].sum())
        n_con_img = int((~split_df["is_ref"].astype(bool)).sum())
        print(f"\n  {name}:")
        print(f"    Total images:          {n_total:,}")
        print(f"    Total classes:         {n_cls:,}")
        if name == "Train":
            print(f"      Retrieval-eligible:  {n_ret_cls:,}")
            print(f"      Ref-only (NIH):      {n_ref_cls:,}")
        print(f"    NIH ref images:        {n_ref_img:,}")
        print(f"    Consumer images:       {n_con_img:,}")

    print("\n  Samples/class in train:")
    desc = train_df[CLASS_COL].value_counts().describe()
    print(f"    min={desc['min']:.0f}  max={desc['max']:.0f}  "
          f"mean={desc['mean']:.1f}  std={desc['std']:.1f}")

    print("\n✔ Dataset split complete")


if __name__ == "__main__":
    split_dataset()