"""
build_retrieval_splits.py — Retrieval evaluation sets.

For val and test splits:
  gallery = NIH reference images (is_ref=True)
  query   = consumer images      (is_ref=False)

Both sets are ALWAYS retrieval-eligible (both NIH ref + consumer exist)
because split_dataset.py guarantees val/test contain only such classes.

For the train split we build a gallery/query set over the retrieval-eligible
training classes only — used for in-distribution sanity checks.

Few-shot galleries are built at k = 1 and 2.
With NIH images, every class has exactly 2 ref images (front + back),
so k=1 = one face only, k=2 = both faces (full gallery).
"""

import pandas as pd
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[4] / "data" / "medication_classification" / "classification" / "ePillID_data"
CLASS_COL = "class_id"


def split_gallery_query(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gallery = df[df["is_ref"] == True].copy()
    query   = df[df["is_ref"] == False].copy()
    return gallery, query


def build_few_shot_gallery(gallery_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    Sample up to k NIH reference images per class.

    Since every class has exactly 2 ref images (front + back):
      k=1 → one face (harder — model sees only one angle)
      k=2 → both faces (easier — model sees front + back)

    For fair comparison across experiments, always use the same
    random_state so gallery composition is reproducible.
    """
    samples = []
    for _, group in gallery_df.groupby(CLASS_COL):
        n = min(len(group), k)
        samples.append(group.sample(n=n, replace=False, random_state=42))
    few    = pd.concat(samples, ignore_index=True)
    counts = few[CLASS_COL].value_counts()
    print(f"    {k}-shot: {len(few)} images · "
          f"min={counts.min()} max={counts.max()} mean={counts.mean():.2f} per class")
    return few


def remap_retrieval_labels(
    gallery: pd.DataFrame,
    query:   pd.DataFrame,
    common:  set,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Remap class_id to 0..N-1 within the retrieval split.
    Gallery and query share the same label space so cosine similarity
    lookups can use integer label tensors directly.
    """
    class_list = sorted(common)
    label_map  = {cls: idx for idx, cls in enumerate(class_list)}
    gallery    = gallery.copy()
    query      = query.copy()
    gallery["retrieval_label"] = gallery[CLASS_COL].map(label_map).astype("int64")
    query["retrieval_label"]   = query[CLASS_COL].map(label_map).astype("int64")
    return gallery, query, label_map


def process_split(split_name: str) -> None:
    input_csv  = DATA_ROOT / "splits" / f"{split_name}.csv"
    output_dir = DATA_ROOT / "retrieval" / split_name
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)

    # For train: only use retrieval-eligible rows
    if split_name == "train":
        df = df[df["retrieval_eligible"] == True].copy()
        print(f"\n[train] Using retrieval-eligible rows only: {len(df):,}")

    gallery, query = split_gallery_query(df)

    g_classes = set(gallery[CLASS_COL])
    q_classes = set(query[CLASS_COL])
    common    = g_classes & q_classes

    dropped_g = g_classes - common
    dropped_q = q_classes - common
    if dropped_g:
        print(f"  ⚠ [{split_name}] {len(dropped_g)} gallery classes have no consumer query")
    if dropped_q:
        print(f"  ⚠ [{split_name}] {len(dropped_q)} query classes have no NIH ref — dropped")

    gallery = gallery[gallery[CLASS_COL].isin(common)].copy()
    query   = query[query[CLASS_COL].isin(common)].copy()

    gallery, query, label_map = remap_retrieval_labels(gallery, query, common)

    # Assertions
    assert len(gallery) > 0,       f"❌ [{split_name}] Empty gallery"
    assert len(query) > 0,         f"❌ [{split_name}] Empty query"
    assert set(query[CLASS_COL]).issubset(set(gallery[CLASS_COL])), \
        f"❌ [{split_name}] Query classes missing from gallery"
    assert gallery["retrieval_label"].min() == 0

    coverage    = len(common) / max(len(q_classes), 1)
    avg_ref     = len(gallery) / max(len(common), 1)

    print(f"\n  ========== {split_name.upper()} ==========")
    print(f"  Gallery images:      {len(gallery):,}")
    print(f"  Query images:        {len(query):,}")
    print(f"  Classes:             {len(common):,}")
    print(f"  Avg ref imgs/class:  {avg_ref:.2f}  (2.0 = full front+back gallery)")
    print(f"  Eval coverage:       {coverage:.1%}")
    if coverage < 1.0:
        print(f"  ⚠ Coverage < 100% — some query classes dropped")

    # Save full gallery + query
    gallery.to_csv(output_dir / "gallery_full.csv", index=False)
    query.to_csv(output_dir   / "query.csv",         index=False)

    # Save few-shot galleries
    # k=1: front face only (hardest — one angle)
    # k=2: front + back (full NIH gallery per class)
    print(f"  Few-shot galleries:")
    for k in [1, 2]:
        few = build_few_shot_gallery(gallery, k)
        few.to_csv(output_dir / f"gallery_{k}shot.csv", index=False)

    # Save label map for this split
    import pickle
    with open(output_dir / "retrieval_label_map.pkl", "wb") as f:
        pickle.dump(label_map, f)

    print(f"\n  ✔ Saved to {output_dir}")


if __name__ == "__main__":
    process_split("train")
    process_split("val")
    process_split("test")