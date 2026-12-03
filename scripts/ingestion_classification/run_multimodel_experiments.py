"""
scripts/ingestion_classification/run_multimodel_experiments.py

Multi-model cascade/inverted-cascade strategy evaluation for ingestion
classification, generalised across all three models (ST-GCN++, 2s-AGCN,
PoseC3D) — no model is privileged as "the one being fixed".

For every ordered pair (gate, main) of distinct models, evaluates two
strategies on the held-out test split (no training):
  cascade_<gate>_<main>   — <gate> binary gate  → <main> 3-class classifier
  inverted_<main>_<gate>  — <main> 3-class      → <gate> binary confirmation

With 3 models this is 3 pairs x 2 orderings x 2 strategies = 12 configs.
Ensemble-weight analysis (weighted softmax averaging across all three) lives
entirely in sweep_ensemble_weights.py / ensemble_sweep_analysis.ipynb — not
duplicated here.

Each configuration's results are saved to:
  /workspace/experiments/ingestion/multimodel/<config_name>/results.json

The JSON schema matches the existing evaluator.py output so notebooks can
read it with the same `load_json` + `per_class` pattern.

Public helpers (used by sweep_ensemble_weights.py):
  load_3class_probs()      — run 3-class inference for all three models
  run_ensemble_from_probs() — build one ensemble result dict for a weight config

Usage:
  docker compose run --rm stgcnpp_train python scripts/run_multimodel_experiments.py
  docker compose run --rm stgcnpp_train python scripts/run_multimodel_experiments.py \\
      --batch_size 64 --heatmap_size 48
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from ingestion_classification.models.stgcnpp             import STGCNPlusPlus
from ingestion_classification.models.agcn2s              import TwoStreamAGCN
from ingestion_classification.models.posec3d             import PoseC3D
from ingestion_classification.datasets.landmark_dataset  import (
    build_loader, compute_bone_stream, generate_heatmaps,
)
from ingestion_classification.training.evaluator         import (
    find_best_pt, load_weights, compute_f1,
)
from ingestion_classification.analysis_utils             import (
    MODEL_KEYS, DISPLAY, prettify_config_name,
)

# ── Workspace paths ────────────────────────────────────────────────────────────
DATA_ROOT       = Path("/workspace/data")
ANN_FILE        = DATA_ROOT / "annotations_cross_subject.pkl"
EXPERIMENTS_DIR = Path("/workspace/experiments/ingestion")
MULTIMODEL_DIR  = EXPERIMENTS_DIR / "multimodel"

_HEATMAP_SIZE: int = 48   # overridden by --heatmap_size


# ── Forward functions (identical to evaluate_test_set.py) ─────────────────────

def _stgcnpp_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x)

def _agcn2s_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(x, compute_bone_stream(x))

def _posec3d_fwd(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return m(generate_heatmaps(x, H=_HEATMAP_SIZE, W=_HEATMAP_SIZE))


REGISTRY: dict[str, dict] = {
    "stgcnpp": {
        "display":    "ST-GCN++",
        "cls_3class": lambda: STGCNPlusPlus(num_classes=3),
        "cls_binary": lambda: STGCNPlusPlus(num_classes=2),
        "forward":    _stgcnpp_fwd,
    },
    "agcn2s": {
        "display":    "2s-AGCN",
        "cls_3class": lambda: TwoStreamAGCN(num_classes=3),
        "cls_binary": lambda: TwoStreamAGCN(num_classes=2),
        "forward":    _agcn2s_fwd,
    },
    "posec3d": {
        "display":    "PoseC3D",
        "cls_3class": lambda: PoseC3D(num_classes=3),
        "cls_binary": lambda: PoseC3D(num_classes=2),
        "forward":    _posec3d_fwd,
    },
}


# ── Inference helpers ──────────────────────────────────────────────────────────

@torch.no_grad()
def collect_probs(
    model:      nn.Module,
    forward_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    loader,
    device:     torch.device,
    use_amp:    bool,
) -> tuple[np.ndarray, float]:
    """Run model over the full loader, ignoring labels.

    Returns:
        probs        : (N, n_classes) float32 softmax probabilities
        ms_per_sample: elapsed wall-clock ms per clip (includes data transfers)
    """
    model.eval()
    batches: list[np.ndarray] = []
    t0 = time.time()
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = forward_fn(model, x)
        batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    elapsed = time.time() - t0
    probs = np.concatenate(batches, axis=0)
    return probs, elapsed * 1000.0 / max(len(probs), 1)


def collect_gt(loader) -> np.ndarray:
    """Collect ground-truth labels as (N,) int64 array."""
    return np.concatenate([y.numpy() for _, y in loader], axis=0).astype(np.int64)


# ── Strategy: Cascade (binary gate → 3-class classifier) ──────────────────────

def strategy_cascade(
    gate_bin_probs:   np.ndarray,
    cls_3class_probs: np.ndarray,
) -> tuple[np.ndarray, int, int, int]:
    """
    Binary gate → 3-class classifier.

    gate_bin_probs   : (N, 2)  — [background=0, intake=1]
    cls_3class_probs : (N, 3)  — [background=0, eating=1, drinking=2]

    Decision logic per clip:
      - gate predicts background  → final = background (Stage 2 not reached)
      - gate predicts intake AND 3-class predicts eating/drinking
                                  → final = 3-class prediction
      - gate predicts intake AND 3-class predicts background (disagreement)
                                  → final = argmax(eating, drinking) from 3-class
                                    (logged as disagreement, NOT silently dropped)

    Returns (final_preds, gate_pass_count, gate_filter_count, disagreement_count).
    """
    gate_preds = np.argmax(gate_bin_probs,   axis=1)  # 0=bg, 1=intake
    cls_preds  = np.argmax(cls_3class_probs, axis=1)  # 0=bg, 1=eat, 2=drink
    # Fallback for disagreements: eating vs drinking only (ignore background column)
    cls_nongbg = np.argmax(cls_3class_probs[:, 1:], axis=1) + 1  # 1 or 2

    gate_filtered = gate_preds == 0
    gate_passed   = ~gate_filtered
    disagreement  = gate_passed & (cls_preds == 0)

    final_preds = np.where(
        gate_filtered, 0,
        np.where(disagreement, cls_nongbg, cls_preds),
    ).astype(np.int64)

    return (
        final_preds,
        int(gate_passed.sum()),
        int(gate_filtered.sum()),
        int(disagreement.sum()),
    )


# ── Strategy: Inverted cascade (3-class → binary confirmation) ────────────────

def strategy_inv_cascade(
    cls_3class_probs:  np.ndarray,
    confirm_bin_probs: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """
    3-class classifier → binary confirmation gate.

    Clips predicted background by Stage 1 are immediately finalised.
    For clips predicted eating or drinking, the binary model either:
      - confirms intake (1) → keep Stage 1 prediction unchanged
      - vetoes with background (0) → override to background

    Returns (final_preds, stage1_positive_count, binary_override_count).
    """
    stage1_preds     = np.argmax(cls_3class_probs,  axis=1)  # 0=bg, 1=eat, 2=drink
    binary_preds     = np.argmax(confirm_bin_probs, axis=1)  # 0=bg, 1=intake

    stage1_positive  = stage1_preds != 0
    binary_overrides = stage1_positive & (binary_preds == 0)

    final_preds = np.where(binary_overrides, 0, stage1_preds).astype(np.int64)
    return (
        final_preds,
        int(stage1_positive.sum()),
        int(binary_overrides.sum()),
    )


# ── Strategy: Weighted ensemble ───────────────────────────────────────────────

def strategy_ensemble(
    probs_list: list[np.ndarray],
    weights:    list[float],
) -> np.ndarray:
    """Weighted average of (N, 3) softmax arrays. Weights are normalised internally."""
    w = np.array(weights, dtype=np.float64)
    w /= w.sum()
    combined = sum(wi * pi for wi, pi in zip(w, probs_list))
    return np.argmax(combined, axis=1).astype(np.int64)


# ── Result builder ─────────────────────────────────────────────────────────────

def build_result(
    config_name:   str,
    preds:         np.ndarray,
    gt_3class:     np.ndarray,
    ms_per_sample: float,
    extra:         dict | None = None,
) -> dict:
    """Build a results dict that matches the evaluator.py JSON schema."""
    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(gt_3class, preds):
        cm[int(t), int(p)] += 1

    n_test   = int(cm.sum())
    overall  = float(cm.diagonal().sum()) / max(n_test, 1)
    support  = cm.sum(axis=1)
    acc      = cm.diagonal() / np.maximum(support, 1).astype(np.float64)
    f1_per, f1_macro = compute_f1(cm)
    names    = ["background", "eating", "drinking"]

    result: dict = {
        "config_name":  config_name,
        "label_mode":   "3class",
        "n_test":       n_test,
        "overall_acc":  round(float(overall), 6),
        "per_class": [
            {
                "class":    names[i],
                "accuracy": round(float(acc[i]), 6),
                "f1":       round(float(f1_per[i]), 6),
                "support":  int(support[i]),
                "correct":  int(cm[i, i]),
            }
            for i in range(3)
        ],
        "confusion_matrix": cm.tolist(),
        "f1_macro":         round(float(f1_macro), 6),
        "ms_per_sample":    round(float(ms_per_sample), 3),
    }
    if extra:
        result.update(extra)
    return result


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Multi-model ingestion strategy evaluation")
    p.add_argument("--batch_size",   type=int, default=32)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--heatmap_size", type=int, default=48,
                   help="PoseC3D heatmap H=W — must match training (default 48)")
    return p.parse_args()


# ── Summary printer ────────────────────────────────────────────────────────────

def print_summary(
    configs:        dict[str, dict],
    baseline_jsons: dict[str, dict] | None = None,
) -> None:
    w = [30, 8, 9, 10, 8, 8, 6]
    fmt = ("  {:<" + str(w[0]) + "}  {:>" + str(w[1]) + "}  {:>" + str(w[2]) + "}"
           "  {:>" + str(w[3]) + "}  {:>" + str(w[4]) + "}  {:>" + str(w[5]) + "}"
           "  {:>" + str(w[6]) + "}")
    sep = "  " + "  ".join("-" * ww for ww in w)

    print(f"\n{'='*99}")
    print("  MULTI-MODEL STRATEGY EVALUATION — TEST SET  "
          "(3-class: background / eating / drinking)")
    print(f"{'='*99}")
    print(fmt.format("Config", "Ovl Acc", "Eat Rec", "Drink Rec",
                     "BG Acc", "MacroF1", "ms/s"))
    print(sep)

    def _row(label: str, r: dict) -> None:
        pc = {c["class"]: c for c in r["per_class"]}
        print(fmt.format(
            label,
            f"{r['overall_acc']*100:.2f}%",
            f"{pc['eating']['accuracy']*100:.1f}%",
            f"{pc['drinking']['accuracy']*100:.1f}%",
            f"{pc['background']['accuracy']*100:.2f}%",
            f"{r['f1_macro']*100:.2f}%",
            f"{r['ms_per_sample']:.1f}",
        ))

    if baseline_jsons:
        for key in MODEL_KEYS:
            if key in baseline_jsons:
                _row(f"{DISPLAY[key]} (standalone)", baseline_jsons[key])
        print(sep)
    for cfg_name, result in configs.items():
        _row(prettify_config_name(cfg_name), result)
    print()


# ── Sweep-friendly helpers (used by sweep_ensemble_weights.py) ────────────────

def load_3class_probs(
    test_loader,
    device:  torch.device,
    use_amp: bool,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Run 3-class inference for all three models; return (probs_dict, ms_dict).

    Loads each model once and discards it after inference so the sweep script
    can iterate over weight grids without repeating the expensive forward pass.
    Keys: "stgcnpp_3class", "agcn2s_3class", "posec3d_3class".
    """
    probs: dict[str, np.ndarray] = {}
    ms:    dict[str, float]      = {}
    for key, cfg in REGISTRY.items():
        tag = f"{key}_3class"
        wt  = find_best_pt(EXPERIMENTS_DIR, key, "3class")
        if wt is None:
            print(f"  [{tag}] no best.pt found — skipping")
            continue
        model = cfg["cls_3class"]().to(device)
        load_weights(model, wt, device)
        rel = wt.relative_to(EXPERIMENTS_DIR)
        print(f"  [{tag}] loaded {rel}  → inferring...", end="", flush=True)
        p, m = collect_probs(model, cfg["forward"], test_loader, device, use_amp)
        probs[tag] = p
        ms[tag]    = m
        print(f"  {m:.2f} ms/sample")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return probs, ms


def run_ensemble_from_probs(
    all_probs: dict[str, np.ndarray],
    all_ms:    dict[str, float],
    gt_3class: np.ndarray,
    weights:   dict[str, float],
) -> dict:
    """Build one ensemble result dict for a given weight configuration.

    Weights are normalised internally before averaging; the stored result
    contains the normalised values so they always sum to 1.

    Args:
        all_probs: requires "stgcnpp_3class", "agcn2s_3class", "posec3d_3class".
        all_ms:    same keys — ms/sample from the inference pass.
        gt_3class: (N,) ground-truth labels (0=bg, 1=eat, 2=drk).
        weights:   {"stgcnpp": w1, "agcn2s": w2, "posec3d": w3}; unnormalised ok.
    """
    ens_keys = ["stgcnpp_3class", "agcn2s_3class", "posec3d_3class"]
    preds = strategy_ensemble(
        [all_probs[k] for k in ens_keys],
        [weights["stgcnpp"], weights["agcn2s"], weights["posec3d"]],
    )
    ms      = sum(all_ms[k] for k in ens_keys)
    total_w = sum(weights.values())
    norm_w  = {k: round(v / total_w, 6) for k, v in weights.items()}
    return build_result("ensemble", preds, gt_3class, ms, extra={
        "strategy": "ensemble",
        "models":   ["ST-GCN++ (3-class)", "2s-AGCN (3-class)", "PoseC3D (3-class)"],
        "weights":  norm_w,
    })


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if not ANN_FILE.exists():
        raise FileNotFoundError(f"Annotation file not found: {ANN_FILE}")

    global _HEATMAP_SIZE
    _HEATMAP_SIZE = args.heatmap_size

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"\nDevice      : {device}")
    print(f"AMP         : {use_amp}")
    print(f"Output dir  : {MULTIMODEL_DIR}")

    kw = dict(data_root=DATA_ROOT, ann_file=ANN_FILE,
              batch_size=args.batch_size, num_workers=args.num_workers)

    # One DataLoader is enough — all models share the same x tensors.
    # (label_mode only affects y, which collect_probs ignores.)
    test_loader, _ = build_loader(**kw, split="test", label_mode="3class")

    print("\nCollecting 3-class ground-truth labels...")
    gt_3class = collect_gt(test_loader)
    N = len(gt_3class)
    print(f"  {N:,} test clips")

    # ── Run each model once, store per-clip softmax probabilities ─────────────
    print("\n=== Per-model inference pass ===")
    all_probs: dict[str, np.ndarray] = {}
    all_ms:    dict[str, float]      = {}

    for key, cfg in REGISTRY.items():
        for mode, cls_key in [("3class", "cls_3class"), ("binary", "cls_binary")]:
            tag = f"{key}_{mode}"
            wt  = find_best_pt(EXPERIMENTS_DIR, key, mode)
            if wt is None:
                print(f"  [{tag}] no best.pt found — skipping")
                continue

            model = cfg[cls_key]().to(device)
            load_weights(model, wt, device)
            rel = wt.relative_to(EXPERIMENTS_DIR)
            print(f"  [{tag}] loaded {rel}  → inferring...", end="", flush=True)

            probs, ms = collect_probs(model, cfg["forward"], test_loader, device, use_amp)
            all_probs[tag] = probs
            all_ms[tag]    = ms
            print(f"  {ms:.2f} ms/sample")

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ── Check all required keys are present ───────────────────────────────────
    required = [f"{k}_{mode}" for k in MODEL_KEYS for mode in ("3class", "binary")]
    missing = [k for k in required if k not in all_probs]
    if missing:
        print(f"\nWARNING: Missing probability arrays: {missing}")
        print("Some strategies may be skipped.")

    # ── Apply strategies and build result dicts ───────────────────────────────
    # For every ordered (gate, main) pair of distinct models: gate's binary head
    # either filters first (cascade) or confirms/vetoes after main classifies
    # first (inverted). 3 models -> 3 pairs x 2 orderings x 2 strategies = 12.
    print("\n=== Applying strategies ===")
    configs: dict[str, dict] = {}

    for gate_key, main_key in itertools.permutations(MODEL_KEYS, 2):
        gate_bin_key = f"{gate_key}_binary"
        main_cls_key = f"{main_key}_3class"
        if gate_bin_key not in all_probs or main_cls_key not in all_probs:
            print(f"  [skip] {gate_key}->{main_key}: missing {gate_bin_key} or {main_cls_key}")
            continue

        # cascade_<gate>_<main>: gate binary filters first, main 3-class classifies survivors.
        cascade_name = f"cascade_{gate_key}_{main_key}"
        preds, gate_pass, gate_filt, disag = strategy_cascade(
            all_probs[gate_bin_key], all_probs[main_cls_key],
        )
        ms = all_ms[gate_bin_key] + all_ms[main_cls_key] * (gate_pass / N)
        configs[cascade_name] = build_result(cascade_name, preds, gt_3class, ms, extra={
            "strategy":              "cascade",
            "stage1":                f"{DISPLAY[gate_key]} (binary)",
            "stage2":                f"{DISPLAY[main_key]} (3-class)",
            "gate_pass_count":       gate_pass,
            "gate_filter_count":     gate_filt,
            "disagreement_count":    disag,
            "stage1_ms_per_sample":  round(all_ms[gate_bin_key], 3),
            "stage2_ms_per_sample":  round(all_ms[main_cls_key], 3),
        })
        print(f"  {prettify_config_name(cascade_name):<32} gate_pass={gate_pass:,}"
              f"  filtered={gate_filt:,}  disagreements={disag:,}")

        # inverted_<main>_<gate>: main 3-class classifies first, gate binary confirms/vetoes.
        inverted_name = f"inverted_{main_key}_{gate_key}"
        preds, s1_pos, overridden = strategy_inv_cascade(
            all_probs[main_cls_key], all_probs[gate_bin_key],
        )
        ms = all_ms[main_cls_key] + all_ms[gate_bin_key] * (s1_pos / N)
        configs[inverted_name] = build_result(inverted_name, preds, gt_3class, ms, extra={
            "strategy":               "inverted_cascade",
            "stage1":                 f"{DISPLAY[main_key]} (3-class)",
            "stage2":                 f"{DISPLAY[gate_key]} (binary confirm)",
            "stage1_positive_count":  s1_pos,
            "binary_override_count":  overridden,
            "stage1_ms_per_sample":   round(all_ms[main_cls_key], 3),
            "stage2_ms_per_sample":   round(all_ms[gate_bin_key], 3),
        })
        print(f"  {prettify_config_name(inverted_name):<32} stage1_positive={s1_pos:,}"
              f"  overrides={overridden:,}")

    # ── Save results ──────────────────────────────────────────────────────────
    print("\n=== Saving results ===")
    for cfg_name, result in configs.items():
        out_dir  = MULTIMODEL_DIR / cfg_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "results.json"
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"  {out_path.relative_to(EXPERIMENTS_DIR.parent.parent)}")

    # ── Load standalone baselines (all three models) for the summary table ───
    baseline_jsons: dict[str, dict] = {}
    for key in MODEL_KEYS:
        baseline_path = EXPERIMENTS_DIR / "results" / f"{key}_test_3class.json"
        if baseline_path.exists():
            with open(baseline_path) as fh:
                baseline_jsons[key] = json.load(fh)

    # ── Print summary table ───────────────────────────────────────────────────
    print_summary(configs, baseline_jsons)

    # ── Cascade Stage-1 filter statistics ────────────────────────────────────
    print("=== Cascade Stage-1 Filter Counts ===")
    cascade_names = [name for name, r in configs.items() if r.get("strategy") == "cascade"]
    for cfg_name in cascade_names:
        r = configs[cfg_name]
        print(f"  {prettify_config_name(cfg_name)}:")
        print(f"    Clips filtered at Stage 1 (background gate): {r['gate_filter_count']:,}"
              f"  ({r['gate_filter_count']/N*100:.1f}%)")
        print(f"    Clips passed to Stage 2 (intake gate):       {r['gate_pass_count']:,}"
              f"  ({r['gate_pass_count']/N*100:.1f}%)")
        print(f"    Gate / classifier disagreements:              {r['disagreement_count']:,}")
    print()


if __name__ == "__main__":
    main()
