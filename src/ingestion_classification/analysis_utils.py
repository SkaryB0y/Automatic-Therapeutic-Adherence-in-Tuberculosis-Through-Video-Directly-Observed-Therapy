"""
src/ingestion_classification/analysis_utils.py

Shared helpers for the ingestion multi-model / ensemble analysis scripts and
notebooks:
  - scripts/ingestion_classification/run_multimodel_experiments.py
  - scripts/ingestion_classification/sweep_ensemble_weights.py
  - notebooks/ingestion_classification/pipeline/multimodel_analysis.ipynb
  - notebooks/ingestion_classification/pipeline/ensemble_sweep_analysis.ipynb

Centralises logic that used to be copy-pasted independently across all four.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

MODEL_KEYS: list[str] = ["stgcnpp", "agcn2s", "posec3d"]

DISPLAY: dict[str, str] = {
    "stgcnpp": "ST-GCN++",
    "agcn2s":  "2s-AGCN",
    "posec3d": "PoseC3D",
}


# ── JSON / result helpers ──────────────────────────────────────────────────────

def load_json(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def pc(result: dict, class_name: str) -> dict:
    """Look up a per-class metrics dict by class name in a result's "per_class" list."""
    return {c["class"]: c for c in result["per_class"]}[class_name]


def norm_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


# ── Config-name <-> display label ──────────────────────────────────────────────

def prettify_config_name(name: str) -> str:
    """
    Turn a systematic config name into a display label.

      "cascade_stgcnpp_agcn2s"   -> "Cascade (ST-GCN++→2s-AGCN)"
      "inverted_agcn2s_stgcnpp"  -> "Inverted (2s-AGCN→ST-GCN++)"
      "ensemble_equal"           -> "Ensemble (equal wts)"

    Anything that doesn't match a known pattern falls back to a title-cased
    rendering of the raw name so new config kinds never hard-crash the caller.
    """
    if name == "ensemble_equal":
        return "Ensemble (equal wts)"

    parts = name.split("_")
    if (len(parts) == 3 and parts[0] in ("cascade", "inverted")
            and parts[1] in DISPLAY and parts[2] in DISPLAY):
        strategy, a, b = parts
        label = "Cascade" if strategy == "cascade" else "Inverted"
        return f"{label} ({DISPLAY[a]}→{DISPLAY[b]})"

    return name.replace("_", " ").title()


# ── Simplex weight grid (dense ensemble sweep) ─────────────────────────────────

def simplex_grid(step: float = 0.05, keys: list[str] | None = None) -> list[dict[str, float]]:
    """
    Enumerate every weight triple over `keys` (default MODEL_KEYS) summing to 1
    at the given resolution.

    Uses integer counting internally to avoid float drift: step=0.05 -> n=20 ->
    C(22, 2) = 231 grid points, including the three pure-model corners (which
    are numerically identical to each model's standalone result) and the
    equal-weight centroid.
    """
    keys = keys or MODEL_KEYS
    if len(keys) != 3:
        raise ValueError("simplex_grid currently supports exactly 3 keys")
    n = round(1.0 / step)
    if abs(n * step - 1.0) > 1e-9:
        raise ValueError(f"step={step} must evenly divide 1.0")

    grid: list[dict[str, float]] = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            grid.append({keys[0]: i / n, keys[1]: j / n, keys[2]: k / n})
    return grid


def is_corner(weights: dict[str, float]) -> str | None:
    """
    Return the model key if `weights` is a pure-model simplex corner (weight
    ~1.0 on exactly one key), else None. Corner entries are numerically
    identical to that model's standalone result since they reuse the same
    cached probabilities — useful for annotating standalone baselines on a
    ternary plot without a separate JSON lookup.
    """
    for key, w in weights.items():
        if w >= 0.999999:
            return key
    return None


def ternary_xy(weights: dict[str, float], keys: list[str] | None = None) -> tuple[float, float]:
    """
    Barycentric -> Cartesian transform for an equilateral triangle.

    keys[0] -> (0, 0)          e.g. pure ST-GCN++
    keys[1] -> (1, 0)          e.g. pure 2s-AGCN
    keys[2] -> (0.5, sqrt(3)/2) e.g. pure PoseC3D
    """
    keys = keys or MODEL_KEYS
    w1, w2 = weights[keys[1]], weights[keys[2]]
    x = w1 + 0.5 * w2
    y = (math.sqrt(3) / 2.0) * w2
    return x, y


# ── Pareto frontier ────────────────────────────────────────────────────────────

def pareto_frontier(
    entries: list[dict],
    metric_fn: Callable[[dict], tuple[float, ...]],
    higher_is_better: bool = True,
) -> list[dict]:
    """
    Return the subset of `entries` not dominated by any other entry, judged on
    the tuple of values returned by metric_fn(entry).

    Entry A is dominated by B if B is at-least-as-good as A on every metric and
    strictly better on at least one (comparison direction flips when
    higher_is_better=False). Replaces the old hardcoded
    passes_criterion()/TOLERANCE_PP single-baseline check with a principled
    multi-objective trade-off filter that doesn't privilege any one model.
    """
    scored = [(e, metric_fn(e)) for e in entries]
    pareto: list[dict] = []
    for e, m in scored:
        dominated = False
        for other_e, om in scored:
            if other_e is e:
                continue
            if higher_is_better:
                at_least_as_good = all(o >= v for o, v in zip(om, m))
                strictly_better  = any(o > v  for o, v in zip(om, m))
            else:
                at_least_as_good = all(o <= v for o, v in zip(om, m))
                strictly_better  = any(o < v  for o, v in zip(om, m))
            if at_least_as_good and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto.append(e)
    return pareto
