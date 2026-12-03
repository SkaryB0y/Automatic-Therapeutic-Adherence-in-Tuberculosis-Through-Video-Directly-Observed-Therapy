import time
import numpy as np
from sklearn.metrics import roc_curve
from face_recognition.evaluation.metrics import compute_accuracy
from typing import Optional, Dict, Any

def _safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def _extract_complexity(
    metadata: Optional[Dict[str, Any]],
    prefix: str
) -> Dict[str, Optional[float]]:
    """
    Standardized metadata extraction.
    Ensures consistent summary keys across models.
    """
    if not metadata:
        return {}

    return {
        f"{prefix}_name": metadata.get("model_name"),
        f"{prefix}_params": _safe_float(metadata.get("params")),
        f"{prefix}_size_mb": _safe_float(metadata.get("model_size_mb")),
        f"{prefix}_flops_gflops": _safe_float(metadata.get("flops_gflops")),
    }


def evaluate_lfw(dataset, pipeline, logger, threshold=None):
    """
    LFW verification evaluation with:
        • Per-fold optimal threshold
        • Full biometric metrics
        • Detector + recognizer complexity logging
        • Standardized complexity aggregation
        • Robust NaN-safe summary
    """

    # ============================================================
    # Retrieve metadata from services (if available)
    # ============================================================
    detector_metadata = None
    recognizer_metadata = None

    if hasattr(pipeline.detector, "get_metadata"):
        try:
            detector_metadata = pipeline.detector.get_metadata()
        except Exception:
            detector_metadata = None

    if hasattr(pipeline.recognizer, "get_metadata"):
        try:
            recognizer_metadata = pipeline.recognizer.get_metadata()
        except Exception:
            recognizer_metadata = None

    fold_metrics_list = []

    # ============================================================
    # Fold Loop
    # ============================================================
    for fold_id, fold_pairs in enumerate(dataset.pairs):

        scores = []
        labels = []
        failures = []
        failure_reasons = []

        timings = {
            "process_ms": [],
            "total_ms": [],
        }

        for p1, i1, p2, i2, label in fold_pairs:

            t_total_start = time.perf_counter()

            img1 = dataset.get_image(p1, i1)
            img2 = dataset.get_image(p2, i2)

            t_proc_start = time.perf_counter()
            emb1, fail1 = pipeline.process_image(img1)
            emb2, fail2 = pipeline.process_image(img2)
            t_proc_ms = (time.perf_counter() - t_proc_start) * 1000.0

            if emb1 is None or emb2 is None:
                failures.append(1)
                failure_reasons.append(fail1 or fail2 or "unknown_fail")

                timings["process_ms"].append(t_proc_ms)
                timings["total_ms"].append(
                    (time.perf_counter() - t_total_start) * 1000.0
                )
                continue

            failures.append(0)
            failure_reasons.append(None)

            score = pipeline.compare(emb1, emb2)

            scores.append(score)
            labels.append(label)

            timings["process_ms"].append(t_proc_ms)
            timings["total_ms"].append(
                (time.perf_counter() - t_total_start) * 1000.0
            )

        scores = np.asarray(scores, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        failures = np.asarray(failures, dtype=np.int32)
        failure_reasons = np.asarray(failure_reasons, dtype=object)

        if len(scores) == 0:
            continue

        # --------------------------------------------------------
        # Threshold sweep (per-fold optimal)
        # --------------------------------------------------------
        thresholds = np.linspace(0.4, 0.9, 400)

        best_acc = 0.0
        best_threshold = 0.5

        for t in thresholds:
            acc_t = compute_accuracy(scores, labels, t)
            if acc_t > best_acc:
                best_acc = acc_t
                best_threshold = float(t)

        preds = scores >= best_threshold

        TP = np.sum((preds == 1) & (labels == 1))
        TN = np.sum((preds == 0) & (labels == 0))
        FP = np.sum((preds == 1) & (labels == 0))
        FN = np.sum((preds == 0) & (labels == 1))

        precision = TP / (TP + FP + 1e-8)
        recall = TP / (TP + FN + 1e-8)
        specificity = TN / (TN + FP + 1e-8)
        FAR = FP / (FP + TN + 1e-8)
        FRR = FN / (TP + FN + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # --------------------------------------------------------
        # ROC / AUC / EER
        # --------------------------------------------------------
        try:
            fpr, tpr, _ = roc_curve(labels, scores)
            auc = float(np.trapz(tpr, fpr))
            fnr = 1 - tpr
            eer = float(fpr[np.nanargmin(np.abs(fnr - fpr))])
        except Exception:
            auc = None
            eer = None

        fold_metrics = {
            "accuracy": float(best_acc),
            "threshold": best_threshold,
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "FAR": float(FAR),
            "FRR": float(FRR),
            "F1": float(f1),
            "AUC": auc,
            "EER": eer,
        }

        fold_metrics_list.append(fold_metrics)

        logger.save_fold(
            fold_id=fold_id,
            scores=scores,
            labels=labels,
            failures=failures,
            failure_reasons=failure_reasons,
            timings=timings,
            threshold=best_threshold,
            metrics=fold_metrics,
        )

    # ============================================================
    # Summary Aggregation
    # ============================================================
    if not fold_metrics_list:
        return 0.0, 0.0

    keys = fold_metrics_list[0].keys()

    mean_metrics = {
        k: float(np.nanmean([m[k] for m in fold_metrics_list]))
        for k in keys
    }

    std_metrics = {
        f"{k}_std": float(np.nanstd([m[k] for m in fold_metrics_list]))
        for k in keys
    }

    summary = {
        "mean_accuracy": mean_metrics["accuracy"],
        "std_accuracy": std_metrics["accuracy_std"],
        "mean_AUC": mean_metrics.get("AUC"),
        "mean_EER": mean_metrics.get("EER"),
        "evaluation_protocol": "per-fold optimal threshold",
    }

    # ------------------------------------------------------------
    # Add standardized complexity
    # ------------------------------------------------------------
    summary.update(_extract_complexity(recognizer_metadata, "recognizer"))
    summary.update(_extract_complexity(detector_metadata, "detector"))

    det_flops = summary.get("detector_flops_gflops")
    rec_flops = summary.get("recognizer_flops_gflops")

    if det_flops is not None and rec_flops is not None:
        summary["pipeline_flops_gflops"] = float(det_flops + rec_flops)

    logger.save_summary(summary)

    return summary["mean_accuracy"], summary["std_accuracy"]
