"""
Evaluation metrics for multi-label protein function prediction.

Includes:
  - Protein-centric: F1_max, precision, recall
  - Term-centric: macro / micro averages
  - AUROC, AUPRC
  - Semantic distance measures (optional)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_fmax(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Compute F_max — the maximum protein-centric F1 across thresholds.

    This is the *primary metric* used in CAFA evaluations.

    Args:
        y_true: (N, C) binary ground truth
        y_pred: (N, C) predicted probabilities
        thresholds: array of thresholds to try

    Returns:
        (fmax, best_threshold)
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    best_f1 = 0.0
    best_t = 0.5

    for t in thresholds:
        y_hat = (y_pred >= t).astype(np.float32)

        # Skip if all predictions are zero
        if y_hat.sum() == 0:
            continue

        # Protein-centric: compute per-protein precision & recall, then average
        precisions = []
        recalls = []
        for i in range(len(y_true)):
            tp = (y_hat[i] * y_true[i]).sum()
            fp = (y_hat[i] * (1 - y_true[i])).sum()
            fn = ((1 - y_hat[i]) * y_true[i]).sum()

            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precisions.append(p)
            recalls.append(r)

        avg_p = np.mean(precisions)
        avg_r = np.mean(recalls)

        if (avg_p + avg_r) > 0:
            f1 = (2 * avg_p * avg_r) / (avg_p + avg_r)
        else:
            f1 = 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    return float(best_f1), float(best_t)


def compute_smin(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Compute S_min — minimum semantic distance (CAFA metric).

    Simplified version using information content approximation.

    Args:
        y_true: (N, C) binary ground truth
        y_pred: (N, C) predicted probabilities

    Returns:
        (smin, best_threshold)
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    # Approximate information content as -log(frequency)
    term_freq = y_true.mean(axis=0).clip(1e-10, 1.0)
    ic = -np.log2(term_freq)

    best_s = float("inf")
    best_t = 0.5

    for t in thresholds:
        y_hat = (y_pred >= t).astype(np.float32)

        # Remaining uncertainty (missed true labels)
        ru = ((1 - y_hat) * y_true * ic).sum(axis=1).mean()

        # Misinformation (wrong predictions)
        mi = (y_hat * (1 - y_true) * ic).sum(axis=1).mean()

        s = np.sqrt(ru**2 + mi**2)

        if s < best_s:
            best_s = s
            best_t = t

    return float(best_s), float(best_t)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute a comprehensive set of evaluation metrics.

    Args:
        y_true: (N, C) binary ground truth
        y_pred: (N, C) predicted probabilities
        threshold: decision threshold for hard predictions

    Returns:
        Dictionary of metric_name → value
    """
    metrics = {}

    # ── F_max (CAFA primary metric) ──
    fmax, fmax_threshold = compute_fmax(y_true, y_pred)
    metrics["fmax"] = fmax
    metrics["fmax_threshold"] = fmax_threshold

    # ── S_min ──
    smin, smin_threshold = compute_smin(y_true, y_pred)
    metrics["smin"] = smin
    metrics["smin_threshold"] = smin_threshold

    # ── Hard predictions at given threshold ──
    y_hat = (y_pred >= threshold).astype(np.int32)

    # Micro F1
    try:
        metrics["micro_f1"] = float(f1_score(y_true, y_hat, average="micro", zero_division=0))
    except Exception:
        metrics["micro_f1"] = 0.0

    # Macro F1
    try:
        metrics["macro_f1"] = float(f1_score(y_true, y_hat, average="macro", zero_division=0))
    except Exception:
        metrics["macro_f1"] = 0.0

    # Weighted F1
    try:
        metrics["weighted_f1"] = float(f1_score(y_true, y_hat, average="weighted", zero_division=0))
    except Exception:
        metrics["weighted_f1"] = 0.0

    # Precision & Recall (micro)
    try:
        metrics["micro_precision"] = float(precision_score(y_true, y_hat, average="micro", zero_division=0))
        metrics["micro_recall"] = float(recall_score(y_true, y_hat, average="micro", zero_division=0))
    except Exception:
        metrics["micro_precision"] = 0.0
        metrics["micro_recall"] = 0.0

    # ── Ranking metrics ──
    # Micro AUROC
    try:
        metrics["micro_auroc"] = float(roc_auc_score(y_true, y_pred, average="micro"))
    except Exception:
        metrics["micro_auroc"] = 0.0

    # Macro AUROC
    try:
        metrics["macro_auroc"] = float(roc_auc_score(y_true, y_pred, average="macro"))
    except Exception:
        metrics["macro_auroc"] = 0.0

    # Micro AUPRC
    try:
        metrics["micro_auprc"] = float(average_precision_score(y_true, y_pred, average="micro"))
    except Exception:
        metrics["micro_auprc"] = 0.0

    # Macro AUPRC
    try:
        metrics["macro_auprc"] = float(average_precision_score(y_true, y_pred, average="macro"))
    except Exception:
        metrics["macro_auprc"] = 0.0

    # ── Per-label coverage ──
    # Fraction of labels that have at least one positive prediction
    label_coverage = (y_hat.sum(axis=0) > 0).mean()
    metrics["label_coverage"] = float(label_coverage)

    # Average number of predicted labels per protein
    metrics["avg_predictions_per_protein"] = float(y_hat.sum(axis=1).mean())

    # Average number of true labels per protein
    metrics["avg_true_labels_per_protein"] = float(y_true.sum(axis=1).mean())

    return metrics


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """Format metrics dict into a readable string."""
    lines = []
    key_order = [
        "fmax", "fmax_threshold", "smin", "smin_threshold",
        "micro_f1", "macro_f1", "weighted_f1",
        "micro_precision", "micro_recall",
        "micro_auroc", "macro_auroc",
        "micro_auprc", "macro_auprc",
        "label_coverage", "avg_predictions_per_protein", "avg_true_labels_per_protein",
    ]
    for key in key_order:
        if key in metrics:
            name = f"{prefix}{key}" if prefix else key
            lines.append(f"  {name:35s} {metrics[key]:.4f}")
    return "\n".join(lines)
