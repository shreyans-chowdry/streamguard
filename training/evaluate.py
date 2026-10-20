"""Metrics for a 0.17%-positive problem.

Accuracy is useless here (always "not fraud" scores 99.83%), so the headline
metric is PR-AUC (average precision). The operating threshold is chosen on the
validation split as the lowest score that keeps precision >= the target, which
maximises recall at that precision; the test split is only scored with it.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def threshold_at_precision(y: np.ndarray, scores: np.ndarray, target: float = 0.90) -> float:
    """Lowest threshold whose precision on (y, scores) is >= target."""
    precision, _, thresholds = precision_recall_curve(y, scores)
    ok = np.flatnonzero(precision[:-1] >= target)  # last point has no threshold
    if len(ok) == 0:
        raise ValueError(f"no threshold reaches precision {target}")
    return float(thresholds[ok[0]])


def report(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "threshold": threshold,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "frauds": int(y.sum()), "rows": int(len(y)),
    }
