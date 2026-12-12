"""
Metrics of classifier outputs.
"""

from __future__ import annotations

__all__ = [
    "compute_class_accs",
    "compute_roc_auc",
]

import numpy as np
import sklearn.metrics


def compute_class_accs(logits: np.ndarray, labels: np.ndarray, n_classes: int) -> list[float]:
    """
    Compute the fraction of correctly classified patches per class label.
    """
    # per-class recall, nan for classes without patches
    recalls = sklearn.metrics.recall_score(
        labels,
        logits.argmax(axis=1),
        labels=list(range(n_classes)),
        average=None,
        zero_division=np.nan,
    )
    return [float(r) for r in recalls]


def compute_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Compute the ROC AUC of *scores* given binary *labels*.
    """
    # undefined with a single class
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(sklearn.metrics.roc_auc_score(labels, scores))
