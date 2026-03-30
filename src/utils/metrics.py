"""AUC and other metrics for evaluation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auc(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Compute AUC-ROC. Returns 0.5 if only one class is present."""
    if len(np.unique(labels)) < 2:
        return 0.5
    return roc_auc_score(labels, predictions)
