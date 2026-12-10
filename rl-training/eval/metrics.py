"""Pure-NumPy weighted ROC-AUC (exact trapezoidal integration with tie handling)."""
import numpy as np


def weighted_roc_auc(y_true, y_score, sample_weight=None):
    """Exact trapezoidal ROC-AUC with optional sample weights and tie handling."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    w = np.ones_like(y, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    order = np.argsort(-s, kind="mergesort")
    y, s, w = y[order], s[order], w[order]

    # Distinct score boundaries (ties aggregated onto a single ROC segment, matching sklearn).
    distinct = np.flatnonzero(np.diff(s))
    ends = np.r_[distinct, y.size - 1]

    tps = np.cumsum(w * y)[ends]
    fps = np.cumsum(w * (1.0 - y))[ends]
    total_pos, total_neg = tps[-1], fps[-1]
    if total_pos <= 0 or total_neg <= 0:
        raise ValueError("ROC-AUC requires both positive and negative classes with positive weight")

    tpr = np.r_[0.0, tps / total_pos]
    fpr = np.r_[0.0, fps / total_neg]
    return float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))
