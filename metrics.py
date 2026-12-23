"""Clustering evaluation metrics with optimal Hungarian label alignment."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics


def _hungarian_align(y_true, y_pred):
    """Optimal 1-to-1 cluster-to-label alignment via the Hungarian algorithm."""
    y_true = np.asarray(y_true, dtype=np.int64).copy()
    y_pred = np.asarray(y_pred, dtype=np.int64).copy()
    assert y_true.shape == y_pred.shape

    dim = max(int(y_true.max()), int(y_pred.max())) + 1
    cost_mat = np.zeros((dim, dim), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cost_mat[p, t] += 1

    row_ind, col_ind = linear_sum_assignment(cost_mat.max() - cost_mat)
    mapping = {r: c for r, c in zip(row_ind, col_ind)}
    y_aligned = np.array([mapping[p] for p in y_pred], dtype=np.int64)
    return y_true, y_aligned


def purity_score(y_true, y_pred):
    """Compute clustering purity."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    correct = 0
    for c in np.unique(y_p):
        mask = (y_p == c)
        if np.any(mask):
            _, counts = np.unique(y_t[mask], return_counts=True)
            correct += int(counts.max())
    return float(correct) / max(len(y_t), 1)


def evaluate_clustering(y_true, y_pred):
    """Return ACC, NMI, PUR, ARI, Macro-F1, and Balanced Accuracy."""
    y_t, y_aligned = _hungarian_align(y_true, y_pred)
    return {
        'ACC': float(metrics.accuracy_score(y_t, y_aligned)),
        'NMI': float(metrics.normalized_mutual_info_score(y_t, y_pred)),
        'PUR': float(purity_score(y_t, y_pred)),
        'ARI': float(metrics.adjusted_rand_score(y_t, y_pred)),
        'MacroF1': float(metrics.f1_score(y_t, y_aligned, average='macro', zero_division=0)),
        'BalAcc': float(metrics.balanced_accuracy_score(y_t, y_aligned)),
    }
