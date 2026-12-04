"""Clustering evaluation metrics and paper-comparison utilities.

Implements supervised metrics (ARI, AMI, NMI, Hungarian ACC), unsupervised
metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz), outlier statistics,
and relative deviation calculations against reported paper baselines.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute clustering accuracy (ACC) via Hungarian optimal label matching.

    Points labeled as noise (``-1``) are never matched to a ground-truth class
    and therefore count as misclassified in the denominator.

    Args:
        y_true: 1D array of ground-truth integer labels of shape ``(n,)``.
        y_pred: 1D array of predicted cluster labels of shape ``(n,)``, where
            ``-1`` denotes noise/outliers.

    Returns:
        Accuracy score in ``[0.0, 1.0]``.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    n = len(y_true)
    if n == 0:
        return 0.0

    valid_mask = y_pred != -1
    if not np.any(valid_mask):
        return 0.0

    yt = y_true[valid_mask]
    yp = y_pred[valid_mask]

    true_classes, yt_idx = np.unique(yt, return_inverse=True)
    pred_clusters, yp_idx = np.unique(yp, return_inverse=True)

    contingency = np.zeros((len(pred_clusters), len(true_classes)), dtype=np.int64)
    np.add.at(contingency, (yp_idx, yt_idx), 1)

    row_ind, col_ind = linear_sum_assignment(-contingency)
    matched = contingency[row_ind, col_ind].sum()
    return float(matched / n)


def evaluate_clustering(
    X: np.ndarray,
    y_pred: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    include_unsupervised: bool = True,
    silhouette_sample_size: Optional[int] = 5000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute a comprehensive dictionary of clustering quality metrics.

    Args:
        X: Feature matrix of shape ``(n, D)``.
        y_pred: Predicted cluster labels of shape ``(n,)`` (``-1`` = noise).
        y_true: Optional ground-truth labels of shape ``(n,)``. If ``None``,
            supervised metrics are omitted.
        include_unsupervised: Whether to compute Silhouette, Davies-Bouldin,
            and Calinski-Harabasz scores.
        silhouette_sample_size: Max samples for ``silhouette_score`` to avoid
            quadratic slowdowns on large datasets (set ``None`` for exact).
        random_state: Seed for Silhouette subsampling.

    Returns:
        Dictionary mapping metric names to scalar float values.
    """
    y_pred = np.asarray(y_pred).ravel()
    n = len(y_pred)
    unique_labels = np.unique(y_pred)
    n_outliers = int(np.sum(y_pred == -1))
    n_clusters = int(len(unique_labels) - (1 if -1 in unique_labels else 0))

    results: Dict[str, float] = {
        "n_clusters": float(n_clusters),
        "n_outliers": float(n_outliers),
        "outlier_ratio": float(n_outliers / n) if n > 0 else 0.0,
    }

    if y_true is not None:
        y_true = np.asarray(y_true).ravel()
        results["ari"] = float(adjusted_rand_score(y_true, y_pred))
        results["ami"] = float(adjusted_mutual_info_score(y_true, y_pred))
        results["nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
        results["acc"] = clustering_accuracy(y_true, y_pred)

    if include_unsupervised:
        # Unsupervised indices require at least 2 distinct labels and < n labels
        if 1 < len(unique_labels) < n:
            sample_sz = (
                silhouette_sample_size
                if (silhouette_sample_size is not None and n > silhouette_sample_size)
                else None
            )
            results["silhouette"] = float(
                silhouette_score(
                    X, y_pred, sample_size=sample_sz, random_state=random_state
                )
            )
            results["davies_bouldin"] = float(davies_bouldin_score(X, y_pred))
            results["calinski_harabasz"] = float(calinski_harabasz_score(X, y_pred))
        else:
            results["silhouette"] = float("nan")
            results["davies_bouldin"] = float("nan")
            results["calinski_harabasz"] = float("nan")

    return results


def relative_deviation(reproduced: float, reference: float) -> float:
    """Compute signed relative deviation ``(reproduced - reference) / |reference|``.

    Args:
        reproduced: Metric value obtained from our implementation.
        reference: Baseline metric value reported in the original paper.

    Returns:
        Relative deviation as a decimal (multiply by 100 for percentage),
        or ``np.nan`` if ``reference == 0``.
    """
    if reference == 0.0:
        return float("nan")
    return float((reproduced - reference) / abs(reference))