"""DBSCAN++ (Jang & Jiang, 2019): density clustering with sub-quadratic cost.

DBSCAN++ only evaluates the empirical density at a subset ``S`` of ``m`` points
instead of all ``n`` points, reducing the dominant cost from ``O(n^2)`` to
``O(nm)``:

1. Choose ``S`` (``|S| = m``) by uniform sampling or greedy K-center (Alg. 3).
2. Core points ``C``: points ``s`` in ``S`` with ``|B(s, eps) ∩ X| >= min_pts``,
   where the density is counted against the *whole* dataset ``X``.
3. Build a graph on ``C`` linking core points at distance ``<= eps`` and take
   its connected components as clusters (Alg. 2).
4. Assign every remaining point to the cluster of its closest core point.

Following the authors' reference implementation, step 4 can either cluster all
points (``cluster_outliers=True``, default) or keep points farther than ``eps``
from every core point as noise (label ``-1``), which mirrors DBSCAN's outlier
semantics used in the paper's outlier-detection experiment (Figure 4).
"""

from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import pairwise_distances_chunked
from sklearn.neighbors import BallTree, KDTree

InitMethod = Literal["uniform", "kcenter"]
NeighborAlgorithm = Literal["kd_tree", "ball_tree", "brute"]

_INIT_ALIASES = {
    "uniform": "uniform",
    "kcenter": "kcenter",
    "k-center": "kcenter",
    "k-centers": "kcenter",
    "kcenters": "kcenter",
}


def compute_subsample_size(n: int, d: int, p: float = 0.1) -> int:
    """Subsample size ``m = p * n^(D / (D + 4))`` suggested by the paper's theory.

    Args:
        n: Dataset size.
        d: Feature dimensionality ``D``.
        p: Scale factor.

    Returns:
        Integer ``m`` clipped to ``[1, n]``.
    """
    m = int(np.ceil(p * n ** (d / (d + 4))))
    return max(1, min(m, n))


def uniform_init(n: int, m: int, random_state: Optional[int] = None) -> np.ndarray:
    """Sample ``m`` distinct indices uniformly at random from ``range(n)``.

    Args:
        n: Dataset size.
        m: Number of indices to draw (``m <= n``).
        random_state: Seed for reproducibility.

    Returns:
        Sorted integer array of shape ``(m,)``.
    """
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n, size=m, replace=False))


def kcenter_init(X: np.ndarray, m: int, first_index: int = 0) -> np.ndarray:
    """Greedy K-center (Gonzalez, 1985), Algorithm 3 of the paper.

    Starts from ``X[first_index]`` and repeatedly adds the point farthest from
    the current set, giving a 2-approximation to the K-center problem in
    ``O(nmD)`` time.

    Args:
        X: Data matrix of shape ``(n, D)``.
        m: Number of centers to select (``m <= n``).
        first_index: Index of the initial center (the paper uses ``x_1``).

    Returns:
        Integer array of shape ``(m,)`` with the selected indices, in the
        order they were picked.
    """
    n = X.shape[0]
    centers = np.empty(m, dtype=np.int64)
    centers[0] = first_index
    # Squared distances preserve the argmax and avoid a sqrt per iteration.
    min_sq_dist = np.sum((X - X[first_index]) ** 2, axis=1)
    min_sq_dist[first_index] = -1.0
    for i in range(1, m):
        nxt = int(np.argmax(min_sq_dist))
        centers[i] = nxt
        np.minimum(min_sq_dist, np.sum((X - X[nxt]) ** 2, axis=1), out=min_sq_dist)
        min_sq_dist[centers[: i + 1]] = -1.0
    return centers


class DBSCANPP:
    """DBSCAN++ clustering with a scikit-learn style interface.

    Args:
        eps: Radius ``ε`` used for the density (core-point) test.
        min_pts: Minimum number of points in ``B(x, ε)`` (the point itself
            included, as in scikit-learn) for ``x`` to be a core point.
        m: Size of the sampled subset ``S``. An ``int`` is an absolute count;
            a ``float`` in ``(0, 1]`` is the fraction ``m/n``. Clipped to ``n``.
        init: ``"uniform"`` or ``"kcenter"`` (greedy K-center).
        random_state: Seed for uniform sampling. Greedy K-center is
            deterministic (it starts from ``X[0]``) and ignores this value.
        eps_clustering: Radius linking core points and bounding noise
            assignment. Defaults to ``eps`` as in the paper; set separately
            for ablation studies.
        cluster_outliers: If ``True``, every point is assigned to its nearest
            core point. If ``False``, points farther than ``eps_clustering``
            from all core points are labeled ``-1`` (noise).
        algorithm: Neighbor search backend. ``"kd_tree"`` follows the paper;
            ``"brute"`` uses chunked pairwise distances (exact ``O(nm)``).

    Attributes:
        labels_: Cluster label of each point, shape ``(n,)``; ``-1`` = noise.
        sample_indices_: Indices of ``S`` in ``X``, shape ``(m,)``.
        core_sample_indices_: Indices (into ``X``) of the core points found.
        n_clusters_: Number of clusters (connected components of core points).
        m_: Effective subset size actually used.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_pts: int = 10,
        m: Union[int, float] = 0.1,
        init: InitMethod = "kcenter",
        random_state: Optional[int] = None,
        eps_clustering: Optional[float] = None,
        cluster_outliers: bool = True,
        algorithm: NeighborAlgorithm = "kd_tree",
    ) -> None:
        self.eps = eps
        self.min_pts = min_pts
        self.m = m
        self.init = init
        self.random_state = random_state
        self.eps_clustering = eps_clustering
        self.cluster_outliers = cluster_outliers
        self.algorithm = algorithm

    # ------------------------------------------------------------------ helpers
    def _resolve_m(self, n: int) -> int:
        m = self.m
        if isinstance(m, (float, np.floating)) and not float(m).is_integer():
            if not 0.0 < m <= 1.0:
                raise ValueError(f"Fractional m must lie in (0, 1], got {m}.")
            m = int(np.ceil(m * n))
        elif isinstance(m, (float, np.floating)) and m == 1.0:
            m = n
        m = int(m)
        if m < 1:
            raise ValueError(f"m must be at least 1, got {self.m}.")
        return min(m, n)

    def _build_tree(self, X: np.ndarray):
        if self.algorithm == "kd_tree":
            return KDTree(X)
        if self.algorithm == "ball_tree":
            return BallTree(X)
        return None

    def _count_neighbors(self, X: np.ndarray, Q: np.ndarray, tree) -> np.ndarray:
        """Return ``|B(q, eps) ∩ X|`` for each row ``q`` of ``Q``."""
        if tree is not None:
            return tree.query_radius(Q, r=self.eps, count_only=True)
        counts = [
            np.count_nonzero(D <= self.eps, axis=1)
            for D in pairwise_distances_chunked(Q, X)
        ]
        return np.concatenate(counts)

    # --------------------------------------------------------------------- API
    def fit(self, X: np.ndarray, y: None = None) -> "DBSCANPP":
        """Cluster ``X`` and store the result in ``labels_``."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}.")
        init = _INIT_ALIASES.get(str(self.init).lower())
        if init is None:
            raise ValueError(f"init must be 'uniform' or 'kcenter', got {self.init!r}.")
        if self.algorithm not in ("kd_tree", "ball_tree", "brute"):
            raise ValueError(f"Unknown algorithm {self.algorithm!r}.")

        n = X.shape[0]
        m = self._resolve_m(n)
        eps_c = self.eps if self.eps_clustering is None else self.eps_clustering

        # 1. Choose the subset S.
        if init == "uniform":
            sample_idx = uniform_init(n, m, self.random_state)
        else:
            sample_idx = kcenter_init(X, m)

        # 2. Core points: density of S measured against the whole dataset.
        tree = self._build_tree(X)
        counts = self._count_neighbors(X, X[sample_idx], tree)
        core_idx = np.sort(sample_idx[counts >= self.min_pts])

        self.m_ = m
        self.sample_indices_ = sample_idx
        self.core_sample_indices_ = core_idx

        if core_idx.size == 0:
            self.labels_ = np.full(n, -1, dtype=np.int64)
            self.n_clusters_ = 0
            return self

        # 3. Connected components of the eps-graph on core points.
        core_X = X[core_idx]
        core_tree = KDTree(core_X) if self.algorithm == "kd_tree" else BallTree(core_X)
        nbrs = core_tree.query_radius(core_X, r=eps_c)
        rows = np.repeat(np.arange(core_idx.size), [len(a) for a in nbrs])
        cols = np.concatenate(nbrs)
        graph = csr_matrix(
            (np.ones(rows.size, dtype=np.int8), (rows, cols)),
            shape=(core_idx.size, core_idx.size),
        )
        n_clusters, core_labels = connected_components(graph, directed=False)

        # 4. Assign every point to the cluster of its nearest core point.
        dist, nearest = core_tree.query(X, k=1)
        labels = core_labels[nearest[:, 0]].astype(np.int64)
        if not self.cluster_outliers:
            labels[dist[:, 0] > eps_c] = -1

        self.labels_ = labels
        self.n_clusters_ = int(n_clusters)
        return self

    def fit_predict(self, X: np.ndarray, y: None = None) -> np.ndarray:
        """Cluster ``X`` and return the label array (``-1`` = noise)."""
        return self.fit(X).labels_
