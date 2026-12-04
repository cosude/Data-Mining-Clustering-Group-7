"""Automated dataset downloading, preprocessing, and caching for DBSCAN++ experiments.

Provides a unified lazy-loading interface for all 13 benchmark datasets (A)-(M)
from Jang & Jiang (2019), the synthetic 3D Gaussian mixture for scalability tests,
and a hook for custom datasets used in downstream notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

@dataclass(frozen=True)
class DatasetMeta:
    """Metadata reported in the original DBSCAN++ paper (Figures 3 and 6).

    Attributes:
        code: Paper identifier letter, e.g., 'A' through 'M'.
        name: Canonical dataset key used by ``load_dataset``.
        paper_n: Sample count reported in Figure 3.
        paper_d: Feature dimensionality reported in Figure 3.
        paper_c: Cluster count reported in Figure 3.
        paper_m: Subsample size m reported in Figure 3.
        eps_min: Lower bound of the epsilon sweep in Figure 6 (None if runtime-only).
        eps_max: Upper bound of the epsilon sweep in Figure 6 (None if runtime-only).
        in_accuracy_eval: Whether the dataset appears in Figures 6 and 7.
    """

    code: str
    name: str
    paper_n: int
    paper_d: int
    paper_c: int
    paper_m: int
    eps_min: Optional[float] = None
    eps_max: Optional[float] = None
    in_accuracy_eval: bool = True


DATASET_META: Dict[str, DatasetMeta] = {
    "iris": DatasetMeta("A", "iris", 150, 4, 3, 3, 1.0, 4.0, True),
    "wine": DatasetMeta("B", "wine", 178, 13, 3, 5, 0.0, 500.0, True),
    "spam": DatasetMeta("C", "spam", 1401, 57, 2, 793, 0.0, 100.0, True),
    "images": DatasetMeta("D", "images", 210, 19, 7, 24, 20.0, 150.0, True),
    "mnist": DatasetMeta("E", "mnist", 60000, 20, 10, 958, 0.0, 1500.0, True),
    "libras": DatasetMeta("F", "libras", 360, 90, 15, 84, 1.0, 1.6, True),
    "mobile": DatasetMeta("G", "mobile", 2000, 20, 4, 112, 250.0, 800.0, True),
    "zoo": DatasetMeta("H", "zoo", 101, 16, 7, 8, 0.75, 3.5, True),
    "seeds": DatasetMeta("I", "seeds", 210, 7, 3, 6, 0.0, 9.0, True),
    "letters": DatasetMeta("J", "letters", 20000, 16, 26, 551, 1.0, 10.0, True),
    "phonemes": DatasetMeta("K", "phonemes", 4509, 256, 5, 396, 25.0, 45.0, True),
    "fashion_mnist": DatasetMeta("L", "fashion_mnist", 60000, 784, 10, 5674, None, None, False),
    "celeb_a": DatasetMeta("M", "celeb_a", 10000, 40, 3, 3511, None, None, False),
}

ACCURACY_DATASETS: List[str] = [
    k for k, v in DATASET_META.items() if v.in_accuracy_eval
]
ALL_PAPER_DATASETS: List[str] = list(DATASET_META.keys())


def _encode_labels(y: np.ndarray) -> np.ndarray:
    """Convert arbitrary class labels into contiguous integers 0..c-1.

    Args:
        y: Raw 1D label array (strings, categories, or integers).

    Returns:
        1D ``np.int64`` array of encoded integer labels.
    """
    return LabelEncoder().fit_transform(np.asarray(y).ravel()).astype(np.int64)


def _fetch_openml_xy(data_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fetch a numeric feature matrix and encoded labels from OpenML.

    Args:
        data_id: OpenML dataset ID.

    Returns:
        Tuple ``(X, y)`` where ``X`` is ``float64`` and ``y`` is ``int64``.
    """
    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
    X_df = bunch.data.copy()
    for col in X_df.columns:
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            X_df[col] = pd.Categorical(X_df[col]).codes
    X = X_df.to_numpy(dtype=np.float64)
    y = _encode_labels(bunch.target.to_numpy())
    return X, y


def _load_images() -> Tuple[np.ndarray, np.ndarray]:
    """Load the 210-sample UCI Image Segmentation dataset (D).

    Attempts the original UCI ``segmentation.data`` file first and falls back
    to a stratified 210-row slice (30 per class) of OpenML ``segment`` (id=36).

    Returns:
        Tuple ``(X, y)`` with shape ``(210, 19)`` and ``(210,)``.
    """
    uci_url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "image/segmentation.data"
    )
    try:
        df = pd.read_csv(uci_url, skiprows=5, header=None)
        y = _encode_labels(df.iloc[:, 0].to_numpy())
        X = df.iloc[:, 1:].to_numpy(dtype=np.float64)
        return X, y
    except Exception:
        X_full, y_full = _fetch_openml_xy(36)
        rng = np.random.default_rng(42)
        indices = []
        for cls in np.unique(y_full):
            cls_idx = np.where(y_full == cls)[0]
            indices.append(rng.choice(cls_idx, size=30, replace=False))
        idx = np.concatenate(indices)
        return X_full[idx], y_full[idx]


def _load_phonemes(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the ESL Phoneme dataset (K): 4,509 log-periodograms in 256D."""
    local_file = data_dir / "raw" / "phoneme.data"
    urls = [
        "https://web.archive.org/web/20230601000000id_/https://hastie.su.domains/ElemStatLearn/datasets/phoneme.data",
        "https://hastie.su.domains/ElemStatLearn/datasets/phoneme.data",
    ]
    df = None
    if local_file.exists():
        df = pd.read_csv(local_file)
    else:
        for url in urls:
            try:
                df = pd.read_csv(url)
                break
            except Exception:
                continue
    if df is None:
        raise FileNotFoundError(
            f"Could not reach Stanford ESL server. Download phoneme.data manually "
            f"(or via Kaggle/Hugging Face) and place it at {local_file}."
        )
    feature_cols = [c for c in df.columns if c.startswith("x.")]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = _encode_labels(df["g"].to_numpy())
    return X, y


def _load_mnist_pca(random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Load MNIST (E): first 60,000 samples projected via PCA to 20 dimensions.

    Args:
        random_state: Seed for deterministic PCA solver.

    Returns:
        Tuple ``(X, y)`` with shape ``(60000, 20)`` and ``(60000,)``.
    """
    X_raw, y_raw = _fetch_openml_xy(554)
    X_train, y_train = X_raw[:60000], y_raw[:60000]
    pca = PCA(n_components=20, random_state=random_state)
    X_pca = pca.fit_transform(X_train).astype(np.float64)
    return X_pca, y_train


def _load_fashion_mnist() -> Tuple[np.ndarray, np.ndarray]:
    """Load Fashion-MNIST (L): first 60,000 samples in 784 dimensions.

    Returns:
        Tuple ``(X, y)`` with shape ``(60000, 784)`` and ``(60000,)``.
    """
    X_raw, y_raw = _fetch_openml_xy(40996)
    return X_raw[:60000], y_raw[:60000]


def _load_celeb_a(
    data_dir: Path, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Load 10,000 subsampled CelebA attribute vectors (M) in 40 dimensions.

    Expects ``list_attr_celeba.csv`` inside ``<data_dir>/raw/`` (downloadable
    from Kaggle ``jessicali9530/celeba-dataset`` or Hugging Face).

    Args:
        data_dir: Root data directory.
        random_state: Seed for deterministic 10,000-row subsampling.

    Returns:
        Tuple ``(X, y)`` with shape ``(10000, 40)`` and dummy labels ``(10000,)``.

    Raises:
        FileNotFoundError: If ``list_attr_celeba.csv`` is not found locally.
    """
    csv_path = data_dir / "raw" / "list_attr_celeba.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CelebA attributes file not found at {csv_path}. "
            "Download 'list_attr_celeba.csv' from Kaggle (jessicali9530/celeba-dataset) "
            "and place it in data/raw/."
        )
    df = pd.read_csv(csv_path)
    attr_df = df.iloc[:, 1:]  # Drop image_id column
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(attr_df), size=10000, replace=False)
    X = attr_df.iloc[idx].to_numpy(dtype=np.float64)
    y = np.zeros(len(X), dtype=np.int64)  # Used only for Fig. 8 runtime
    return X, y

def _load_mobile(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load Kaggle Mobile Price Classification (G): 2,000 samples, 20 features."""
    local_csv = data_dir / "raw" / "mobile_train.csv"
    urls = [
        "https://raw.githubusercontent.com/koushik2299/Mobile-Price-Classification/main/train.csv",
        "https://raw.githubusercontent.com/Nithya-Vasudevan/Mobile-Price-Classification/master/train.csv",
    ]
    df = None
    if local_csv.exists():
        df = pd.read_csv(local_csv)
    else:
        for url in urls:
            try:
                df = pd.read_csv(url)
                break
            except Exception:
                continue
    if df is None:
        raise FileNotFoundError(
            f"Could not download mobile dataset. Download train.csv from Kaggle "
            f"(iabhishekofficial/mobile-price-classification) to {local_csv}."
        )
    y = _encode_labels(df["price_range"].to_numpy())
    X = df.drop(columns=["price_range"]).to_numpy(dtype=np.float64)
    return X, y


def load_dataset(
    name: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    random_state: int = 42,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, DatasetMeta]:
    """Load a benchmark dataset by name with automatic disk caching.

    Args:
        name: Dataset key (one of ``ALL_PAPER_DATASETS``).
        data_dir: Directory where ``cache/`` and ``raw/`` subdirectories live.
        random_state: Random seed for stochastic preprocessing (PCA, subsampling).
        use_cache: If True, read/write compressed ``.npz`` files in ``data/cache/``.

    Returns:
        Tuple ``(X, y, meta)`` containing feature matrix ``X`` (n, D),
        integer ground-truth labels ``y`` (n,), and ``DatasetMeta``.

    Raises:
        ValueError: If ``name`` is not a registered dataset.
    """
    key = name.lower().strip()
    if key not in DATASET_META:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {ALL_PAPER_DATASETS}"
        )

    data_path = Path(data_dir)
    cache_dir = data_path / "cache"
    cache_file = cache_dir / f"{key}_seed{random_state}.npz"
    meta = DATASET_META[key]

    if use_cache and cache_file.exists():
        cached = np.load(cache_file)
        return cached["X"], cached["y"], meta

    if key == "iris":
        X, y = load_iris(return_X_y=True)
        X, y = X.astype(np.float64), y.astype(np.int64)
    elif key == "wine":
        X, y = load_wine(return_X_y=True)
        X, y = X.astype(np.float64), y.astype(np.int64)
    elif key == "spam":
        X, y = _fetch_openml_xy(44)
    elif key == "images":
        X, y = _load_images()
    elif key == "mnist":
        X, y = _load_mnist_pca(random_state=random_state)
    elif key == "libras":
        X, y = _fetch_openml_xy(299)
    elif key == "mobile":
        X, y = _load_mobile(data_path)
    elif key == "zoo":
        X, y = _fetch_openml_xy(62)
    elif key == "seeds":
        X, y = _fetch_openml_xy(1499)
    elif key == "letters":
        X, y = _fetch_openml_xy(6)
    elif key == "phonemes":
        X, y = _load_phonemes(data_path)
    elif key == "fashion_mnist":
        X, y = _load_fashion_mnist()
    elif key == "celeb_a":
        X, y = _load_celeb_a(data_path, random_state=random_state)
    else:
        raise ValueError(f"Loader not implemented for '{key}'.")

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, X=X, y=y)

    return X, y, meta


def make_gaussian_mixture_3d(
    n_samples: int,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a mixture of four 3D Gaussians for Figure 1 scalability tests.

    Args:
        n_samples: Total number of points to sample.
        random_state: Seed for reproducible generation.

    Returns:
        Tuple ``(X, y)`` with shape ``(n_samples, 3)`` and ``(n_samples,)``.
    """
    rng = np.random.default_rng(random_state)
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [5.0, 5.0, 0.0],
            [0.0, 5.0, 5.0],
            [5.0, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    y = rng.integers(0, len(centers), size=n_samples, dtype=np.int64)
    X = centers[y] + rng.normal(loc=0.0, scale=1.0, size=(n_samples, 3))
    return X, y


if __name__ == "__main__":
    # Quick smoke test on the lightweight datasets first
    for ds_name in ["iris", "wine", "zoo", "seeds", "images", "libras", "mobile", "spam", "phonemes"]:
        try:
            X, y, meta = load_dataset(ds_name)
            print(
                f"({meta.code}) {ds_name:14s} | "
                f"loaded=({X.shape[0]:6d}, {X.shape[1]:3d}), c={len(np.unique(y)):2d} | "
                f"paper=({meta.paper_n:6d}, {meta.paper_d:3d}), c={meta.paper_c:2d}"
            )
        except Exception as exc:
            print(f"[FAIL] {ds_name}: {exc}")