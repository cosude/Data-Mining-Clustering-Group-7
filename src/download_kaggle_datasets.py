"""Automated Kaggle dataset downloader and preprocessor for Experiment 05.

Downloads public Kaggle datasets via ``kagglehub``, performs minimal domain
cleaning (removing ID columns and invalid sentinel values), encodes ground-truth
labels, and caches clean ``(X, y, class_names)`` arrays to ``data/cache/``.

Usage:
    py src/download_kaggle_datasets.py --dataset all
    py src/download_kaggle_datasets.py --dataset dry_bean har_smartphones
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import kagglehub
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


@dataclass(frozen=True)
class KaggleDatasetSpec:
    """Metadata for a Kaggle benchmark dataset used in Experiment 05.

    Attributes:
        key: Short identifier used by CLI and notebooks.
        slug: Kaggle ``owner/dataset-name`` handle.
        title: Human-readable dataset title for plots and tables.
        url: Public Kaggle URL for README and report citations.
    """

    key: str
    slug: str
    title: str
    url: str


KAGGLE_SPECS: Dict[str, KaggleDatasetSpec] = {
    "dry_bean": KaggleDatasetSpec(
        key="dry_bean",
        slug="muratkokludataset/dry-bean-dataset",
        title="Dry Bean (Morphological)",
        url="https://www.kaggle.com/datasets/muratkokludataset/dry-bean-dataset",
    ),
    "har_smartphones": KaggleDatasetSpec(
        key="har_smartphones",
        slug="uciml/human-activity-recognition-with-smartphones",
        title="HAR Smartphones (561D Sensor)",
        url="https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones",
    ),
    "stellar_sdss17": KaggleDatasetSpec(
        key="stellar_sdss17",
        slug="fedesoriano/stellar-classification-dataset-sdss17",
        title="Stellar Classification (SDSS17)",
        url="https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17",
    ),
}


def _find_first_file(root: Path, patterns: List[str]) -> Path:
    """Locate the first file under ``root`` matching any glob pattern.

    Args:
        root: Directory returned by ``kagglehub.dataset_download``.
        patterns: Ordered list of glob patterns to try.

    Returns:
        Path to the matched file.

    Raises:
        FileNotFoundError: If no file matches any pattern.
    """
    for pat in patterns:
        matches = sorted(root.rglob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"None of {patterns} found under {root}")


def _prepare_dry_bean(raw_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse Dry Bean Dataset (13,611 x 16, 7 classes)."""
    file_path = _find_first_file(
        raw_dir, ["*Dry_Bean_Dataset*.csv", "*Dry_Bean_Dataset*.xlsx", "*.csv", "*.xlsx"]
    )
    if file_path.suffix.lower() == ".xlsx":
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)

    df = df.dropna().reset_index(drop=True)
    target_col = "Class" if "Class" in df.columns else df.columns[-1]
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str)).astype(np.int64)
    X = df.drop(columns=[target_col]).to_numpy(dtype=np.float64)
    return X, y, le.classes_.astype(str)


def _prepare_har_smartphones(raw_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse UCI HAR Smartphones (train + test merged: 10,299 x 561, 6 classes)."""
    train_path = _find_first_file(raw_dir, ["train.csv"])
    test_path = _find_first_file(raw_dir, ["test.csv"])

    df = pd.concat(
        [pd.read_csv(train_path), pd.read_csv(test_path)], ignore_index=True
    )
    drop_cols = [c for c in ("subject", "Activity") if c in df.columns]
    le = LabelEncoder()
    y = le.fit_transform(df["Activity"].astype(str)).astype(np.int64)
    X = df.drop(columns=drop_cols).to_numpy(dtype=np.float64)
    return X, y, le.classes_.astype(str)


def _prepare_stellar_sdss17(raw_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse SDSS17 Stellar Classification using physical photometric features.

    Drops survey/ID metadata columns (``obj_ID``, ``run_ID``, ``rerun_ID``,
    ``cam_col``, ``field_ID``, ``spec_obj_ID``, ``plate``, ``MJD``, ``fiber_ID``)
    and removes sentinel ``-9999`` corrupted photometric readings.
    """
    csv_path = _find_first_file(raw_dir, ["star_classification.csv", "*.csv"])
    df = pd.read_csv(csv_path)

    physical_cols = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
    df = df[physical_cols + ["class"]].dropna()
    # Filter out SDSS sentinel error code (-9999 in u/g/r/i/z)
    valid_mask = (df[["u", "g", "r", "i", "z"]] > -9000.0).all(axis=1)
    df = df[valid_mask].reset_index(drop=True)

    le = LabelEncoder()
    y = le.fit_transform(df["class"].astype(str)).astype(np.int64)
    X = df[physical_cols].to_numpy(dtype=np.float64)
    return X, y, le.classes_.astype(str)


def download_and_cache(key: str, force: bool = False) -> Path:
    """Download a registered Kaggle dataset and save a clean ``.npz`` cache.

    Args:
        key: Dataset key in ``KAGGLE_SPECS``.
        force: If True, re-download and overwrite any existing cache file.

    Returns:
        Path to the cached ``.npz`` file.
    """
    if key not in KAGGLE_SPECS:
        raise ValueError(f"Unknown dataset '{key}'. Choose from {list(KAGGLE_SPECS)}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"kaggle_{key}.npz"
    if cache_file.exists() and not force:
        return cache_file

    spec = KAGGLE_SPECS[key]
    raw_dir = Path(kagglehub.dataset_download(spec.slug))

    if key == "dry_bean":
        X, y, classes = _prepare_dry_bean(raw_dir)
    elif key == "har_smartphones":
        X, y, classes = _prepare_har_smartphones(raw_dir)
    elif key == "stellar_sdss17":
        X, y, classes = _prepare_stellar_sdss17(raw_dir)
    else:
        raise ValueError(f"No parser implemented for '{key}'.")

    np.savez_compressed(cache_file, X=X, y=y, classes=classes)
    return cache_file


def load_kaggle_dataset(
    key: str,
    max_samples: int | None = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, KaggleDatasetSpec]:
    """Load a cached Kaggle dataset (downloading automatically if missing).

    Args:
        key: Dataset key in ``KAGGLE_SPECS``.
        max_samples: Optional stratified subsample cap for fast experimentation.
        random_state: Seed for deterministic stratified subsampling.

    Returns:
        Tuple ``(X, y, class_names, spec)``.
    """
    cache_file = download_and_cache(key, force=False)
    data = np.load(cache_file, allow_pickle=False)
    X, y, classes = data["X"], data["y"], data["classes"]

    if max_samples is not None and len(X) > max_samples:
        rng = np.random.default_rng(random_state)
        indices = []
        unique_cls, counts = np.unique(y, return_counts=True)
        for cls, cnt in zip(unique_cls, counts):
            take = max(1, int(round(max_samples * (cnt / len(y)))))
            cls_idx = np.where(y == cls)[0]
            indices.append(rng.choice(cls_idx, size=min(take, len(cls_idx)), replace=False))
        idx = np.concatenate(indices)
        rng.shuffle(idx)
        X, y = X[idx], y[idx]

    return X, y, classes, KAGGLE_SPECS[key]


def main() -> None:
    """CLI entry point for pre-downloading Kaggle datasets."""
    parser = argparse.ArgumentParser(
        description="Download and cache Kaggle datasets for Experiment 05."
    )
    parser.add_argument